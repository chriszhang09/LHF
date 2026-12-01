import json
from pathlib import Path
import wandb
from backbones.molecular.diffusion.utils import (
    assert_mean_zero_with_mask,
    remove_mean_with_mask,
    assert_correctly_masked,
    sample_center_gravity_zero_gaussian_with_mask,
)
import numpy as np
import eval.molecular.visualizer as vis
from eval.molecular.metrics.stability import (
    analyze_stability_for_molecules,
)
from eval.molecular.metrics.molecular import decoded_molecule_list
from shared_training.molecular.sampling import sample_chain, sample, sample_sweep_conditional
from shared_training.molecular import utils
import shared_training.molecular.context as qm9utils
from shared_training.molecular import losses
import time
import torch


def clip_training_gradients(model, args, gradnorm_queue):
    """Clip gradients using a fixed cap or EDM's adaptive queue."""
    if not getattr(args, "clip_grad", True):
        return 0.0
    fixed_norm = getattr(args, "grad_clip_norm", None)
    if fixed_norm is not None:
        return torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=float(fixed_norm)
        )
    adaptive_cap = getattr(args, "adaptive_grad_clip_max", None)
    if adaptive_cap is None:
        return utils.gradient_clipping(
            model,
            gradnorm_queue,
            disable_log=getattr(args, "disable_grad_clip_log", False),
        )
    return utils.gradient_clipping(
        model,
        gradnorm_queue,
        max_grad=adaptive_cap,
        disable_log=getattr(args, "disable_grad_clip_log", False),
    )




def train_epoch(
    args,
    loader,
    epoch,
    model,
    model_dp,
    model_ema,
    ema,
    device,
    dtype,
    property_norms,
    optim,
    nodes_dist,
    gradnorm_queue,
    dataset_info,
    prop_dist,
):
    model_dp.train()
    model.train()
    nll_epoch = []
    frame_fallback_counts = torch.zeros(2, device=device, dtype=torch.long)
    if args.probabilistic_model == "edm_diffusion":
        objective_name = "original EDM epsilon diffusion"
    elif args.probabilistic_model == "jodo_diffusion":
        objective_name = "JoDo diffusion"
    else:
        objective_name = "NLL"
    n_iterations = len(loader)
    accumulation_steps = int(getattr(args, "gradient_accumulation_steps", 1))
    starting_step = int(
        getattr(
            args,
            "completed_train_steps",
            epoch * ((n_iterations + accumulation_steps - 1) // accumulation_steps),
        )
    )
    completed_steps = 0
    report_epoch = (
        getattr(args, "is_main_process", True)
        and epoch % getattr(args, "report_epochs", 1) == 0
    )
    non_blocking = device.type == "cuda"
    optim.zero_grad(set_to_none=True)
    micro_batches_in_group = 0
    accumulation_target = min(accumulation_steps, n_iterations)
    grad_norm = float("nan")
    for i, data in enumerate(loader):
        if (
            getattr(args, "max_train_steps", 0) > 0
            and starting_step + completed_steps >= args.max_train_steps
        ):
            break
        warmup_steps = int(getattr(args, "lr_warmup_steps", 0))
        if warmup_steps > 0:
            global_step = starting_step + completed_steps + 1
            warmup_scale = min(global_step / warmup_steps, 1.0)
            for parameter_group in optim.param_groups:
                base_lr = parameter_group.get("initial_lr", args.lr)
                parameter_group["lr"] = base_lr * warmup_scale
        x = data["positions"].to(device, dtype, non_blocking=non_blocking)
        node_mask = (
            data["atom_mask"].to(device, dtype, non_blocking=non_blocking).unsqueeze(2)
        )
        edge_mask = data["edge_mask"].to(device, dtype, non_blocking=non_blocking)
        one_hot = data["one_hot"].to(device, dtype, non_blocking=non_blocking)
        if getattr(args, "model", None) == "jodo_joint_dgt":
            if "formal_charges" not in data or "edge_features" not in data:
                raise KeyError(
                    "joint JODO batches require formal_charges and edge_features from the JODO EdgeCom pipeline"
                )
            charges = data["formal_charges"].to(
                device, dtype, non_blocking=non_blocking
            )
            if charges.ndim == 2:
                charges = charges.unsqueeze(-1)
            if charges.ndim != 3 or charges.size(-1) != 1:
                raise ValueError("JODO formal charges must have shape [B, N, 1]")
            joint_edges = data["edge_features"].to(
                device, dtype, non_blocking=non_blocking
            )
        else:
            charges = (data["charges"] if args.include_charges else torch.zeros(0)).to(
                device, dtype, non_blocking=non_blocking
            )
        x = remove_mean_with_mask(x, node_mask)
        if args.augment_noise > 0:
            eps = sample_center_gravity_zero_gaussian_with_mask(
                x.size(), x.device, node_mask
            )
            x = x + eps * args.augment_noise
        x = remove_mean_with_mask(x, node_mask)
        if args.data_augmentation:
            x = utils.random_rotation(x).detach()
        check_mask_correct([x, one_hot, charges], node_mask)
        assert_mean_zero_with_mask(x, node_mask)
        h = {"categorical": one_hot, "integer": charges}
        if getattr(args, "model", None) == "jodo_joint_dgt":
            h["edge"] = joint_edges
        if len(args.conditioning) > 0:
            context = qm9utils.prepare_context(
                args.conditioning, data, property_norms
            ).to(device, dtype)
            assert_correctly_masked(context, node_mask)
        else:
            context = None
        if micro_batches_in_group == 0:
            accumulation_target = min(accumulation_steps, n_iterations - i)
        with utils.cuda_autocast(args, device):
            nll, reg_term, mean_abs_z = losses.compute_loss_and_nll(
                args, model_dp, nodes_dist, x, h, node_mask, edge_mask, context
            )
            loss = nll + args.ode_regularization * reg_term
        (loss / accumulation_target).backward()
        micro_batches_in_group += 1
        update_parameters = micro_batches_in_group == accumulation_target
        if update_parameters:
            grad_norm = clip_training_gradients(model, args, gradnorm_queue)
            optim.step()
            optim.zero_grad(set_to_none=True)
            micro_batches_in_group = 0
            completed_steps += 1
            if args.ema_decay > 0:
                ema.update_model_average(model_ema, model)
        if report_epoch and i % args.n_report_steps == 0:
            message = f"\rEpoch: {epoch}, iter: {i}/{n_iterations}, Loss {loss.item():.2f}, {objective_name}: {nll.item():.2f}, RegTerm: {reg_term.item():.1f}, GradNorm: {grad_norm:.1f}, Accumulation: {micro_batches_in_group}/{accumulation_target}"
            print(message)
        nll_epoch.append(nll.item())
        # Capture training diagnostics before optional sampling can overwrite them.
        training_frame_diagnostics = getattr(model, 'last_learned_frame_diagnostics', None)
        if training_frame_diagnostics is not None:
            used = training_frame_diagnostics['fallback']
            frame_fallback_counts[0] += used.sum()
            frame_fallback_counts[1] += used.numel()
        if (
            epoch % args.test_epochs == 0
            and i % args.visualize_every_batch == 0
            and (not (epoch == 0 and i == 0))
            and (not getattr(args, "no_train_visualization", False))
        ):
            start = time.time()
            conditional_sampled = False
            chain_sampled = False
            molecules_sampled = False
            if len(args.conditioning) > 0:
                try:
                    save_and_sample_conditional(
                        args, device, model_ema, prop_dist, dataset_info, epoch=epoch
                    )
                    conditional_sampled = True
                except FloatingPointError as error:
                    print(
                        f"Warning: conditional sampling diverged at epoch {epoch}, batch {i}; skipping visualization: {error}"
                    )
            try:
                save_and_sample_chain(
                    model_ema,
                    args,
                    device,
                    dataset_info,
                    prop_dist,
                    epoch=epoch,
                    batch_id=str(i),
                )
                chain_sampled = True
            except FloatingPointError as error:
                print(
                    f"Warning: Diffusion chain sampling diverged at epoch {epoch}, batch {i}; skipping chain visualization: {error}"
                )
            try:
                sample_different_sizes_and_save(
                    model_ema,
                    nodes_dist,
                    args,
                    device,
                    dataset_info,
                    prop_dist,
                    epoch=epoch,
                )
                molecules_sampled = True
            except FloatingPointError as error:
                print(
                    f"Warning: Diffusion molecule sampling diverged at epoch {epoch}, batch {i}; treating the visualization draw as invalid: {error}"
                )
            print(f"Sampling took {time.time() - start:.2f} seconds")
            if molecules_sampled:
                vis.visualize(
                    f"outputs/{args.exp_name}/epoch_{epoch}_{i}",
                    dataset_info=dataset_info,
                    wandb=wandb,
                )
            if chain_sampled:
                vis.visualize_chain(
                    f"outputs/{args.exp_name}/epoch_{epoch}_{i}/chain/",
                    dataset_info,
                    wandb=wandb,
                )
            if conditional_sampled:
                vis.visualize_chain(
                    "outputs/%s/epoch_%d/conditional/" % (args.exp_name, epoch),
                    dataset_info,
                    wandb=wandb,
                    mode="conditional",
                )
        if report_epoch:
            batch_metrics = {f"Batch {objective_name}": nll.item()}
            frame_diagnostics = training_frame_diagnostics
            if frame_diagnostics is not None:
                batch_metrics['LHF/fallback_fraction'] = frame_diagnostics['fallback'].float().mean().item()
                batch_metrics['LHF/fallback_percent'] = 100 * batch_metrics['LHF/fallback_fraction']
                if 'pre_fallback_determinant' in frame_diagnostics:
                    before = frame_diagnostics['pre_fallback_determinant']
                    after = frame_diagnostics['frame_determinant']
                    batch_metrics['LHF/collapsed_percent_before_fallback'] = 100 * (before.abs() < 1e-6).float().mean().item()
                    batch_metrics['LHF/collapsed_percent_after_fallback'] = 100 * (after.abs() < 1e-6).float().mean().item()
                    batch_metrics['LHF/min_pre_fallback_determinant'] = before.min().item()
                batch_metrics['LHF/min_sine_angle'] = frame_diagnostics['sine_angle'].min().item()
                batch_metrics['LHF/regularization'] = frame_diagnostics['regularization'].mean().item()
                if 'degenerate' in frame_diagnostics:
                    batch_metrics['LHF/degenerate_fraction'] = frame_diagnostics['degenerate'].float().mean().item()
                    batch_metrics['LHF/min_frame_determinant'] = frame_diagnostics['frame_determinant'].min().item()
                if 'time' in frame_diagnostics:
                    times = frame_diagnostics['time']
                    for label, low, high in [('low_noise', 0., .25), ('mid_noise', .25, .75), ('high_noise', .75, 1.01)]:
                        selected = (times >= low) & (times < high)
                        if selected.any():
                            batch_metrics[f'LHF/{label}/fallback_fraction'] = frame_diagnostics['fallback'][selected].float().mean().item()
            wandb.log(batch_metrics, commit=True)
        if args.break_train_epoch:
            break
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(frame_fallback_counts)
    if report_epoch:
        epoch_metrics = {f"Train Epoch {objective_name}": np.mean(nll_epoch)}
        fallback_count, frame_count = frame_fallback_counts.tolist()
        if frame_count:
            percent = 100. * fallback_count / frame_count
            epoch_metrics.update({'LHF/epoch_fallback_percent': percent,
                                 'LHF/epoch_fallback_count': fallback_count,
                                 'LHF/epoch_frame_count': frame_count})
            print(f'LHF epoch {epoch}: fallback {percent:.6f}% ({fallback_count}/{frame_count} frames)')
        wandb.log(epoch_metrics, commit=False)
    return completed_steps


def check_mask_correct(variables, node_mask):
    for i, variable in enumerate(variables):
        if len(variable) > 0:
            assert_correctly_masked(variable, node_mask)


def test(
    args,
    loader,
    epoch,
    eval_model,
    device,
    dtype,
    property_norms,
    nodes_dist,
    partition="Test",
    dataset_info=None,
):
    eval_model.eval()
    with torch.no_grad():
        if args.probabilistic_model == "edm_diffusion":
            objective_name = "original EDM epsilon diffusion"
        elif args.probabilistic_model == "jodo_diffusion":
            objective_name = "JoDo diffusion"
        else:
            objective_name = "NLL"
        nll_epoch = 0
        n_samples = 0
        max_eval_batches = int(getattr(args, "max_eval_batches", 0))
        n_iterations = (
            min(len(loader), max_eval_batches) if max_eval_batches > 0 else len(loader)
        )
        non_blocking = device.type == "cuda"
        for i, data in enumerate(loader):
            x = data["positions"].to(device, dtype, non_blocking=non_blocking)
            batch_size = x.size(0)
            node_mask = (
                data["atom_mask"]
                .to(device, dtype, non_blocking=non_blocking)
                .unsqueeze(2)
            )
            edge_mask = data["edge_mask"].to(device, dtype, non_blocking=non_blocking)
            one_hot = data["one_hot"].to(device, dtype, non_blocking=non_blocking)
            if getattr(args, "model", None) == "jodo_joint_dgt":
                if "formal_charges" not in data or "edge_features" not in data:
                    raise KeyError(
                        "joint JODO batches require formal_charges and edge_features from the JODO EdgeCom pipeline"
                    )
                charges = data["formal_charges"].to(
                    device, dtype, non_blocking=non_blocking
                )
                if charges.ndim == 2:
                    charges = charges.unsqueeze(-1)
                if charges.ndim != 3 or charges.size(-1) != 1:
                    raise ValueError("JODO formal charges must have shape [B, N, 1]")
                joint_edges = data["edge_features"].to(
                    device, dtype, non_blocking=non_blocking
                )
            else:
                charges = (
                    data["charges"] if args.include_charges else torch.zeros(0)
                ).to(device, dtype, non_blocking=non_blocking)
            if args.augment_noise > 0:
                eps = sample_center_gravity_zero_gaussian_with_mask(
                    x.size(), x.device, node_mask
                )
                x = x + eps * args.augment_noise
            x = remove_mean_with_mask(x, node_mask)
            check_mask_correct([x, one_hot, charges], node_mask)
            assert_mean_zero_with_mask(x, node_mask)
            h = {"categorical": one_hot, "integer": charges}
            if getattr(args, "model", None) == "jodo_joint_dgt":
                h["edge"] = joint_edges
            if len(args.conditioning) > 0:
                context = qm9utils.prepare_context(
                    args.conditioning, data, property_norms
                ).to(device, dtype)
                assert_correctly_masked(context, node_mask)
            else:
                context = None
            with utils.cuda_autocast(args, device):
                nll, _, _ = losses.compute_loss_and_nll(
                    args, eval_model, nodes_dist, x, h, node_mask, edge_mask, context
                )
            nll_epoch += nll.item() * batch_size
            n_samples += batch_size
            if i % args.n_report_steps == 0:
                print(
                    f"\r {partition} {objective_name} \t epoch: {epoch}, iter: {i}/{n_iterations}, {objective_name}: {nll_epoch / n_samples:.2f}"
                )
            if max_eval_batches > 0 and i + 1 >= max_eval_batches:
                break
    return nll_epoch / n_samples


def save_and_sample_chain(
    model, args, device, dataset_info, prop_dist, epoch=0, id_from=0, batch_id=""
):
    with utils.cuda_autocast(args, device):
        one_hot, charges, x = sample_chain(
            args=args,
            device=device,
            flow=model,
            n_tries=1,
            dataset_info=dataset_info,
            prop_dist=prop_dist,
        )
    vis.save_xyz_file(
        f"outputs/{args.exp_name}/epoch_{epoch}_{batch_id}/chain/",
        one_hot,
        charges,
        x,
        dataset_info,
        id_from,
        name="chain",
    )
    return (one_hot, charges, x)


def sample_different_sizes_and_save(
    model,
    nodes_dist,
    args,
    device,
    dataset_info,
    prop_dist,
    n_samples=5,
    epoch=0,
    batch_size=100,
    batch_id="",
):
    batch_size = min(batch_size, n_samples)
    for counter in range(int(n_samples / batch_size)):
        nodesxsample = nodes_dist.sample(batch_size)
        with utils.cuda_autocast(args, device):
            one_hot, charges, x, node_mask = sample(
                args,
                device,
                model,
                prop_dist=prop_dist,
                nodesxsample=nodesxsample,
                dataset_info=dataset_info,
            )
        print(f"Generated molecule: Positions {x}")
        vis.save_xyz_file(
            f"outputs/{args.exp_name}/epoch_{epoch}_{batch_id}/",
            one_hot,
            charges,
            x,
            dataset_info,
            batch_size * counter,
            name="molecule",
        )


def analyze_and_save(
    epoch,
    model_sample,
    nodes_dist,
    args,
    device,
    dataset_info,
    prop_dist,
    n_samples=1000,
    batch_size=100,
):
    print(f"Analyzing molecule stability at epoch {epoch}...")
    if n_samples <= 0:
        raise ValueError("stability analysis requires n_samples > 0")
    if batch_size <= 0:
        raise ValueError("stability analysis requires batch_size > 0")
    batch_size = min(batch_size, n_samples)
    molecules = {"one_hot": [], "x": [], "node_mask": []}
    divergent_samples = 0
    divergent_atoms = 0
    for i, start in enumerate(range(0, n_samples, batch_size)):
        current_batch_size = min(batch_size, n_samples - start)
        nodesxsample = nodes_dist.sample(current_batch_size)
        try:
            with utils.cuda_autocast(args, device):
                one_hot, charges, x, node_mask = sample(
                    args,
                    device,
                    model_sample,
                    dataset_info,
                    prop_dist,
                    nodesxsample=nodesxsample,
                )
        except FloatingPointError as error:
            divergent_samples += current_batch_size
            divergent_atoms += int(nodesxsample.sum().item())
            print(
                f"Warning: stability sampling diverged at epoch {epoch}, batch {i}; treating {current_batch_size} samples as invalid: {error}"
            )
            continue
        molecules["one_hot"].append(one_hot.detach().cpu())
        molecules["x"].append(x.detach().cpu())
        molecules["node_mask"].append(node_mask.detach().cpu())
        molecules.setdefault("formal_charges", []).append(charges.detach().cpu())
        sampled_model = (
            model_sample.module if hasattr(model_sample, "module") else model_sample
        )
        bond_orders = getattr(sampled_model, "last_sampled_bond_orders", None)
        if bond_orders is not None:
            molecules.setdefault("bond_orders", []).append(bond_orders.detach().cpu())
    if not molecules["x"]:
        validity_dict = {
            "mol_stable": 0.0,
            "atm_stable": 0.0,
            "sampling_divergent": divergent_samples,
            "sampling_divergent_fraction": divergent_samples / n_samples,
        }
        wandb.log(validity_dict)
        return validity_dict
    molecules = {key: torch.cat(molecules[key], dim=0) for key in molecules}
    if getattr(args, "model", None) == "jodo_joint_dgt" and "bond_orders" in molecules:
        from eval.molecular.metrics.jodo import analyze_jodo_2d_stability_for_molecules

        validity_dict, rdkit_tuple = analyze_jodo_2d_stability_for_molecules(
            molecules, dataset_info
        )
        print("Primary stability definition: JODO generated-graph 2D metric")
    else:
        validity_dict, rdkit_tuple = analyze_stability_for_molecules(
            molecules, dataset_info
        )
    if "bond_orders" in molecules:
        edge_evaluation_dir = Path("outputs") / args.exp_name / "jodo_edge_evaluations"
        edge_evaluation_dir.mkdir(parents=True, exist_ok=True)
        edge_path = edge_evaluation_dir / f"epoch_{int(epoch):06d}.npz"
        np.savez_compressed(
            edge_path,
            bond_orders=molecules["bond_orders"].numpy(),
            formal_charges=molecules["formal_charges"].numpy(),
            atom_types=molecules["one_hot"].argmax(dim=-1).numpy(),
            node_mask=molecules["node_mask"].numpy(),
            requested_samples=np.asarray(n_samples, dtype=np.int64),
            divergent=np.asarray(divergent_samples, dtype=np.int64),
        )
        print(f"Saved joint JODO bond predictions: {edge_path}")
    finite_fraction = (n_samples - divergent_samples) / n_samples
    validity_dict["mol_stable"] *= finite_fraction
    finite_atoms = int(molecules["node_mask"].sum().item())
    atom_finite_fraction = (
        finite_atoms / (finite_atoms + divergent_atoms)
        if finite_atoms + divergent_atoms
        else 0.0
    )
    validity_dict["atm_stable"] *= atom_finite_fraction
    for prefix in ("jodo_2d", "jodo_3d"):
        if f"{prefix}_mol_stable" in validity_dict:
            validity_dict[f"{prefix}_mol_stable"] *= finite_fraction
            validity_dict[f"{prefix}_atom_stable"] *= atom_finite_fraction
            for metric in ("validity", "complete", "unique"):
                key = f"{prefix}_{metric}"
                if key in validity_dict:
                    validity_dict[key] *= finite_fraction
    validity_dict["sampling_divergent"] = divergent_samples
    validity_dict["sampling_divergent_atoms"] = divergent_atoms
    validity_dict["sampling_divergent_fraction"] = divergent_samples / n_samples
    print(
        f"Molecule stability: {validity_dict['mol_stable']:.4f}; Atom stability: {validity_dict['atm_stable']:.4f}; Sampling divergence: {validity_dict['sampling_divergent_fraction']:.4f}"
    )
    if "jodo_2d_atom_stable" in validity_dict:
        print(
            f"JODO explicit-graph 2D metrics: molecule stability={validity_dict['jodo_2d_mol_stable']:.4f}, atom stability={validity_dict['jodo_2d_atom_stable']:.4f}, validity={validity_dict['jodo_2d_validity']:.4f}, complete={validity_dict['jodo_2d_complete']:.4f}, valid & unique={validity_dict['jodo_2d_unique']:.4f}"
        )
    if "jodo_3d_atom_stable" in validity_dict:
        print(
            f"JODO coordinate-inferred 3D metrics: molecule stability={validity_dict['jodo_3d_mol_stable']:.4f}, atom stability={validity_dict['jodo_3d_atom_stable']:.4f}, validity={validity_dict['jodo_3d_validity']:.4f}, complete={validity_dict['jodo_3d_complete']:.4f}, valid & unique={validity_dict['jodo_3d_unique']:.4f}"
        )
    wandb.log(validity_dict)
    if rdkit_tuple is not None:
        complete = validity_dict.get(
            "jodo_3d_complete", validity_dict.get("jodo_2d_complete")
        )
        unique = rdkit_tuple[0][1] * finite_fraction
        metric_text = f"RDKit validity: {rdkit_tuple[0][0] * finite_fraction:.4f}; "
        if complete is not None:
            metric_text += f"Complete: {complete:.4f}; "
        metric_text += f"Valid & unique: {unique:.4f}; Novelty: {rdkit_tuple[0][2]:.4f}"
        print(metric_text)
        molecular_metrics = {
            "Validity": rdkit_tuple[0][0] * finite_fraction,
            "Uniqueness": unique,
            "Valid & unique": unique,
            "Novelty": rdkit_tuple[0][2],
        }
        if complete is not None:
            molecular_metrics["Complete"] = complete
        wandb.log(molecular_metrics)
    return validity_dict


def save_and_sample_conditional(
    args, device, model, prop_dist, dataset_info, epoch=0, id_from=0
):
    with utils.cuda_autocast(args, device):
        one_hot, charges, x, node_mask = sample_sweep_conditional(
            args, device, model, dataset_info, prop_dist
        )
    vis.save_xyz_file(
        "outputs/%s/epoch_%d/conditional/" % (args.exp_name, epoch),
        one_hot,
        charges,
        x,
        dataset_info,
        id_from,
        name="conditional",
        node_mask=node_mask,
    )
    return (one_hot, charges, x)
