"""Train coordinate diffusion on the prepared CLN025 mirror mixture."""

import argparse
import copy
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

from data.processing.chignolin import save_json, sha256
from eval.chignolin.sample import sample_and_evaluate, seed_noise
from backbones.chignolin.model import create_model
from backbones.chignolin.diffusion.geometry import sample_haar_so3
from .safe_grad import clip_grad_norm_safe


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backbone",
        choices=["egnn", "painn", "ewald_painn", "equiformer_v1", "equiformer_v3"],
        required=True,
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--method", choices=["base", "extra_edges", "lhf"], required=True
    )
    parser.add_argument("--microbatch-size", type=int)
    parser.set_defaults(graph="sparse", head="v")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-batch-size", type=int)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--xscale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--allow-smoke-data", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument(
        "--eval-steps",
        type=int,
        nargs="*",
        default=[50000, 100000, 200000, 300000, 350000, 400000, 450000, 500000],
    )
    parser.add_argument("--intermediate-samples", type=int, default=2048)
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.layers is None:
        args.layers = 6 if args.backbone == "egnn" else 4
    if args.steps is None:
        args.steps = {"egnn": 300000, "painn": 100000, "ewald_painn": 100000}.get(
            args.backbone, 50000
        )
    if args.microbatch_size is None:
        args.microbatch_size = (
            min(4, args.batch_size)
            if args.backbone == "equiformer_v3"
            else args.batch_size
        )
    if args.sample_batch_size is None:
        args.sample_batch_size = 8 if args.backbone.startswith("equiformer") else 32
    for key in (
        "steps",
        "hidden",
        "layers",
        "batch_size",
        "microbatch_size",
        "sample_batch_size",
        "checkpoint_every",
        "log_every",
        "samples",
        "intermediate_samples",
        "timesteps",
    ):
        if getattr(args, key) < 1:
            parser.error(f"{key} must be positive")
    return args


def verify_inputs(args):
    prepared = json.loads((args.data / "prepared.json").read_text())
    if prepared.get("smoke_fixture") and not args.allow_smoke_data:
        raise RuntimeError(
            "Smoke data requires --allow-smoke-data; production trajectories must be supplied"
        )
    if not prepared["passed"] or prepared["sequence"] != "YYDPETGTWY":
        raise RuntimeError("The CLN025 mirror dataset is not validated")
    if sha256(args.data / "topology.json") != prepared["topology_sha256"]:
        raise RuntimeError("Topology hash mismatch")
    for split, info in prepared["splits"].items():
        if sha256(args.data / (split + ".npy")) != info["output_sha256"]:
            raise RuntimeError("Prepared coordinate hash mismatch: " + split)
        if sha256(args.data / (split + "_reflected.npy")) != info["labels_sha256"]:
            raise RuntimeError("Prepared label hash mismatch: " + split)
    return prepared


def milestone(model, validation_x, args, meta, step):
    device = next(model.parameters()).device
    target = args.out / "milestones" / ("step_%07d" % step)
    count = args.samples if step == args.steps else args.intermediate_samples
    tick = time.perf_counter()
    with torch.random.fork_rng(
        devices=[device] if device.type == "cuda" else []
    ):
        seed_noise(args.seed + 10000, device)
        # Conditional EDM L2 validation uses the same training estimator.
        # No validation gradients or optimizer updates are taken.
        model.train()
        losses = []
        with torch.no_grad():
            for offset in range(0, min(512, len(validation_x)), args.microbatch_size):
                x = validation_x[offset : offset + args.microbatch_size].to(device)
                b = len(x)
                x = x @ sample_haar_so3(b, device)
                mask = torch.ones(b, meta["n_atoms"], 1, device=device)
                h = dict(
                    categorical=model.fixed_categorical.expand(b, -1, -1),
                    integer=model.fixed_integer.expand(b, -1, -1),
                )
                losses.extend(model(x, h, mask, None, None).cpu().tolist())
        model.eval()
        # Start the ensemble at its published sampling seed, independently of
        # validation length, microbatch size, and validation noise draws.
        seed_noise(args.seed + 10000, device)
        result = sample_and_evaluate(model, count, args.sample_batch_size, meta, target)
        result.update(
            step=step,
            validation_l2_loss=float(np.mean(losses)),
            validation_loss_note="EMA unweighted EDM L2 estimator on up to 512 validation frames; conditioning="
            + args.method,
            sampling_and_validation_seconds=time.perf_counter() - tick,
        )
        save_json(target / "metrics.json", result)
    return result


def atomic_checkpoint(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def train(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    inputs = verify_inputs(args)
    meta = json.loads((args.data / "topology.json").read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    train_x = torch.from_numpy(np.load(args.data / "train.npy")).to(device)
    validation_x = torch.from_numpy(
        np.load(args.data / "valid.npy", mmap_mode="r")[:512].copy()
    )
    model, audit = create_model(meta, args)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-8)
    ema = copy.deepcopy(model)
    data_rng = torch.Generator(device="cpu").manual_seed(args.seed + 200)
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        compare = (
            "backbone",
            "method",
            "graph",
            "hidden",
            "layers",
            "head",
            "timesteps",
            "batch_size",
            "microbatch_size",
            "lr",
            "xscale",
            "seed",
        )
        if any(checkpoint["config"][k] != config[k] for k in compare):
            raise RuntimeError("Checkpoint training configuration mismatch")
        if checkpoint["dataset_topology_sha256"] != inputs["topology_sha256"]:
            raise RuntimeError("Checkpoint dataset mismatch")
        if (
            checkpoint["dataset_train_sha256"]
            != inputs["splits"]["train"]["output_sha256"]
        ):
            raise RuntimeError("Checkpoint training coordinates mismatch")
        model.load_state_dict(checkpoint["model"], strict=True)
        ema.load_state_dict(checkpoint["ema"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        data_rng.set_state(checkpoint["data_rng_state"])
        torch.set_rng_state(checkpoint["rng_state"])
        if device.type == "cuda":
            if checkpoint["cuda_rng_state"] is None:
                raise RuntimeError("Missing CUDA RNG state in CUDA resume")
            torch.cuda.set_rng_state(checkpoint["cuda_rng_state"], device)
        start_step = checkpoint["step"]
        if start_step > args.steps:
            raise ValueError("Cannot resume past requested target")
        save_json(
            args.out / "resume_manifest.json",
            dict(
                checkpoint=str(args.resume),
                checkpoint_sha256=sha256(args.resume),
                start_step=start_step,
                optimizer_restored=True,
                ema_restored=True,
                data_rng_restored=True,
                cpu_rng_restored=True,
                cuda_rng_restored=device.type == "cuda",
            ),
        )
    save_json(args.out / "config.json", config)
    save_json(
        args.out / "input_provenance.json",
        {k: v for k, v in inputs.items() if k != "splits"},
    )
    save_json(args.out / "graph_audit.json", audit)
    save_json(
        args.out / "environment.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            platform=platform.platform(),
            device=str(device),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            tf32=False,
            amp=False,
        ),
    )

    b, n = args.batch_size, meta["n_atoms"]
    mask = torch.ones(b, n, 1, device=device)
    h = dict(
        categorical=model.fixed_categorical.expand(b, -1, -1),
        integer=model.fixed_integer.expand(b, -1, -1),
    )
    start = time.perf_counter()
    evaluation_seconds = 0.0
    records = []
    with (args.out / "train.jsonl").open("a") as log:
        model.train()
        for step in range(start_step + 1, args.steps + 1):
            index = torch.randint(0, len(train_x), (b,), generator=data_rng).to(device)
            # Mirroring is already prescribed in train.npy. Labels are never
            # loaded by the denoiser; one fresh proper rotation augments the physical coordinates.
            x = train_x[index] @ sample_haar_so3(b, device)
            optimizer.zero_grad(set_to_none=True)
            loss = x.new_zeros(())
            for offset in range(0, b, args.microbatch_size):
                chunk = slice(offset, min(offset + args.microbatch_size, b))
                features = {key: value[chunk] for key, value in h.items()}
                part = model(x[chunk], features, mask[chunk], None, None).sum() / b
                if not torch.isfinite(part):
                    raise RuntimeError(f"Nonfinite loss at step {step}")
                part.backward()
                loss += part.detach()
            norm = (
                clip_grad_norm_safe(model.parameters(), 10.0)
                if args.backbone in {"painn", "ewald_painn"}
                else torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            )
            if not torch.isfinite(norm):
                raise RuntimeError("Nonfinite gradients at step %d" % step)
            frame_grad = None
            if args.method == "lhf":
                frame_grad = float(
                    torch.sqrt(
                        sum(
                            (
                                p.grad.square().sum()
                                for p in model.frame_encoder.parameters()
                                if p.grad is not None
                            ),
                            torch.zeros((), device=device),
                        )
                    )
                )
            optimizer.step()
            decay = min(0.995, (1 + step) / (10 + step))
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.lerp_(p, 1 - decay)
            records.append(float(loss))
            if step % args.log_every == 0 or step == args.steps:
                record = dict(
                    actual_message_edges=model.dynamics.last_edge_count,
                    step=step,
                    loss=float(np.mean(records)),
                    grad_norm=float(norm),
                    elapsed_s=time.perf_counter() - start,
                    training_s=time.perf_counter() - start - evaluation_seconds,
                )
                if args.method == "lhf":
                    record.update(frame_grad_norm=frame_grad)
                log.write(json.dumps(record) + "\n")
                log.flush()
                print(json.dumps(record), flush=True)
                records.clear()
            payload = None
            if (
                step % args.checkpoint_every == 0
                or step in args.eval_steps
                or step == args.steps
            ):
                payload = dict(
                    model=model.state_dict(),
                    ema=ema.state_dict(),
                    optimizer=optimizer.state_dict(),
                    step=step,
                    rng_state=torch.get_rng_state(),
                    data_rng_state=data_rng.get_state(),
                    cuda_rng_state=(
                        torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None
                    ),
                    config=config,
                    dataset_topology_sha256=inputs["topology_sha256"],
                    dataset_train_sha256=inputs["splits"]["train"]["output_sha256"],
                )
                atomic_checkpoint(args.out / "checkpoint.pt", payload)
            if step in args.eval_steps or step == args.steps:
                target = args.out / "milestones" / ("step_%07d" % step)
                target.mkdir(parents=True, exist_ok=True)
                atomic_checkpoint(target / "checkpoint.pt", payload)
                result = milestone(ema, validation_x, args, meta, step)
                evaluation_seconds += result["sampling_and_validation_seconds"]
                print(
                    "EVALUATED",
                    json.dumps({k: v for k, v in result.items() if "counts" not in k}),
                    flush=True,
                )
                save_json(args.out / "latest_metrics.json", result)
    # A wall-time interruption can occur after the final checkpoint was saved
    # but before its sampling finished. Resuming at that same update must run
    # the final evaluation, rather than mark missing results as completed.
    if start_step == args.steps:
        target = args.out / "milestones" / ("step_%07d" % args.steps)
        target.mkdir(parents=True, exist_ok=True)
        atomic_checkpoint(args.out / "checkpoint.pt", checkpoint)
        atomic_checkpoint(target / "checkpoint.pt", checkpoint)
        result = milestone(ema, validation_x, args, meta, args.steps)
        evaluation_seconds += result["sampling_and_validation_seconds"]
        save_json(args.out / "latest_metrics.json", result)
    final_path = args.out / "milestones" / ("step_%07d" % args.steps) / "metrics.json"
    final_metrics = json.loads(final_path.read_text())
    if final_metrics["step"] != args.steps or final_metrics["n"] != args.samples:
        raise RuntimeError("Final evaluation is incomplete")
    save_json(
        args.out / "complete.json",
        dict(
            passed=True,
            step=args.steps,
            training_seconds=time.perf_counter() - start - evaluation_seconds,
            evaluation_seconds=evaluation_seconds,
            started_from=start_step,
            final_metrics=str(final_path),
        ),
    )


if __name__ == "__main__":
    train(arguments())
