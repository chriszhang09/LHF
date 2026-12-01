"""CLN025 equiformer_v3 coordinate diffusion adapter."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from .diffusion import utils
from .radius_edges import append_nearest_missing_pairs
from .components.painn import AuthorLocalGraph, PolynomialEnvelope
from .components.equiformer_v3.equiformer_v3 import EquiformerV3_OC as EquiformerV3
from .components.equiformer_v3.edge_rot_mat import init_edge_rot_mat as deterministic_edge_rot_mat

class EquiformerDynamics(nn.Module):
    generated_node_nf=0
    evolve_frame=False
    condition_time=True
    def __init__(self,static,*,symmetry='e3',xscale=4.,hidden_nf=256,n_layers=4,use_frame_nodes=False, extra_edges=False):
        super().__init__()
        self.extra_edges = extra_edges
        self.physical_nodes=len(static);self.graph_nodes=len(static)+3*use_frame_nodes
        self.use_frame_nodes,self.symmetry,self.xscale=use_frame_nodes,symmetry,xscale
        static=torch.as_tensor(static,dtype=torch.float32)
        self.register_buffer('static_node_conditioning',static[None])
        roles=torch.zeros(self.graph_nodes,4);roles[:len(static),0]=1
        if use_frame_nodes:roles[-3:,1:]=torch.eye(3)
        self.register_buffer('roles',roles)
        indices=torch.arange(self.graph_nodes)
        auxiliary=((indices[:,None]>=len(static))|(indices[None,:]>=len(static)))&~torch.eye(self.graph_nodes,dtype=torch.bool)
        self.register_buffer('auxiliary_edges',auxiliary.nonzero().T)
        self.register_buffer('time_frequencies',torch.exp(torch.linspace(0.,-math.log(10000.),16)))
        channels=hidden_nf//2
        self.node_emb=nn.Linear(static.shape[1]+4,channels)
        self.time_mlp=nn.Sequential(nn.Linear(33,channels),nn.SiLU(),nn.Linear(channels,channels))
        # Authors' L4 V3 nonlinearities, merged norms, smooth-cutoff attention,
        # edge-degree division, initialization and direct force/vector head.
        self.backbone=EquiformerV3(use_pbc=False,regress_forces=True,regress_stress=False,direct_prediction=True,
            max_neighbors=50,max_radius=4.,num_radial_basis=65,max_num_elements=12,
            num_layers=n_layers,num_channels=channels,attn_hidden_channels=max(channels//4,8),num_heads=4,
            attn_alpha_channels=max(channels//4,8),attn_value_channels=max(channels//8,4),ffn_hidden_channels=channels,
            norm_type='merge_layer_norm',lmax=4,mmax=2,attn_grid_resolution_list=[14,8],ffn_grid_resolution_list=[14,14],
            edge_channels=64,use_atom_edge_embedding=True,use_envelope=True,
            attn_activation='sep-merge_gates2_swiglu',ffn_activation='sep-merge_gates2_swiglu',use_grid_mlp=True,
            use_gate_force_head=True,use_attn_renorm=True,alpha_drop=0.,attn_mask_rate=0.,attn_weights_drop=0.,
            value_drop=0.,drop_path_rate=0.,proj_drop=0.,ffn_drop=0.,gradient_checkpointing_block_list=[0]*n_layers)
        # One invariant auxiliary channel; same dimension for every arm.
        from .components.equiformer_v3.radial_function import GaussianSmearing
        self.backbone.distance_expansion=GaussianSmearing(0.,4.,64,2.)
        del self.backbone.energy_block
        # Use native differentiable rotation mode so the clean frame encoder
        # gets angular gradients. Checkpointing is disabled: reflected passes
        # have different edge Wigner tensors, which must not be recomputed
        # using the other pass's cached rotation matrices.
        self.backbone.so3_rotation.use_rotation_mask=True
        self.local_graph=AuthorLocalGraph()
        self.local_graph.cutoff = 4.
        self._active_log_snr=None;self.last_edge_count=None;self.last_log_snr=None
        self.node_emb.apply(self.backbone._init_weights);self.time_mlp.apply(self.backbone._init_weights)

    @contextmanager
    def condition_on_log_snr(self,value):
        if self._active_log_snr is not None:raise RuntimeError('Nested log-SNR')
        self._active_log_snr=value
        try:yield
        finally:self._active_log_snr=None

    def _native(self,state,desc,timed,edges,physical_count,batch):
        b,n,_=state.shape;net=self.backbone
        xyz=(state*self.xscale).reshape(b*n,3)
        if edges.shape[1]==0:
            return state*0.+self.node_emb.weight.sum()*0.
        delta=xyz[edges[0]]-xyz[edges[1]];distance=delta.norm(dim=-1)
        net.device=state.device;net.dtype=state.dtype
        net.so3_rotation.set_wigner(deterministic_edge_rot_mat(delta,use_rotation_mask=True))
        radial=net.distance_expansion(distance)
        flag=state.new_zeros(len(distance),1)
        flag[physical_count:]=1.  # Active extra links for either comparator.
        radial=torch.cat([radial,flag],-1)
        # Native envelope formula, evaluated in float64 near the cutoff to
        # avoid cancellation; attention/features stay FP32. Frame links are
        # unconditionally active, not subject to the physical radius cutoff.
        envelope=net.envelope_func(distance.double()).to(state.dtype)
        envelope=torch.where(flag.bool(),torch.ones_like(envelope),envelope)
        z=state.new_zeros(n,dtype=torch.long);z[:self.physical_nodes]=self.atomic_numbers
        if self.use_frame_nodes:z[-3:]=torch.arange(9,12,device=state.device)
        z=z.repeat(b)
        features=net._forward_embedding(z,radial,edges,envelope)
        addition=self.node_emb(desc)+timed[:,None]
        # Scalar-only time/topology injection. Higher irreps start geometric.
        features=features+torch.nn.functional.pad(addition.reshape(b*n,1,-1),(0,0,0,24))
        _,features=net._forward_blocks(features,z[edges[0]],z[edges[1]],radial,edges,envelope,batch)
        output=net.force_block(features,z[edges[0]],z[edges[1]],radial,edges,envelope)
        return output.narrow(1,1,3).reshape(b,n,3)

    def _forward(self,time,state,node_mask,edge_mask=None,context=None,*,noise_level=None):
        if edge_mask is not None or context is not None:raise ValueError('Fixed topology only')
        b,n,_=state.shape
        if n!=self.graph_nodes or not bool((node_mask==1).all()):raise ValueError('Unexpected nodes/mask')
        level=self._active_log_snr if noise_level is None else noise_level
        if level is None:raise RuntimeError('Actual EDM log-SNR required')
        level=level.reshape(-1).to(state)
        if len(level)==1:level=level.expand(b)
        self.last_log_snr=level.detach()
        phase=level[:,None]*self.time_frequencies.to(state)[None]
        timed=self.time_mlp(torch.cat([level[:,None],phase.sin(),phase.cos()],-1))
        static=self.static_node_conditioning.to(state).expand(b,-1,-1)
        if self.use_frame_nodes:static=torch.cat([static,state.new_zeros(b,3,static.shape[-1])],1)
        desc=torch.cat([static,self.roles.to(state).expand(b,-1,-1)],-1)
        xyz=(state*self.xscale).reshape(b*n,3)
        physical=(torch.arange(b,device=state.device)[:,None]*n+torch.arange(self.physical_nodes,device=state.device)[None]).reshape(-1)
        pb=torch.arange(b,device=state.device).repeat_interleave(self.physical_nodes)
        edges,_,_=self.local_graph(xyz[physical],pb,b)
        edges=physical[edges];count=edges.shape[1]
        if self.extra_edges:
            edges=append_nearest_missing_pairs(xyz.reshape(b,n,3),edges)
        if self.use_frame_nodes:
            aux=(self.auxiliary_edges[None]+torch.arange(b,device=state.device)[:,None,None]*n).permute(1,0,2).reshape(2,-1)
            edges=torch.cat([edges,aux],1)
        self.last_edge_count=edges.shape[1]
        
        batch=torch.arange(b,device=state.device).repeat_interleave(n)
        output=self._native(state,desc,timed,edges,count,batch)
        velocity=utils.remove_mean_with_mask(output[:,:self.physical_nodes],node_mask[:,:self.physical_nodes])
        if self.use_frame_nodes:velocity=torch.cat([velocity,state.new_zeros(b,3,3)],1)
        return velocity
