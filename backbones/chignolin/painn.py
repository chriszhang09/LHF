"""CLN025 painn coordinate diffusion adapter."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from .diffusion import utils
from .radius_edges import append_nearest_missing_pairs
from types import SimpleNamespace
from .components.painn import Dense,RadialBasis,PaiNNMessage,PaiNNUpdate,EwaldBlock,get_k_voxel_grid,pos_svd_frame,AuthorLocalGraph

class EquivariantRMSNorm(nn.Module):
    """Centered scalar and rotation-equivariant vector normalization.

    Applied after messages and after mixing, following Bridge Matching Sampler.
    Vector gains are shared over Cartesian components; vectors have no bias.
    """
    def __init__(self, width, affine=True, eps=1e-6):
        super().__init__()
        self.eps = eps
        if affine:
            self.scalar_weight = nn.Parameter(torch.ones(width))
            self.scalar_bias = nn.Parameter(torch.zeros(width))
            self.vector_weight = nn.Parameter(torch.ones(width))
        else:
            self.register_parameter('scalar_weight', None)
            self.register_parameter('scalar_bias', None)
            self.register_parameter('vector_weight', None)

    def forward(self, scalar, vector, mask=None):
        if mask is not None:
            scalar = torch.where(mask.bool(), scalar, 0.)
            vector = torch.where(mask[..., None].bool(), vector, 0.)
        scalar = scalar - scalar.mean(dim=-1, keepdim=True)
        scalar = scalar / (scalar.square().mean(dim=-1, keepdim=True) + self.eps).sqrt()
        vector = vector / (vector.square().mean(dim=(-2, -1), keepdim=True) + self.eps).sqrt()
        if self.scalar_weight is not None:
            scalar = scalar * self.scalar_weight + self.scalar_bias
            vector = vector * self.vector_weight
        if mask is not None:
            scalar = torch.where(mask.bool(), scalar, 0.)
            vector = torch.where(mask[..., None].bool(), vector, 0.)
        return scalar, vector


class EwaldPaiNNDynamics(nn.Module):
    generated_node_nf=0
    evolve_frame=False
    condition_time=True
    def __init__(self,static,*,xscale=4.,hidden_nf=256,n_layers=4,use_frame_nodes=False,use_ewald=False, extra_edges=False):
        super().__init__()
        self.extra_edges = extra_edges
        static=torch.as_tensor(static,dtype=torch.float32)
        self.physical_nodes=len(static);self.graph_nodes=len(static)+3*use_frame_nodes;self.use_frame_nodes=use_frame_nodes
        self.register_buffer('static_node_conditioning',static[None])
        roles=torch.zeros(self.graph_nodes,4);roles[:len(static),0]=1
        if use_frame_nodes:roles[-3:,1:]=torch.eye(3)
        self.register_buffer('roles',roles)
        indices=torch.arange(self.graph_nodes)
        auxiliary=((indices[:,None]>=self.physical_nodes)|(indices[None,:]>=self.physical_nodes))&~torch.eye(self.graph_nodes,dtype=torch.bool)
        self.register_buffer('auxiliary_edges',auxiliary.nonzero().T)
        self.register_buffer('time_frequencies',torch.exp(torch.linspace(0.,-math.log(10000.),16)))
        width=hidden_nf;layers=n_layers;self.xscale=xscale
        self.node_emb=nn.Linear(static.shape[1]+4,width)
        self.time_mlp=nn.Sequential(nn.Linear(33,width),nn.SiLU(),nn.Linear(width,width))
        self.output_gate=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.vector_output=nn.Linear(width,1,bias=False)
        nn.init.xavier_uniform_(self.vector_output.weight,gain=.01)
        self._active_log_snr=None;self.last_edge_count=None;self.last_log_snr=None
        self.use_ewald=use_ewald
        self.local_graph=AuthorLocalGraph()
        self.local_rbf=RadialBasis(num_radial=128,cutoff=6.)
        self.message_layers=nn.ModuleList([PaiNNMessage(width,128 + int(use_frame_nodes or extra_edges)) for _ in range(layers)])
        self.update_layers=nn.ModuleList([PaiNNUpdate(width) for _ in range(layers)])
        self.norm_after_message=nn.ModuleList([EquivariantRMSNorm(width) for _ in range(layers)])
        self.norm_after_update=nn.ModuleList([EquivariantRMSNorm(width) for _ in range(layers)])
        for message in self.message_layers:
            nn.init.xavier_uniform_(message.rbf_proj.weight,gain=.1)
            nn.init.zeros_(message.rbf_proj.bias)
        # Native upstream no-Ewald branch uses 1/sqrt(2); Ewald uses 1/sqrt(3).
        if use_ewald:
            grid,k_rbf,k_dim=get_k_voxel_grid(.6,.2,128)
            self.register_buffer('k_grid',grid);self.register_buffer('k_rbf',k_rbf)
            self.down=Dense(k_dim,8,activation=None,bias=False)
            self.ewald_blocks=nn.ModuleList([EwaldBlock(self.down,width,8,0,activation='silu',
                use_pbc=False,delta_k=.2,k_rbf_values=self.k_rbf) for _ in range(layers)])
            self.last_fourier_modes=len(grid)
        else:
            self.ewald_blocks=nn.ModuleList()
            self.last_fourier_modes=0
        self.skip_connection_factor=1/math.sqrt(2.+int(use_ewald))

    @contextmanager
    def condition_on_log_snr(self,value):
        if self._active_log_snr is not None:raise RuntimeError('Nested log-SNR conditioning')
        self._active_log_snr=value
        try:yield
        finally:self._active_log_snr=None

    def _forward(self,time,state,node_mask,edge_mask=None,context=None,*,noise_level=None):
        if edge_mask is not None or context is not None:raise ValueError('Fixed topology only')
        b,n,_=state.shape
        assert n==self.graph_nodes and bool((node_mask==1).all())
        level=self._active_log_snr if noise_level is None else noise_level
        if level is None:raise RuntimeError('Actual EDM log-SNR required')
        level=level.reshape(-1).to(state);self.last_log_snr=level.detach()
        phase=level[:,None]*self.time_frequencies.to(state)[None]
        timed=self.time_mlp(torch.cat([level[:,None],phase.sin(),phase.cos()],-1))
        static=self.static_node_conditioning.to(state).expand(b,-1,-1)
        if self.use_frame_nodes:static=torch.cat([static,state.new_zeros(b,3,static.shape[-1])],1)
        desc=torch.cat([static,
            self.roles.to(state).expand(b,-1,-1)],-1)
        scalar=(self.node_emb(desc)+timed[:,None]).reshape(b*n,-1)
        vector=state.new_zeros(b*n,3,scalar.shape[-1])
        xyz=(state*self.xscale).reshape(b*n,3)
        physical_indices=(torch.arange(b,device=state.device)[:,None]*n+torch.arange(self.physical_nodes,device=state.device)[None]).reshape(-1)
        physical_xyz=xyz[physical_indices]
        batch=torch.arange(b,device=state.device).repeat_interleave(self.physical_nodes)
        physical_edges,_,_=self.local_graph(physical_xyz,batch,b)
        edge_index=physical_indices[physical_edges]
        physical_edge_count=edge_index.shape[1]
        if self.extra_edges:
            edge_index=append_nearest_missing_pairs(xyz.reshape(b,n,3),edge_index)
        if self.use_frame_nodes:
            auxiliary=(self.auxiliary_edges[None]+torch.arange(b,device=state.device)[:,None,None]*n).permute(1,0,2).reshape(2,-1)
            assert auxiliary.shape[1]==b*(6*self.physical_nodes+6)
            edge_index=torch.cat([edge_index,auxiliary],1)
        self.last_edge_count=edge_index.shape[1]
        delta=xyz[edge_index[0]]-xyz[edge_index[1]]
        distance=delta.square().sum(-1).clamp_min(1e-12).sqrt()
        direction=delta/distance[:,None]
        rbf=self.local_rbf(distance)
        # The same active-link channel as the existing LHF comparator.
        flag=state.new_zeros(len(distance),1);flag[physical_edge_count:]=1
        if self.use_frame_nodes or self.extra_edges:
            rbf=torch.cat([rbf,flag],-1)
        
        if self.use_ewald:
            canonical=pos_svd_frame(SimpleNamespace(pos=physical_xyz,batch=batch))
            grid=self.k_grid.to(state)[None].expand(b,-1,-1)
        dot=damping=None
        for i,(msg,upd) in enumerate(zip(self.message_layers,self.update_layers)):
            if self.use_ewald:
                physical_update,dot,damping=self.ewald_blocks[i](scalar[physical_indices],canonical,grid,b,batch,dot,damping)
                nonlocal_update=torch.zeros_like(scalar).index_copy(0,physical_indices,physical_update)
            else:
                nonlocal_update=0
            ds,dv=msg(scalar,vector,edge_index,rbf,direction)
            scalar=(scalar+ds+nonlocal_update)*self.skip_connection_factor
            vector=vector+dv
            scalar,vector=self.norm_after_message[i](scalar,vector,node_mask.reshape(b*n,1))
            ds,dv=upd(scalar,vector);scalar=scalar+ds;vector=vector+dv
            scalar,vector=self.norm_after_update[i](scalar,vector,node_mask.reshape(b*n,1))
        velocity=self.vector_output(vector*self.output_gate(scalar)[:,None]).squeeze(-1).reshape(b,n,3)[:,:self.physical_nodes]
        velocity=utils.remove_mean_with_mask(velocity,node_mask[:,:self.physical_nodes])
        if self.use_frame_nodes:velocity=torch.cat([velocity,state.new_zeros(b,3,3)],1)
        return velocity
