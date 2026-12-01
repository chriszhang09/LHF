"""CLN025 equiformer_v1 coordinate diffusion adapter."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from .diffusion import utils
from .radius_edges import append_nearest_missing_pairs
from .components.painn import AuthorLocalGraph, PolynomialEnvelope
from e3nn import o3
from .components.equiformer_v1.graph_attention_transformer import TransBlock, GraphAttention, EdgeDegreeEmbeddingNetwork, GaussianRadialBasisLayer, get_norm_layer

def representations(width, symmetry):
    # Authors' L2 SE3 channel ratios; E3 uses natural parity at the same widths.
    # Restricting to 0e/1o/2e avoids normalizing roundoff-only axial/odd
    # channels on locally collinear/isolated noisy graphs. Upstream norm
    # equations and epsilon remain unchanged. SE3 retains all-even labels.
    s, q = width // 2, width // 8
    if symmetry == 'e3':
        hidden = f'{s}x0e+{2*q}x1o+{q}x2e'
        heads = f'{s//4}x0e+{q//2}x1o+{q//4}x2e'
        sh, output = '0e+1o+2e', '1o'
    else:
        hidden = f'{s}x0e+{2*q}x1e+{q}x2e'
        heads = f'{s//4}x0e+{q//2}x1e+{q//4}x2e'
        sh, output = '0e+1e+2e', '1e'
    reps = o3.Irreps(hidden)
    mlp = o3.Irreps([(3*mul, ir) for mul, ir in reps])
    return reps, o3.Irreps(heads), o3.Irreps(sh), mlp, o3.Irreps(output)


class EquiformerDynamics(nn.Module):
    generated_node_nf = 0
    evolve_frame = False
    condition_time = True
    def __init__(self, static, *, symmetry='e3', xscale=4., hidden_nf=256, n_layers=4, use_frame_nodes=False, extra_edges=False):
        super().__init__()
        self.extra_edges = extra_edges
        if hidden_nf < 64 or hidden_nf % 64: raise ValueError('hidden must be a multiple of 64')
        if symmetry == 'se3' and use_frame_nodes: raise ValueError('SE3 baseline is unframed')
        static = torch.as_tensor(static, dtype=torch.float32)
        self.physical_nodes = len(static)
        self.graph_nodes = len(static) + 3*use_frame_nodes
        self.use_frame_nodes, self.symmetry, self.xscale = use_frame_nodes, symmetry, xscale
        self.register_buffer('static_node_conditioning', static[None])
        roles = torch.zeros(self.graph_nodes, 4); roles[:len(static),0] = 1
        if use_frame_nodes: roles[-3:,1:] = torch.eye(3)
        self.register_buffer('roles', roles)
        indices = torch.arange(self.graph_nodes)
        auxiliary = ((indices[:,None]>=len(static)) | (indices[None,:]>=len(static))) & ~torch.eye(self.graph_nodes,dtype=torch.bool)
        self.register_buffer('auxiliary_edges', auxiliary.nonzero().T)
        reps, heads, sh, mlp, output = representations(hidden_nf, symmetry)
        self.irreps, self.irreps_sh = reps, sh
        self.scalar_width = reps[0].mul
        self.node_emb = nn.Linear(static.shape[1]+4, self.scalar_width)
        self.register_buffer('time_frequencies', torch.exp(torch.linspace(0.,-math.log(10000.),16)))
        self.time_mlp = nn.Sequential(nn.Linear(33,self.scalar_width),nn.SiLU(),nn.Linear(self.scalar_width,self.scalar_width))
        self.local_graph = AuthorLocalGraph()
        self.local_graph.cutoff = 4.
        self.rbf = GaussianRadialBasisLayer(128, cutoff=4.)
        self.envelope = PolynomialEnvelope(5)
        edge_nf = 128 + int(use_frame_nodes or extra_edges)
        # Retain the author's degree scale in both framed and unframed models.
        self.degree_emb = EdgeDegreeEmbeddingNetwork(reps,sh,[edge_nf,64,64],15.57930850982666)
        common = dict(irreps_node_input=reps,irreps_node_attr=o3.Irreps('0e'),irreps_edge_attr=sh,
                      fc_neurons=[edge_nf,64,64],irreps_head=heads,num_heads=4,
                      rescale_degree=False,nonlinear_message=True,alpha_drop=0.,proj_drop=0.)
        self.blocks = nn.ModuleList([TransBlock(**common,irreps_node_output=reps,
                                     drop_path_rate=0.,irreps_mlp_mid=mlp,norm_layer='layer') for _ in range(n_layers)])
        self.norm = get_norm_layer('layer')(reps)
        self.head = GraphAttention(**common,irreps_node_output=output)
        # Authors' model-wide initialization: zero ordinary linear biases.
        for module in self.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        self._active_log_snr = None
        self.last_edge_count = None
        self.last_log_snr = None

    @contextmanager
    def condition_on_log_snr(self, value):
        if self._active_log_snr is not None: raise RuntimeError('Nested log-SNR')
        self._active_log_snr = value
        try: yield
        finally: self._active_log_snr = None

    def _forward(self,time,state,node_mask,edge_mask=None,context=None,*,noise_level=None):
        if edge_mask is not None or context is not None: raise ValueError('Fixed topology only')
        b,n,_ = state.shape
        if n != self.graph_nodes or not bool((node_mask==1).all()): raise ValueError('Unexpected nodes/mask')
        level = self._active_log_snr if noise_level is None else noise_level
        if level is None: raise RuntimeError('Actual EDM log-SNR required')
        level = level.reshape(-1).to(state)
        if len(level)==1: level=level.expand(b)
        self.last_log_snr = level.detach()
        phase = level[:,None]*self.time_frequencies.to(state)[None]
        timed = self.time_mlp(torch.cat([level[:,None],phase.sin(),phase.cos()],-1))
        static = self.static_node_conditioning.to(state).expand(b,-1,-1)
        if self.use_frame_nodes: static = torch.cat([static,state.new_zeros(b,3,static.shape[-1])],1)
        scalar = self.node_emb(torch.cat([static,self.roles.to(state).expand(b,-1,-1)],-1))+timed[:,None]
        features = torch.cat([scalar.reshape(b*n,-1),state.new_zeros(b*n,self.irreps.dim-self.scalar_width)],-1)
        xyz = (state*self.xscale).reshape(b*n,3)
        physical = (torch.arange(b,device=state.device)[:,None]*n+torch.arange(self.physical_nodes,device=state.device)[None]).reshape(-1)
        physical_batch = torch.arange(b,device=state.device).repeat_interleave(self.physical_nodes)
        edges,_,_ = self.local_graph(xyz[physical],physical_batch,b)
        edges = physical[edges]; count = edges.shape[1]
        if self.extra_edges:
            edges = append_nearest_missing_pairs(xyz.reshape(b,n,3),edges)
        if self.use_frame_nodes:
            aux = (self.auxiliary_edges[None]+torch.arange(b,device=state.device)[:,None,None]*n).permute(1,0,2).reshape(2,-1)
            edges = torch.cat([edges,aux],1)
        self.last_edge_count = edges.shape[1]
        
        src,dst = edges
        delta = xyz[src]-xyz[dst]
        distance = delta.norm(dim=-1)
        sh = o3.spherical_harmonics(self.irreps_sh,delta,normalize=True,normalization='component')
        # Same compact physical envelope as the PaiNN comparison; auxiliary
        # indicator is outside the envelope and survives any frame distance.
        radial = self.rbf(distance)
        u = distance/4.
        envelope = self.envelope(u.double()).to(radial.dtype)
        radial = radial*envelope[:,None]
        flag = state.new_zeros(len(distance),1); flag[count:]=1.
        if self.use_frame_nodes or self.extra_edges:
            radial = torch.cat([radial,flag],-1)
        batch = torch.arange(b,device=state.device).repeat_interleave(n)
        features = features+self.degree_emb(features,sh,radial,src,dst,batch)
        attr = state.new_ones(b*n,1)
        common = dict(node_attr=attr,edge_src=src,edge_dst=dst,edge_attr=sh,edge_scalars=radial,batch=batch)
        for block in self.blocks: features=block(node_input=features,**common)
        features=self.norm(features,batch=batch)
        velocity=self.head(node_input=features,**common).reshape(b,n,3)[:,:self.physical_nodes]
        velocity=utils.remove_mean_with_mask(velocity,node_mask[:,:self.physical_nodes])
        if self.use_frame_nodes: velocity=torch.cat([velocity,state.new_zeros(b,3,3)],1)
        return velocity
