import math
import torch
import torch.nn as nn
import numpy as np
from config import *

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dim = dim
    def forward(self, t):
        device = t.device; half = self.dim // 2
        emb = math.log(10000)/(half-1)
        emb = torch.exp(torch.arange(half,device=device)*-emb)
        emb = t[:,None].float()*emb[None,:]
        return torch.cat([torch.sin(emb),torch.cos(emb)],dim=-1)

def get_1d_sinusoidal_pos_embed(seq_len, dim, device="cpu"):
    half=dim//2; emb=math.log(10000)/(half-1)
    emb=torch.exp(torch.arange(half,device=device)*-emb)
    pos=torch.arange(seq_len,device=device).float()
    emb=pos[:,None]*emb[None,:]
    return torch.cat([torch.sin(emb),torch.cos(emb)],dim=-1).unsqueeze(0)

class PatchEmbed(nn.Module):
    def __init__(self, in_channels, hidden_size, patch_size, img_size):
        super().__init__()
        self.proj = nn.Conv2d(in_channels, hidden_size, patch_size, patch_size)
    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1,2)

class DPFFN(nn.Module):
    def __init__(self, dim, hidden_dim=None, dw_kernel=3, dropout=0.0):
        super().__init__()
        hidden_dim = hidden_dim or dim*4
        self.pw1 = nn.Linear(dim, hidden_dim)
        self.dw = nn.Conv1d(hidden_dim, hidden_dim, dw_kernel, padding=dw_kernel//2, groups=hidden_dim)
        self.act = nn.GELU()
        self.pw2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        i=x; x=self.pw1(x).transpose(1,2); x=self.dw(x); x=self.act(x).transpose(1,2)
        return self.pw2(x)+i

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.n1=nn.LayerNorm(dim,elementwise_affine=False)
        self.attn=nn.MultiheadAttention(dim,num_heads,dropout,batch_first=True)
        self.n2=nn.LayerNorm(dim,elementwise_affine=False)
        self.ffn=DPFFN(dim,int(dim*mlp_ratio),dropout=dropout)
    def forward(self,x,g1,b1,g2,b2):
        x=x+self.attn(self.n1(x)*(1+g1)+b1,self.n1(x)*(1+g1)+b1,self.n1(x)*(1+g1)+b1)[0]
        return self.ffn(self.n2(x)*(1+g2)+b2)

class MelDiffusion(nn.Module):
    def __init__(self, in_channels=1, hidden_size=HIDDEN_SIZE, patch_size=PATCH_SIZE_MODEL, mel_bins=N_MELS, time_steps=MEL_TIME_STEPS, depth=DEPTH, num_heads=NUM_HEADS, mlp_ratio=MLP_RATIO, dropout=DROPOUT, num_classes=NUM_MODULATIONS, betas=None):
        super().__init__()
        self.hidden_size=hidden_size; self.patch_size=patch_size; self.mel_bins=mel_bins; self.depth=depth; self.num_classes=num_classes
        if time_steps is None: time_steps=mel_bins
        if betas is None: self._setup(DIFFUSION_TIMESTEPS)
        else: self.betas=betas
        self.num_timesteps=len(self.betas); self.time_steps=time_steps
        ted=hidden_size*4
        self.t_mlp=nn.Sequential(SinusoidalPosEmb(hidden_size),nn.Linear(hidden_size,ted),nn.GELU(),nn.Linear(ted,ted))
        self.l_emb=nn.Embedding(num_classes,ted)
        self.t_proj=nn.Linear(ted,hidden_size)
        self.p_embed=None
        self.blocks=nn.ModuleList([TransformerBlock(hidden_size,num_heads,mlp_ratio,dropout) for _ in range(depth)])
        self.p_unembed=None; self.out_c=in_channels
        self.ada=nn.Linear(hidden_size,depth*4); self.dec=nn.Linear(hidden_size,2)
        self._init()
    def _setup(self,nt,s=0.008):
        t=np.linspace(0,nt,nt+1); f=t/nt+s; ac=np.cos(f/(1+s)*np.pi/2)**2; ac/=ac[0]
        b=np.clip(1-ac[1:]/ac[:-1],0.0001,0.02).astype(np.float32)
        self.register_buffer('bt',torch.from_numpy(b)); self.betas=b
    def _init(self):
        for m in self.modules():
            if isinstance(m,(nn.Linear,nn.Conv2d,nn.Conv1d)):
                if m is self.p_unembed or m is self.dec or m is self.ada:
                    nn.init.normal_(m.weight, 0, 0.01)
                else:
                    nn.init.xavier_uniform_(m.weight)
            b = getattr(m, 'bias', None)
            if b is not None: nn.init.zeros_(b)
    def forward(self,x,t,labels=None):
        B=x.shape[0]; dev=x.device; nb=len(self.blocks)
        te=self.t_mlp(t)
        if labels is not None: te=te+self.l_emb(labels)
        te=self.t_proj(te); _,_,H,W=x.shape; pH=self.patch_size
        if self.p_embed is None or self.p_embed.proj.weight.shape[-1]!=pH:
            self.p_embed=PatchEmbed(x.shape[1],self.hidden_size,pH,(H,W)).to(dev)
        x=self.p_embed(x); _,N,D=x.shape
        x=x+get_1d_sinusoidal_pos_embed(N,D,dev).to(dev)
        ap=self.ada(te).unflatten(-1,(nb,4))
        for i,b in enumerate(self.blocks):
            x=b(x,ap[:,i,0:1].unsqueeze(1),ap[:,i,1:2].unsqueeze(1),ap[:,i,2:3].unsqueeze(1),ap[:,i,3:4].unsqueeze(1))
        dp=self.dec(te)
        x=x*(1+dp[:,0:1].unsqueeze(1))+dp[:,1:2].unsqueeze(1)
        B,N,D=x.shape; oh=H//pH; ow=N//oh
        x=x.transpose(1,2).reshape(B,D,oh,ow)
        if self.p_unembed is None or self.p_unembed.in_channels!=D:
            self.p_unembed=nn.ConvTranspose2d(D,self.out_c,pH,pH).to(dev)
        return self.p_unembed(x)
    def q_sample(self,xs,t,noise=None):
        if noise is None: noise=torch.randn_like(xs)
        bt=self.bt.to(xs.device); ac=torch.cumprod(1-bt,dim=0)
        at=ac[t].view(-1,1,1,1)
        return torch.sqrt(at)*xs+torch.sqrt(1-at)*noise

class DDIMSampler:
    def __init__(self,model,ns=DDIM_SAMPLING_STEPS,eta=DDIM_ETA,gs=2.0):
        self.model=model; self.ns=ns; self.eta=eta; self.gs=gs
        self.ac=torch.cumprod(1-model.bt,dim=0); self._sch()
    def _sch(self):
        s=torch.linspace(len(self.ac)-1,0,self.ns+1).long()
        self.ts=s[:-1]; self.nts=s[1:]
    @torch.no_grad()
    def sample(self,shape,labels=None,device='cuda',ua=False):
        x=torch.randn(shape,device=device); ac=self.ac.to(device)
        for i in range(self.ns):
            t=self.ts[i].to(device); tn=self.nts[i].to(device); tb=t.expand(shape[0])
            with torch.amp.autocast('cuda') if ua else torch.no_grad():
                if self.gs>1.0 and labels is not None:
                    nc=self.model(x,tb,labels=labels); nu=self.model(x,tb,labels=None)
                    npred=nu+self.gs*(nc-nu)
                else: npred=self.model(x,tb,labels=labels)
            at=ac[t]; an=ac[tn] if tn.item()>=0 else torch.tensor(1.0,device=device)
            sat=torch.sqrt(at).clamp(min=1e-8)
            x0=(x-torch.sqrt((1-at).clamp(min=0))*npred)/sat
            x=torch.sqrt(an)*x0+torch.sqrt((1-an).clamp(min=0))*npred
        return x
