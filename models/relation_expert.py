import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def sample_points(feat,points):
    x=F.grid_sample(feat,points*2-1,mode="bilinear",padding_mode="border",align_corners=False)
    return x.permute(0,2,3,1)

class RelationExpert(nn.Module):
    def __init__(self,c=256,dirs=8,scales=(.75,1.25,1.75),heads=8,layers=2,offset_scale=.5):
        super().__init__()
        self.K=dirs*len(scales)
        self.offset_scale=offset_scale
        theta=torch.arange(dirs).float()*2*math.pi/dirs
        rho=torch.tensor(scales).float()
        self.register_buffer("theta",theta[:,None].expand(dirs,len(scales)).reshape(-1))
        self.register_buffer("rho",rho[None,:].expand(dirs,len(scales)).reshape(-1))
        self.register_buffer("dir_idx",torch.arange(dirs)[:,None].expand(dirs,len(scales)).reshape(-1))
        self.register_buffer("scale_idx",torch.arange(len(scales))[None,:].expand(dirs,len(scales)).reshape(-1))

        self.map_fuse=nn.Sequential(
            nn.Conv2d(c*2,c,1,bias=False),nn.GroupNorm(32,c),nn.GELU(),
            nn.Conv2d(c,c,3,1,1,bias=False),nn.GroupNorm(32,c),nn.GELU()
        )
        self.offset=nn.Sequential(nn.Linear(c,c),nn.GELU(),nn.Linear(c,self.K*2))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

        self.dir_embed=nn.Embedding(dirs,c)
        self.scale_embed=nn.Embedding(len(scales),c)
        self.center_embed=nn.Parameter(torch.zeros(1,1,c))

        layer=nn.TransformerEncoderLayer(c,heads,c*4,activation="gelu",batch_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers)

        self.rel=nn.Sequential(nn.Linear(c*4,c*2),nn.GELU(),nn.Linear(c*2,c),nn.LayerNorm(c))
        self.compare=nn.Sequential(nn.Linear(c*4,c*2),nn.GELU(),nn.Linear(c*2,c),nn.LayerNorm(c))
        self.alpha=nn.Sequential(nn.Linear(c,c//2),nn.GELU(),nn.Linear(c//2,1),nn.Sigmoid())
        self.score=nn.Sequential(nn.Linear(c,c//2),nn.GELU(),nn.Linear(c//2,1),nn.Sigmoid())
        nn.init.zeros_(self.score[-2].weight)
        nn.init.zeros_(self.score[-2].bias)
        self.out=nn.Sequential(nn.Linear(c,c),nn.GELU(),nn.LayerNorm(c))

    def _map(self,f):
        p2=f["p2"]
        p3=F.interpolate(f["p3"],size=p2.shape[-2:],mode="bilinear",align_corners=False)
        return self.map_fuse(torch.cat([p2,p3],1))

    def _base_points(self,boxes):
        cx,cy,w,h=boxes.unbind(-1)
        dx=w[...,None]*.5*self.rho*torch.cos(self.theta)
        dy=h[...,None]*.5*self.rho*torch.sin(self.theta)
        return torch.stack([cx[...,None]+dx,cy[...,None]+dy],-1).clamp(0,1)

    def _relations(self,center,context):
        center=center.expand(-1,-1,self.K,-1)
        return self.rel(torch.cat([center,context,torch.abs(center-context),center*context],-1))

    def forward(self,f1,f2,boxes,query):
        B,Q=boxes.shape[:2]
        m1,m2=self._map(f1),self._map(f2)
        center=boxes[...,:2]
        base=self._base_points(boxes)

        raw=torch.tanh(self.offset(query)).view(B,Q,self.K,2)
        scale=boxes[...,2:].unsqueeze(2)*self.offset_scale
        p1=base
        p2=(base+raw*scale).clamp(0,1)
        delta=p2-p1

        c1=sample_points(m1,center[:,:,None,:])
        c2=sample_points(m2,center[:,:,None,:])
        n1=sample_points(m1,p1)
        n2=sample_points(m2,p2)

        pos_ctx=self.dir_embed(self.dir_idx)+self.scale_embed(self.scale_idx)
        pos=torch.cat([self.center_embed,pos_ctx.unsqueeze(0)],1)

        t1=torch.cat([c1,n1],2).reshape(B*Q,self.K+1,-1)+pos
        t2=torch.cat([c2,n2],2).reshape(B*Q,self.K+1,-1)+pos
        z1=self.encoder(t1).view(B,Q,self.K+1,-1)
        z2=self.encoder(t2).view(B,Q,self.K+1,-1)

        r1=self._relations(z1[:,:,:1],z1[:,:,1:])
        r2=self._relations(z2[:,:,:1],z2[:,:,1:])
        comp=self.compare(torch.cat([r1,r2,torch.abs(r1-r2),r1*r2],-1))

        alpha=self.alpha(comp)
        rel_score=self.score(comp)
        f_rel=self.out((comp*alpha).sum(2)/alpha.sum(2).clamp_min(1e-6))
        s_rel=(rel_score*alpha).sum(2)/alpha.sum(2).clamp_min(1e-6)

        diag=torch.sqrt(boxes[...,2]**2+boxes[...,3]**2).clamp_min(1e-6)
        offset_mag=(torch.norm(delta,dim=-1)/diag[:,:,None]).mean(-1,keepdim=True)
        context_conf=alpha.mean(2)

        return {
            "f_rel":f_rel,
            "s_rel":s_rel,
            "offset_mag":offset_mag,
            "context_conf":context_conf,
            "relation_weights":alpha,
            "relation_offsets":delta
        }

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=RelationExpert().to(device)

    f1={
        "p2":torch.randn(1,256,128,128,device=device),
        "p3":torch.randn(1,256,64,64,device=device)
    }
    f2={k:torch.randn_like(v) for k,v in f1.items()}
    center=torch.rand(1,128,2,device=device)*.8+.1
    wh=torch.full((1,128,2),.12,device=device)
    boxes=torch.cat([center,wh],-1)
    query=torch.randn(1,128,256,device=device)

    with torch.no_grad():
        out=model(f1,f2,boxes,query)

    for k,v in out.items():
        print(k,":",v.shape)
    print("s_rel range:",out["s_rel"].min().item(),out["s_rel"].max().item())
    print("offset mean:",out["offset_mag"].mean().item())
    print("context conf:",out["context_conf"].mean().item())