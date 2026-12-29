import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

class CrossBlock(nn.Module):
    def __init__(self,c=256,heads=8):
        super().__init__()
        self.nq=nn.LayerNorm(c)
        self.nkv=nn.LayerNorm(c)
        self.attn=nn.MultiheadAttention(c,heads,batch_first=True)
        self.nffn=nn.LayerNorm(c)
        self.ffn=nn.Sequential(nn.Linear(c,c*4),nn.GELU(),nn.Linear(c*4,c))
    def forward(self,q,kv):
        x=q+self.attn(self.nq(q),self.nkv(kv),self.nkv(kv),need_weights=False)[0]
        return x+self.ffn(self.nffn(x))

class SemanticExpert(nn.Module):
    def __init__(self,c=256,roi_size=7,heads=8):
        super().__init__()
        self.roi_size=roi_size
        self.pos=nn.Parameter(torch.zeros(1,roi_size*roi_size,c))
        nn.init.trunc_normal_(self.pos,std=.02)
        self.cross=CrossBlock(c,heads)
        self.fuse=nn.Sequential(
            nn.Linear(c*4,c*2),nn.GELU(),
            nn.Linear(c*2,c),nn.LayerNorm(c)
        )

    def _rois(self,boxes,H,W):
        B,Q,_=boxes.shape
        cx,cy,w,h=boxes.unbind(-1)
        x1=((cx-w/2)*W).clamp(0,W-1)
        y1=((cy-h/2)*H).clamp(0,H-1)
        x2=((cx+w/2)*W).clamp(0,W-1)
        y2=((cy+h/2)*H).clamp(0,H-1)
        batch=torch.arange(B,device=boxes.device)[:,None].expand(B,Q).reshape(-1).float()
        return torch.stack([batch,x1.reshape(-1),y1.reshape(-1),x2.reshape(-1),y2.reshape(-1)],1)

    def _extract(self,feat,boxes):
        B,Q=boxes.shape[:2]
        H,W=feat.shape[-2:]
        x=roi_align(feat,self._rois(boxes,H,W),output_size=self.roi_size,
                    spatial_scale=1.0,sampling_ratio=2,aligned=True)
        return x.flatten(2).transpose(1,2).view(B,Q,self.roi_size*self.roi_size,-1)

    def forward(self,sem1,sem2,boxes):
        B,Q=boxes.shape[:2]
        t1=self._extract(sem1,boxes)+self.pos.view(1,1,-1,self.pos.shape[-1])
        t2=self._extract(sem2,boxes)+self.pos.view(1,1,-1,self.pos.shape[-1])
        t1=t1.view(B*Q,-1,t1.shape[-1])
        t2=t2.view(B*Q,-1,t2.shape[-1])
        z1=self.cross(t1,t2)
        z2=self.cross(t2,t1)
        e1=z1.mean(1).view(B,Q,-1)
        e2=z2.mean(1).view(B,Q,-1)
        s_sem=((F.cosine_similarity(e1,e2,dim=-1)+1)*0.5).unsqueeze(-1).clamp(0,1)
        f_sem=self.fuse(torch.cat([e1,e2,torch.abs(e1-e2),e1*e2],-1))
        return {"f_sem":f_sem,"s_sem":s_sem}

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=SemanticExpert().to(device)
    sem1=torch.randn(1,256,32,32,device=device)
    sem2=torch.randn(1,256,32,32,device=device)
    center=torch.rand(1,128,2,device=device)*.8+.1
    wh=torch.full((1,128,2),.12,device=device)
    boxes=torch.cat([center,wh],-1)
    with torch.no_grad():
        out=model(sem1,sem2,boxes)
    print("f_sem :",out["f_sem"].shape)
    print("s_sem :",out["s_sem"].shape)
    print("score range:",out["s_sem"].min().item(),out["s_sem"].max().item())