import torch
import torch.nn as nn
from torchvision.ops import roi_align

class AppearanceExpert(nn.Module):
    def __init__(self,c=256,roi_size=7):
        super().__init__()
        self.roi_size=roi_size
        self.roi_encoder=nn.Sequential(
            nn.Conv2d(c,c,3,1,1,bias=False),
            nn.GroupNorm(32,c),nn.GELU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.fuse=nn.Sequential(
            nn.Linear(c*4,c*2),nn.GELU(),
            nn.Linear(c*2,c),nn.LayerNorm(c)
        )
        self.score=nn.Sequential(
            nn.Linear(c,c//2),nn.GELU(),
            nn.Linear(c//2,1),nn.Sigmoid()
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
        rois=self._rois(boxes,H,W)
        x=roi_align(feat,rois,output_size=self.roi_size,spatial_scale=1.0,
                    sampling_ratio=2,aligned=True)
        x=self.roi_encoder(x).flatten(1)
        return x.view(B,Q,-1)

    def forward(self,memory,boxes):
        feats=[self._extract(memory[k],boxes) for k in ["m2","m3","m4","m5"]]
        f_app=self.fuse(torch.cat(feats,-1))
        s_app=self.score(f_app)
        return {"f_app":f_app,"s_app":s_app}

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=AppearanceExpert().to(device)
    memory={
        "m2":torch.randn(1,256,128,128,device=device),
        "m3":torch.randn(1,256,64,64,device=device),
        "m4":torch.randn(1,256,32,32,device=device),
        "m5":torch.randn(1,256,16,16,device=device)
    }
    center=torch.rand(1,128,2,device=device)*0.8+0.1
    wh=torch.full((1,128,2),0.12,device=device)
    boxes=torch.cat([center,wh],-1)
    with torch.no_grad():
        out=model(memory,boxes)
    print("f_app :",out["f_app"].shape)
    print("s_app :",out["s_app"].shape)
    print("score range:",out["s_app"].min().item(),out["s_app"].max().item())