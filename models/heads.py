import torch
import torch.nn as nn

def inverse_sigmoid(x,eps=1e-5):
    x=x.clamp(eps,1-eps)
    return torch.log(x/(1-x))

class PredictionHeads(nn.Module):
    def __init__(self,c=256,num_classes=2):
        super().__init__()
        self.cls_head=nn.Sequential(nn.Linear(c,c),nn.GELU(),nn.Linear(c,num_classes))
        self.box_head=nn.Sequential(nn.Linear(c,c),nn.GELU(),nn.Linear(c,c),nn.GELU(),nn.Linear(c,4))
        self.pixel_proj=nn.Sequential(
            nn.Conv2d(c,c,3,1,1,bias=False),nn.GroupNorm(32,c),nn.GELU(),
            nn.Conv2d(c,c,1)
        )
        self.mask_embed=nn.Sequential(nn.Linear(c,c),nn.GELU(),nn.Linear(c,c))
        nn.init.zeros_(self.box_head[-1].weight)
        nn.init.zeros_(self.box_head[-1].bias)

    def forward(self,f_final,query_boxes,memory):
        pred_logits=self.cls_head(f_final)
        delta=self.box_head(f_final)
        pred_boxes=torch.sigmoid(inverse_sigmoid(query_boxes)+delta)
        pixel=self.pixel_proj(memory["m2"])
        mask_embed=self.mask_embed(f_final)
        pred_masks=torch.einsum("bqc,bchw->bqhw",mask_embed,pixel)
        return {
            "pred_logits":pred_logits,
            "pred_boxes":pred_boxes,
            "pred_masks":pred_masks
        }

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=PredictionHeads().to(device)
    B,Q,C=1,128,256
    f_final=torch.randn(B,Q,C,device=device)
    query_boxes=torch.cat([
        torch.rand(B,Q,2,device=device)*.8+.1,
        torch.full((B,Q,2),.12,device=device)
    ],-1)
    memory={"m2":torch.randn(B,C,128,128,device=device)}
    with torch.no_grad():
        out=model(f_final,query_boxes,memory)
    for k,v in out.items():
        print(k,":",v.shape)
    print("box range:",out["pred_boxes"].min().item(),out["pred_boxes"].max().item())
    print("first logits:",out["pred_logits"][0,0])