import torch
import torch.nn as nn

class EvidenceRouter(nn.Module):
    def __init__(self,c=256,hidden=64):
        super().__init__()
        self.app_norm=nn.LayerNorm(c)
        self.sem_norm=nn.LayerNorm(c)
        self.rel_norm=nn.LayerNorm(c)
        self.router=nn.Sequential(
            nn.Linear(6,hidden),nn.GELU(),
            nn.Linear(hidden,3)
        )
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)

    def forward(self,query,boxes,app,sem,rel):
        f_app=self.app_norm(app["f_app"])
        f_sem=self.sem_norm(sem["f_sem"])
        f_rel=self.rel_norm(rel["f_rel"])
        scale=torch.sqrt((boxes[...,2:3]*boxes[...,3:4]).clamp_min(1e-8))
        cues=torch.cat([
            app["s_app"],sem["s_sem"],rel["s_rel"],
            rel["offset_mag"],scale,rel["context_conf"]
        ],-1)
        weights=torch.softmax(self.router(cues),-1)
        w_app,w_sem,w_rel=weights.split(1,-1)
        f_mix=w_app*f_app+w_sem*f_sem+w_rel*f_rel
        f_final=query+f_mix
        return {
            "f_mix":f_mix,
            "f_final":f_final,
            "router_weights":weights,
            "w_app":w_app,
            "w_sem":w_sem,
            "w_rel":w_rel,
            "object_scale":scale,
            "router_cues":cues
        }

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=EvidenceRouter().to(device)
    B,Q,C=1,128,256
    query=torch.randn(B,Q,C,device=device)
    boxes=torch.cat([
        torch.rand(B,Q,2,device=device)*.8+.1,
        torch.full((B,Q,2),.12,device=device)
    ],-1)
    app={
        "f_app":torch.randn(B,Q,C,device=device),
        "s_app":torch.rand(B,Q,1,device=device)
    }
    sem={
        "f_sem":torch.randn(B,Q,C,device=device),
        "s_sem":torch.rand(B,Q,1,device=device)
    }
    rel={
        "f_rel":torch.randn(B,Q,C,device=device),
        "s_rel":torch.full((B,Q,1),.5,device=device),
        "offset_mag":torch.zeros(B,Q,1,device=device),
        "context_conf":torch.rand(B,Q,1,device=device)
    }
    with torch.no_grad():
        out=model(query,boxes,app,sem,rel)
    for k,v in out.items():
        print(k,":",v.shape)
    print("first weights:",out["router_weights"][0,0])
    print("weight sum:",out["router_weights"][0,0].sum().item())