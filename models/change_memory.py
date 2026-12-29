import torch
import torch.nn as nn


class ChangeFusion(nn.Module):
    def __init__(self,c=256):
        super().__init__()
        self.fuse=nn.Sequential(
            nn.Conv2d(c*3,c,1,bias=False),
            nn.BatchNorm2d(c),
            nn.GELU(),
            nn.Conv2d(c,c,3,1,1,bias=False),
            nn.BatchNorm2d(c),
            nn.GELU()
        )

    def forward(self,f1,f2):
        x=torch.cat([f1+f2,torch.abs(f1-f2),f1*f2],dim=1)
        return self.fuse(x)


class ChangeMemory(nn.Module):
    def __init__(self,c=256):
        super().__init__()
        self.p2=ChangeFusion(c)
        self.p3=ChangeFusion(c)
        self.p4=ChangeFusion(c)
        self.p5=ChangeFusion(c)

    def forward(self,f1,f2):
        return {
            "m2":self.p2(f1["p2"],f2["p2"]),
            "m3":self.p3(f1["p3"],f2["p3"]),
            "m4":self.p4(f1["p4"],f2["p4"]),
            "m5":self.p5(f1["p5"],f2["p5"])
        }


if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ChangeMemory().to(device)

    f1={
        "p2":torch.randn(1,256,128,128,device=device),
        "p3":torch.randn(1,256,64,64,device=device),
        "p4":torch.randn(1,256,32,32,device=device),
        "p5":torch.randn(1,256,16,16,device=device)
    }
    f2={k:torch.randn_like(v) for k,v in f1.items()}

    with torch.no_grad():
        memory=model(f1,f2)

    for k,v in memory.items():
        print(k,":",v.shape)