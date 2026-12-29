import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self,c1,c2,s=1):
        super().__init__()
        self.block=nn.Sequential(
            nn.Conv2d(c1,c2,3,s,1,bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU()
        )
    def forward(self,x):
        return self.block(x)


class DetailStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.s1=ConvBlock(3,64,2)
        self.s2=ConvBlock(64,128,2)
        self.s3=ConvBlock(128,256,2)
        self.s4=ConvBlock(256,256,2)

    def forward(self,x):
        x=self.s1(x)
        d2=self.s2(x)     # [B,128,128,128]
        d3=self.s3(d2)    # [B,256,64,64]
        d4=self.s4(d3)    # [B,256,32,32]
        return d2,d3,d4


class SemanticDetailFusion(nn.Module):
    def __init__(self,c=256):
        super().__init__()
        self.gate=nn.Conv2d(c*2,c,1)
        self.refine=nn.Sequential(
            nn.Conv2d(c,c,3,1,1,bias=False),
            nn.BatchNorm2d(c),
            nn.GELU()
        )

    def forward(self,semantic,detail):
        g=torch.sigmoid(self.gate(torch.cat([semantic,detail],1)))
        return self.refine(semantic+g*detail)


class FPN(nn.Module):
    def __init__(self,c=256):
        super().__init__()
        self.p2_proj=nn.Conv2d(128,c,1)
        self.p3_proj=nn.Conv2d(256,c,1)
        self.p2_smooth=nn.Conv2d(c,c,3,1,1)
        self.p3_smooth=nn.Conv2d(c,c,3,1,1)
        self.p4_smooth=nn.Conv2d(c,c,3,1,1)
        self.p5=nn.Conv2d(c,c,3,2,1)

    def forward(self,d2,d3,p4):
        p3=self.p3_proj(d3)+F.interpolate(p4,size=d3.shape[-2:],mode="bilinear",align_corners=False)
        p2=self.p2_proj(d2)+F.interpolate(p3,size=d2.shape[-2:],mode="bilinear",align_corners=False)
        p2=self.p2_smooth(p2)
        p3=self.p3_smooth(p3)
        p4=self.p4_smooth(p4)
        p5=self.p5(p4)
        return p2,p3,p4,p5


class SharedBackbone(nn.Module):
    def __init__(self,dino,dino_dim=768,hidden_dim=256,freeze_dino=True):
        super().__init__()
        self.dino=dino
        self.freeze_dino=freeze_dino
        self.detail=DetailStem()
        self.semantic_proj=nn.Sequential(
            nn.Conv2d(dino_dim,hidden_dim,1,bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU()
        )
        self.fusion=SemanticDetailFusion(hidden_dim)
        self.fpn=FPN(hidden_dim)

        if freeze_dino:
            for p in self.dino.parameters():
                p.requires_grad=False

    def _dino_forward(self,x):
        if self.freeze_dino:
            self.dino.eval()
            with torch.no_grad():
                feat=self.dino.get_intermediate_layers(x,n=1,reshape=True,norm=True)[0]
        else:
            feat=self.dino.get_intermediate_layers(x,n=1,reshape=True,norm=True)[0]

        if isinstance(feat,(tuple,list)):
            feat=feat[0]

        if feat.dim()==3:
            B,N,C=feat.shape
            H=int(math.sqrt(N))
            if H*H!=N:
                raise RuntimeError(f"DINO token数量无法转二维特征图: N={N}")
            feat=feat.transpose(1,2).reshape(B,C,H,H)

        return feat

    def forward(self,x):
        d2,d3,d4=self.detail(x)
        semantic_raw=self._dino_forward(x)
        semantic=self.semantic_proj(semantic_raw)

        if semantic.shape[-2:]!=d4.shape[-2:]:
            semantic=F.interpolate(semantic,size=d4.shape[-2:],mode="bilinear",align_corners=False)

        p4=self.fusion(semantic,d4)
        p2,p3,p4,p5=self.fpn(d2,d3,p4)

        return {
            "p2":p2,
            "p3":p3,
            "p4":p4,
            "p5":p5,
            "semantic":semantic
        }


# 只用于检查网络维度，正式训练时换成真实DINOv3
class DummyDINO(nn.Module):
    def __init__(self,dim=768):
        super().__init__()
        self.proj=nn.Conv2d(3,dim,16,16)

    def get_intermediate_layers(self,x,n=1,reshape=True,norm=True):
        return [self.proj(x)]


if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"

    dino=DummyDINO(768).to(device)
    model=SharedBackbone(
        dino=dino,
        dino_dim=768,
        hidden_dim=256,
        freeze_dino=True
    ).to(device)

    x=torch.randn(2,3,512,512).to(device)

    with torch.no_grad():
        out=model(x)

    print("input:",x.shape)
    for k,v in out.items():
        print(k,":",v.shape)