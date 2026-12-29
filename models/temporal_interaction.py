import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossUpdate(nn.Module):
    def __init__(self,c=256,heads=8,drop=0.0):
        super().__init__()
        self.nq=nn.LayerNorm(c)
        self.nkv=nn.LayerNorm(c)
        self.attn=nn.MultiheadAttention(c,heads,dropout=drop,batch_first=True)
        self.gate=nn.Sequential(nn.Linear(c*3,c),nn.Sigmoid())
        self.nffn=nn.LayerNorm(c)
        self.ffn=nn.Sequential(nn.Linear(c,c*4),nn.GELU(),nn.Dropout(drop),nn.Linear(c*4,c))
    def forward(self,q,kv):
        qn=self.nq(q)
        kvn=self.nkv(kv)
        cross=self.attn(qn,kvn,kvn,need_weights=False)[0]
        g=self.gate(torch.cat([q,cross,torch.abs(q-cross)],-1))
        x=q+g*cross
        return x+self.ffn(self.nffn(x))


class LocalBiCross(nn.Module):
    def __init__(self,c=256,heads=8,ws=8):
        super().__init__()
        self.ws=ws
        self.cross1=CrossUpdate(c,heads)
        self.cross2=CrossUpdate(c,heads)

    def _pad(self,x,stride):
        H,W=x.shape[-2:]
        ws=self.ws
        ph=0 if H<=ws else (stride-(H-ws)%stride)%stride
        pw=0 if W<=ws else (stride-(W-ws)%stride)%stride
        if H<ws: ph=ws-H
        if W<ws: pw=ws-W
        return F.pad(x,(0,pw,0,ph)),(H,W)

    def _partition(self,x,stride):
        B,C,H,W=x.shape
        ws=self.ws
        u=F.unfold(x,kernel_size=ws,stride=stride)
        L=u.shape[-1]
        u=u.transpose(1,2).reshape(B,L,C,ws*ws).permute(0,1,3,2)
        return u.reshape(B*L,ws*ws,C),L

    def _reverse(self,w,B,C,H,W,L,stride):
        ws=self.ws
        w=w.reshape(B,L,ws*ws,C).permute(0,1,3,2).reshape(B,L,C*ws*ws).transpose(1,2)
        out=F.fold(w,(H,W),kernel_size=ws,stride=stride)
        ones=torch.ones((B,1,H,W),device=w.device,dtype=w.dtype)
        norm=F.fold(F.unfold(ones,kernel_size=ws,stride=stride),(H,W),kernel_size=ws,stride=stride)
        return out/norm.clamp_min(1e-6)

    def _cross(self,x1,x2,module,stride):
        B,C= x1.shape[:2]
        x1,shape=self._pad(x1,stride)
        x2,_=self._pad(x2,stride)
        H,W=x1.shape[-2:]
        t1,L=self._partition(x1,stride)
        t2,_=self._partition(x2,stride)
        y1=module(t1,t2)
        y2=module(t2,t1)
        y1=self._reverse(y1,B,C,H,W,L,stride)
        y2=self._reverse(y2,B,C,H,W,L,stride)
        h,w=shape
        return y1[:,:,:h,:w],y2[:,:,:h,:w]

    def forward(self,x1,x2):
        # 第一次：非重叠局部窗口
        x1,x2=self._cross(x1,x2,self.cross1,self.ws)
        # 第二次：50%重叠窗口，建立跨窗口对应
        x1,x2=self._cross(x1,x2,self.cross2,self.ws//2)
        return x1,x2


class GlobalBiCross(nn.Module):
    def __init__(self,c=256,heads=8,kv_size=16):
        super().__init__()
        self.kv_size=kv_size
        self.cross=CrossUpdate(c,heads)

    def _tokens(self,x):
        return x.flatten(2).transpose(1,2)

    def _kv_tokens(self,x):
        H,W=x.shape[-2:]
        s=min(self.kv_size,H,W)
        if H!=s or W!=s: x=F.adaptive_avg_pool2d(x,(s,s))
        return self._tokens(x)

    def forward(self,x1,x2):
        B,C,H,W=x1.shape
        q1,q2=self._tokens(x1),self._tokens(x2)
        kv1,kv2=self._kv_tokens(x1),self._kv_tokens(x2)
        y1=self.cross(q1,kv2).transpose(1,2).reshape(B,C,H,W)
        y2=self.cross(q2,kv1).transpose(1,2).reshape(B,C,H,W)
        return y1,y2


class CrossTemporalInteraction(nn.Module):
    def __init__(self,c=256,heads=8,window_size=8):
        super().__init__()
        self.p2=LocalBiCross(c,heads,window_size)
        self.p3=LocalBiCross(c,heads,window_size)
        self.p4=GlobalBiCross(c,heads,16)
        self.p5=GlobalBiCross(c,heads,16)

    def forward(self,f1,f2):
        o1,o2={},{}
        o1["p2"],o2["p2"]=self.p2(f1["p2"],f2["p2"])
        o1["p3"],o2["p3"]=self.p3(f1["p3"],f2["p3"])
        o1["p4"],o2["p4"]=self.p4(f1["p4"],f2["p4"])
        o1["p5"],o2["p5"]=self.p5(f1["p5"],f2["p5"])
        return o1,o2


if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=CrossTemporalInteraction().to(device)

    f1={
        "p2":torch.randn(1,256,128,128,device=device),
        "p3":torch.randn(1,256,64,64,device=device),
        "p4":torch.randn(1,256,32,32,device=device),
        "p5":torch.randn(1,256,16,16,device=device)
    }
    f2={k:torch.randn_like(v) for k,v in f1.items()}

    with torch.no_grad():
        o1,o2=model(f1,f2)

    for k in ["p2","p3","p4","p5"]:
        print(f"T1 {k}: {o1[k].shape} | T2 {k}: {o2[k].shape}")