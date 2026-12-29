import random
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision.transforms.functional import normalize

class TrainTransform:
    def __init__(self,hflip=.5,vflip=.5,rotate=.25,crop=.35,crop_scale=(.95,1.),
                 color=.20,noise=.10,blur=.05):
        self.hflip=hflip;self.vflip=vflip;self.rotate=rotate
        self.crop=crop;self.crop_scale=crop_scale
        self.color=color;self.noise=noise;self.blur=blur
        self.mean=[.485,.456,.406];self.std=[.229,.224,.225]

    def shared_color(self,a,b):
        bright=random.uniform(.8,1.2)
        contrast=random.uniform(.8,1.2)
        saturation=random.uniform(.9,1.1)
        hue=random.uniform(-.02,.02)
        ops=[
            lambda x:TF.adjust_brightness(x,bright),
            lambda x:TF.adjust_contrast(x,contrast),
            lambda x:TF.adjust_saturation(x,saturation),
            lambda x:TF.adjust_hue(x,hue)
        ]
        order=list(range(4));random.shuffle(order)
        for i in order:a=ops[i](a);b=ops[i](b)
        return a.clamp(0,1),b.clamp(0,1)

    def shared_blur(self,a,b):
        sigma=random.uniform(.1,.8)
        return TF.gaussian_blur(a,[3,3],[sigma,sigma]),TF.gaussian_blur(b,[3,3],[sigma,sigma])

    def shared_noise(self,a,b):
        sigma=random.uniform(.003,.015)
        noise=torch.randn_like(a)*sigma
        return (a+noise).clamp(0,1),(b+noise).clamp(0,1)

    def crop_resize(self,a,b,target):
        boxes=target["boxes"];masks=target["masks"];cm=target["change_mask"]
        H,W=a.shape[-2:];r=random.uniform(*self.crop_scale)
        ch=max(2,round(H*r));cw=max(2,round(W*r))
        top=random.randint(0,H-ch);left=random.randint(0,W-cw)

        a=F.interpolate(a[:,top:top+ch,left:left+cw][None],(H,W),
                        mode="bilinear",align_corners=False)[0]
        b=F.interpolate(b[:,top:top+ch,left:left+cw][None],(H,W),
                        mode="bilinear",align_corners=False)[0]

        if len(masks):
            masks=F.interpolate(
                masks[:,top:top+ch,left:left+cw,None].permute(0,3,1,2).float(),
                (H,W),mode="nearest"
            )[:,0].to(masks.dtype)
        else:
            masks=masks.new_zeros((0,H,W))

        if cm.ndim==2:
            cm=F.interpolate(
                cm[top:top+ch,left:left+cw][None,None].float(),
                (H,W),mode="nearest"
            )[0,0].to(cm.dtype)
        else:
            cm=F.interpolate(
                cm[...,top:top+ch,left:left+cw][None].float(),
                (H,W),mode="nearest"
            )[0].to(cm.dtype)

        n=len(boxes)
        if n:
            x1=(boxes[:,0]-boxes[:,2]/2)*W
            y1=(boxes[:,1]-boxes[:,3]/2)*H
            x2=(boxes[:,0]+boxes[:,2]/2)*W
            y2=(boxes[:,1]+boxes[:,3]/2)*H

            x1=((x1-left)/cw).clamp(0,1);x2=((x2-left)/cw).clamp(0,1)
            y1=((y1-top)/ch).clamp(0,1);y2=((y2-top)/ch).clamp(0,1)

            nw=x2-x1;nh=y2-y1
            keep=(nw*W>=2)&(nh*H>=2)
            if len(masks)==n:keep&=masks.flatten(1).any(1)

            boxes=torch.stack(((x1+x2)/2,(y1+y2)/2,nw,nh),1)[keep]
            masks=masks[keep]

            for k in ("labels","iscrowd"):
                if k in target and torch.is_tensor(target[k]) and target[k].ndim and len(target[k])==n:
                    target[k]=target[k][keep]

            if "area" in target:
                target["area"]=masks.flatten(1).sum(1).float()

        target["boxes"]=boxes
        target["masks"]=masks
        target["change_mask"]=cm
        return a,b,target

    def __call__(self,img1,img2,target):
        target={k:(v.clone() if torch.is_tensor(v) else v) for k,v in target.items()}
        boxes=target["boxes"];masks=target["masks"];cm=target["change_mask"]

        if random.random()<self.hflip:
            img1=torch.flip(img1,[-1]);img2=torch.flip(img2,[-1])
            masks=torch.flip(masks,[-1]);cm=torch.flip(cm,[-1])
            if len(boxes):boxes[:,0]=1.-boxes[:,0]

        if random.random()<self.vflip:
            img1=torch.flip(img1,[-2]);img2=torch.flip(img2,[-2])
            masks=torch.flip(masks,[-2]);cm=torch.flip(cm,[-2])
            if len(boxes):boxes[:,1]=1.-boxes[:,1]

        if random.random()<self.rotate:
            k=random.randint(1,3)
            img1=torch.rot90(img1,k,[-2,-1]);img2=torch.rot90(img2,k,[-2,-1])
            masks=torch.rot90(masks,k,[-2,-1]);cm=torch.rot90(cm,k,[-2,-1])
            if len(boxes):
                cx=boxes[:,0].clone();cy=boxes[:,1].clone()
                w=boxes[:,2].clone();h=boxes[:,3].clone()
                if k==1:
                    boxes[:,0]=cy;boxes[:,1]=1.-cx
                    boxes[:,2]=h;boxes[:,3]=w
                elif k==2:
                    boxes[:,0]=1.-cx;boxes[:,1]=1.-cy
                else:
                    boxes[:,0]=1.-cy;boxes[:,1]=cx
                    boxes[:,2]=h;boxes[:,3]=w

        target["boxes"]=boxes
        target["masks"]=masks
        target["change_mask"]=cm

        if random.random()<self.crop:
            img1,img2,target=self.crop_resize(img1,img2,target)

        if random.random()<self.color:
            img1,img2=self.shared_color(img1,img2)
        if random.random()<self.blur:
            img1,img2=self.shared_blur(img1,img2)
        if random.random()<self.noise:
            img1,img2=self.shared_noise(img1,img2)

        target["boxes"]=target["boxes"].clamp(0,1)
        return normalize(img1,self.mean,self.std),normalize(img2,self.mean,self.std),target

class ValTransform:
    def __init__(self):
        self.mean=[.485,.456,.406];self.std=[.229,.224,.225]

    def __call__(self,img1,img2,target):
        return normalize(img1,self.mean,self.std),normalize(img2,self.mean,self.std),target

if __name__=="__main__":
    from datasets.levir_object import LEVIRObjectDataset

    ROOT="/home/wpf/WPF_CODE/LEVIR_CD/LEVIR_CD_Object"
    ds=LEVIRObjectDataset(ROOT,split="train",transform=TrainTransform())

    for i in range(20):
        a,b,t=ds[i]
        box=t["boxes"];mask=t["masks"]
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert torch.isfinite(box).all()
        assert len(box)==len(mask)
        if "labels" in t:assert len(box)==len(t["labels"])
        if len(box):
            assert (box>=0).all() and (box<=1).all()
            assert (box[:,2:]>0).all()

    a,b,t=ds[0]
    print("Transform OK")
    print("T1:",a.shape,"T2:",b.shape)
    print("boxes:",t["boxes"].shape)
    print("masks:",t["masks"].shape)
    print("change_mask:",t["change_mask"].shape)