import os
import cv2
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor


class LEVIRObjectDataset(Dataset):
    def __init__(self,root,split="train",transform=None):
        self.root=root
        self.split=split
        self.transform=transform
        self.dir_a=os.path.join(root,"images",split,"A")
        self.dir_b=os.path.join(root,"images",split,"B")
        self.dir_label=os.path.join(root,"labels",split)
        self.dir_mask=os.path.join(root,"masks",split)
        for p in [self.dir_a,self.dir_b,self.dir_label,self.dir_mask]:
            if not os.path.isdir(p): raise FileNotFoundError(f"目录不存在: {p}")
        self.names=sorted([x for x in os.listdir(self.dir_a) if x.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff"))])
        if not self.names: raise RuntimeError(f"未找到图像: {self.dir_a}")
        print(f"[LEVIR] split={split} | samples={len(self.names)}")

    def __len__(self):
        return len(self.names)

    @staticmethod
    def _find(folder,stem):
        for ext in [".png",".jpg",".jpeg",".tif",".tiff"]:
            p=os.path.join(folder,stem+ext)
            if os.path.exists(p): return p
        return None

    @staticmethod
    def _load_img(path):
        return to_tensor(Image.open(path).convert("RGB"))

    @staticmethod
    def _load_mask(path):
        m=np.array(Image.open(path).convert("L"),dtype=np.uint8)
        return (m>127).astype(np.uint8)

    @staticmethod
    def _load_label(path):
        boxes,labels=[],[]
        if os.path.exists(path):
            with open(path,"r",encoding="utf-8") as f:
                for line in f:
                    d=line.strip().split()
                    if len(d)<5: continue
                    cls=int(float(d[0]))
                    cx,cy,w,h=map(float,d[1:5])
                    cx,cy=np.clip([cx,cy],0,1)
                    w,h=np.clip([w,h],0,1)
                    if w<=0 or h<=0: continue
                    boxes.append([cx,cy,w,h])
                    labels.append(cls)
        if not boxes:
            return torch.zeros((0,4),dtype=torch.float32),torch.zeros((0,),dtype=torch.long)
        return torch.tensor(boxes,dtype=torch.float32),torch.tensor(labels,dtype=torch.long)

    @staticmethod
    def _xywh2xyxy(box,W,H):
        cx,cy,w,h=box
        return np.array([(cx-w/2)*W,(cy-h/2)*H,(cx+w/2)*W,(cy+h/2)*H],dtype=np.float32)

    @staticmethod
    def _iou(a,b):
        x1,y1=max(a[0],b[0]),max(a[1],b[1])
        x2,y2=min(a[2],b[2]),min(a[3],b[3])
        inter=max(0,x2-x1)*max(0,y2-y1)
        area1=max(0,a[2]-a[0])*max(0,a[3]-a[1])
        area2=max(0,b[2]-b[0])*max(0,b[3]-b[1])
        return inter/(area1+area2-inter+1e-6)

    def _instance_masks(self,binary_mask,boxes):
        H,W=binary_mask.shape
        if len(boxes)==0: return torch.zeros((0,H,W),dtype=torch.float32)

        n,cc,stats,_=cv2.connectedComponentsWithStats(binary_mask,8)
        components=[]
        for i in range(1,n):
            x,y,w,h,area=stats[i]
            if area<=0: continue
            components.append((
                np.array([x,y,x+w,y+h],dtype=np.float32),
                (cc==i).astype(np.uint8)
            ))

        masks=[]
        for box in boxes.numpy():
            gt=self._xywh2xyxy(box,W,H)
            if components:
                idx=max(range(len(components)),key=lambda j:self._iou(gt,components[j][0]))
                mask=components[idx][1]
            else:
                mask=np.zeros((H,W),dtype=np.uint8)
            masks.append(mask)
        return torch.from_numpy(np.stack(masks)).float()

    def __getitem__(self,index):
        name=self.names[index]
        stem=os.path.splitext(name)[0]

        pa=os.path.join(self.dir_a,name)
        pb=self._find(self.dir_b,stem)
        pm=self._find(self.dir_mask,stem)
        pl=os.path.join(self.dir_label,stem+".txt")

        if pb is None: raise FileNotFoundError(f"B时相不存在: {stem}")
        if pm is None: raise FileNotFoundError(f"Mask不存在: {stem}")

        img1=self._load_img(pa)
        img2=self._load_img(pb)
        boxes,labels=self._load_label(pl)
        mask_np=self._load_mask(pm)
        masks=self._instance_masks(mask_np,boxes)
        change_mask=torch.from_numpy(mask_np).float().unsqueeze(0)

        target={
            "boxes":boxes,
            "labels":labels,
            "masks":masks,
            "change_mask":change_mask,
            "image_id":torch.tensor(index,dtype=torch.long),
            "name":name
        }

        if self.transform is not None:
            img1,img2,target=self.transform(img1,img2,target)

        return img1,img2,target


def collate_fn(batch):
    img1=torch.stack([x[0] for x in batch])
    img2=torch.stack([x[1] for x in batch])
    targets=[x[2] for x in batch]
    return img1,img2,targets


if __name__=="__main__":
    ROOT="/home/wpf/WPF_CODE/LEVIR_CD/LEVIR_CD_Object"
    dataset=LEVIRObjectDataset(ROOT,"train")

    for i in range(min(100,len(dataset))):
        img1,img2,target=dataset[i]
        if len(target["boxes"])>0:
            print("name:",target["name"])
            print("T1:",img1.shape)
            print("T2:",img2.shape)
            print("boxes:",target["boxes"].shape)
            print("labels:",target["labels"].shape)
            print("masks:",target["masks"].shape)
            print("change_mask:",target["change_mask"].shape)
            print("first box:",target["boxes"][0])
            print("first label:",target["labels"][0])
            print("box range:",target["boxes"].min().item(),target["boxes"].max().item())
            print("mask pixels:",target["masks"][0].sum().item())
            break