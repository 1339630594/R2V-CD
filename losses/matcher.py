import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

def box_cxcywh_to_xyxy(x):
    cx,cy,w,h=x.unbind(-1)
    return torch.stack([cx-w/2,cy-h/2,cx+w/2,cy+h/2],-1)

def box_area(x):
    return (x[:,2]-x[:,0]).clamp(min=0)*(x[:,3]-x[:,1]).clamp(min=0)

def generalized_box_iou(a,b):
    a1,a2=box_area(a),box_area(b)
    lt=torch.max(a[:,None,:2],b[:,:2]);rb=torch.min(a[:,None,2:],b[:,2:])
    inter=(rb-lt).clamp(min=0).prod(-1);union=a1[:,None]+a2-inter
    iou=inter/union.clamp_min(1e-7)
    ltc=torch.min(a[:,None,:2],b[:,:2]);rbc=torch.max(a[:,None,2:],b[:,2:])
    ac=(rbc-ltc).clamp(min=0).prod(-1)
    return iou-(ac-union)/ac.clamp_min(1e-7)

def pairwise_mask_cost(pred,tgt):
    pred=pred.float();tgt=tgt.float();P=pred.shape[1]
    bce=F.softplus(pred).mean(1,keepdim=True)-pred@tgt.t()/P
    prob=pred.sigmoid();inter=prob@tgt.t()
    dice=1-(2*inter+1)/(prob.sum(1,keepdim=True)+tgt.sum(1).unsqueeze(0)+1)
    return bce,dice

class HungarianMatcher(nn.Module):
    def __init__(self,cost_class=2.,cost_bbox=5.,cost_giou=2.,cost_mask=2.,cost_dice=2.,
                 num_global_queries=96,img_size=512,small_area=1024,
                 small_global_penalty=4.,normal_small_penalty=2.):
        super().__init__()
        self.cost_class=cost_class;self.cost_bbox=cost_bbox;self.cost_giou=cost_giou
        self.cost_mask=cost_mask;self.cost_dice=cost_dice
        self.num_global_queries=num_global_queries
        self.img_size=img_size;self.small_area=small_area
        self.small_global_penalty=small_global_penalty
        self.normal_small_penalty=normal_small_penalty

    def _num_global(self,outputs,b,Q):
        if "query_types" in outputs:
            qt=outputs["query_types"]
            if qt.ndim==2:return int((qt[b]==0).sum().item())
            if qt.ndim==1:return int((qt==0).sum().item())
        return min(self.num_global_queries,Q)

    @torch.no_grad()
    def forward(self,outputs,targets):
        logits=outputs["pred_logits"];boxes=outputs["pred_boxes"];masks=outputs["pred_masks"]
        B,Q=logits.shape[:2];indices=[]
        for b in range(B):
            tgt_box=targets[b]["boxes"].to(boxes.device).float()
            tgt_label=targets[b]["labels"].to(logits.device).long()
            tgt_mask=targets[b]["masks"].to(masks.device).float()
            if len(tgt_box)==0:
                e=torch.empty(0,dtype=torch.long,device=boxes.device)
                indices.append((e,e));continue

            pred_logits=logits[b].float();pred_box=boxes[b].float()
            prob=pred_logits.softmax(-1)
            cost_cls=-prob[:,tgt_label]
            cost_bbox=torch.cdist(pred_box,tgt_box,p=1)
            cost_giou=-generalized_box_iou(box_cxcywh_to_xyxy(pred_box),box_cxcywh_to_xyxy(tgt_box))

            H,W=masks.shape[-2:]
            tgt_mask=F.interpolate(tgt_mask[:,None],size=(H,W),mode="nearest")[:,0]
            pred_flat=masks[b].float().flatten(1);tgt_flat=tgt_mask.flatten(1)
            cost_mask,cost_dice=pairwise_mask_cost(pred_flat,tgt_flat)

            C=self.cost_class*cost_cls+self.cost_bbox*cost_bbox+self.cost_giou*cost_giou
            C=C+self.cost_mask*cost_mask+self.cost_dice*cost_dice
            C=C.float()

            ng=self._num_global(outputs,b,Q)
            area=tgt_box[:,2]*self.img_size*tgt_box[:,3]*self.img_size
            small=area<self.small_area;normal=~small

            if ng<Q:
                if small.any():C[:ng,small]+=self.small_global_penalty
                if normal.any():C[ng:,normal]+=self.normal_small_penalty

            src,tgt=linear_sum_assignment(C.cpu().numpy())
            indices.append((
                torch.as_tensor(src,dtype=torch.long,device=boxes.device),
                torch.as_tensor(tgt,dtype=torch.long,device=boxes.device)
            ))
        return indices

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    matcher=HungarianMatcher().to(device)
    boxes=torch.rand(12,4,device=device)
    boxes[:6,2:]=torch.rand(6,2,device=device)*0.04+0.01
    outputs={
        "pred_logits":torch.randn(1,128,2,device=device),
        "pred_boxes":torch.rand(1,128,4,device=device),
        "pred_masks":torch.randn(1,128,128,128,device=device),
        "query_types":torch.cat([
            torch.zeros(96,dtype=torch.long,device=device),
            torch.ones(32,dtype=torch.long,device=device)
        ])[None]
    }
    targets=[{
        "labels":torch.zeros(12,dtype=torch.long,device=device),
        "boxes":boxes,
        "masks":(torch.rand(12,512,512,device=device)>.8).float()
    }]
    src,tgt=matcher(outputs,targets)[0]
    print("matched:",len(src))
    print("global matched:",int((src<96).sum()))
    print("small matched :",int((src>=96).sum()))
    print("src:",src)
    print("tgt:",tgt)