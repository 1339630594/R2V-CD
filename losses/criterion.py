import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .matcher import HungarianMatcher,box_cxcywh_to_xyxy,generalized_box_iou
except ImportError:
    from matcher import HungarianMatcher,box_cxcywh_to_xyxy,generalized_box_iou

def dice_loss(pred,target):
    pred=pred.sigmoid().flatten(1);target=target.flatten(1)
    return (1-(2*(pred*target).sum(1)+1)/(pred.sum(1)+target.sum(1)+1)).mean()

def pairwise_iou(a,b):
    if len(a)==0 or len(b)==0:return a.new_zeros((len(a),len(b)))
    lt=torch.maximum(a[:,None,:2],b[None,:,:2]);rb=torch.minimum(a[:,None,2:],b[None,:,2:])
    wh=(rb-lt).clamp(min=0);inter=wh[...,0]*wh[...,1]
    aa=(a[:,2]-a[:,0]).clamp(min=0)*(a[:,3]-a[:,1]).clamp(min=0)
    bb=(b[:,2]-b[:,0]).clamp(min=0)*(b[:,3]-b[:,1]).clamp(min=0)
    return inter/(aa[:,None]+bb[None,:]-inter+1e-7)

def gaussian_map(boxes,H,W,sigma):
    device=boxes.device
    if boxes.numel()==0:return torch.zeros(1,H,W,device=device,dtype=torch.float32)
    boxes=boxes.float();cx=boxes[:,0]*W-.5;cy=boxes[:,1]*H-.5
    yy=torch.arange(H,device=device,dtype=torch.float32)[None,:,None]
    xx=torch.arange(W,device=device,dtype=torch.float32)[None,None,:]
    g=torch.exp(-((xx-cx[:,None,None])**2+(yy-cy[:,None,None])**2)/(2*sigma*sigma))
    hm=g.amax(0);ix=cx.round().long().clamp(0,W-1);iy=cy.round().long().clamp(0,H-1);hm[iy,ix]=1.
    return hm.unsqueeze(0)

def heatmap_focal_loss(logits,target):
    p=logits.float().sigmoid().clamp(1e-6,1-1e-6);target=target.float()
    pos=target.eq(1);neg=target.lt(1);neg_w=(1-target).pow(4)
    pl=-(torch.log(p)*(1-p).pow(2));nl=-(torch.log(1-p)*p.pow(2)*neg_w)
    lp=pl[pos].mean() if pos.any() else p.sum()*0
    ln=nl[neg].mean() if neg.any() else p.sum()*0
    return lp+ln

class SetCriterion(nn.Module):
    def __init__(self,matcher=None,eos_coef=.1,w_cls=2.,w_bbox=5.,w_giou=2.,
                 w_mask=2.,w_dice=2.,w_div=.5,div_iou_thr=.3,
                 w_global_coarse=1.,w_small_coarse=1.,img_size=512,
                 small_area=1024.,coarse_sigma=1.5,num_global_queries=96,
                 w_small_wh=.5,small_wh_beta=.1,w_small_quality=.5):
        super().__init__()
        self.matcher=matcher or HungarianMatcher()
        self.w_cls,self.w_bbox,self.w_giou=w_cls,w_bbox,w_giou
        self.w_mask,self.w_dice,self.w_div=w_mask,w_dice,w_div
        self.div_iou_thr=float(div_iou_thr)
        self.w_global_coarse=float(w_global_coarse);self.w_small_coarse=float(w_small_coarse)
        self.img_size=float(img_size);self.small_area=float(small_area);self.coarse_sigma=float(coarse_sigma)
        self.num_global_queries=int(num_global_queries)
        self.w_small_wh=float(w_small_wh);self.small_wh_beta=float(small_wh_beta)
        self.w_small_quality=float(w_small_quality)
        self.register_buffer("class_weight",torch.tensor([1.,eos_coef]))

    def loss_labels(self,o,t,idx):
        logits=o["pred_logits"];B,Q=logits.shape[:2]
        tc=torch.ones((B,Q),dtype=torch.long,device=logits.device)
        for b,(src,tgt) in enumerate(idx):
            if len(src):tc[b,src]=t[b]["labels"][tgt].to(logits.device).long()
        return F.cross_entropy(logits.transpose(1,2),tc,weight=self.class_weight)

    def loss_boxes(self,o,t,idx):
        a=[];b=[]
        for i,(src,tgt) in enumerate(idx):
            if len(src):
                a.append(o["pred_boxes"][i,src]);b.append(t[i]["boxes"][tgt].to(o["pred_boxes"].device))
        if not a:
            z=o["pred_boxes"].sum()*0;return z,z
        a=torch.cat(a);b=torch.cat(b)
        l1=F.l1_loss(a,b,reduction="mean")
        g=generalized_box_iou(box_cxcywh_to_xyxy(a),box_cxcywh_to_xyxy(b))
        return l1,(1-torch.diag(g)).mean()

    def loss_small_wh(self,o,t,idx):
        pw=[];gw=[];num=0;boxes=o["pred_boxes"]
        for b,(src,tgt) in enumerate(idx):
            if not len(src):continue
            tb=t[b]["boxes"][tgt].to(boxes.device).float()
            area=tb[:,2]*self.img_size*tb[:,3]*self.img_size
            keep=(area<self.small_area)&(src>=self.num_global_queries)
            if keep.any():
                pw.append(boxes[b,src[keep],2:].float());gw.append(tb[keep,2:]);num+=int(keep.sum())
        if not pw:return boxes.sum()*0,0
        pw=torch.cat(pw).clamp_min(1e-5);gw=torch.cat(gw).clamp_min(1e-5)
        x=torch.log(pw/gw)
        return F.smooth_l1_loss(x,torch.zeros_like(x),beta=self.small_wh_beta,reduction="mean"),num

    def loss_small_quality(self,o,t,idx):
        if "small_quality_logits" not in o:raise KeyError("outputs缺少small_quality_logits")
        qlog=o["small_quality_logits"];boxes=o["pred_boxes"].detach().float()
        pred=[];target=[];num=0
        for b,(src,tgt) in enumerate(idx):
            if not len(src):continue
            keep=src>=self.num_global_queries
            if not keep.any():continue
            qs=src[keep]-self.num_global_queries
            pb=boxes[b,src[keep]]
            gb=t[b]["boxes"][tgt[keep]].to(boxes.device).float()
            iou=pairwise_iou(box_cxcywh_to_xyxy(pb),box_cxcywh_to_xyxy(gb))
            iou=torch.diag(iou).detach().clamp(0,1)
            pred.append(qlog[b,qs].float());target.append(iou);num+=len(qs)
        if not pred:return qlog.sum()*0,0
        pred=torch.cat(pred);target=torch.cat(target)
        return F.binary_cross_entropy_with_logits(pred,target),num

    def loss_masks(self,o,t,idx):
        pa=[];ta=[];H,W=o["pred_masks"].shape[-2:]
        for b,(src,tgt) in enumerate(idx):
            if len(src):
                p=o["pred_masks"][b,src]
                m=t[b]["masks"][tgt].to(p.device).float()
                m=F.interpolate(m[:,None],size=(H,W),mode="nearest")[:,0]
                pa.append(p);ta.append(m)
        if not pa:
            z=o["pred_masks"].sum()*0;return z,z
        p=torch.cat(pa);m=torch.cat(ta)
        return F.binary_cross_entropy_with_logits(p,m),dice_loss(p,m)

    def loss_diversity(self,o,idx):
        boxes=o["pred_boxes"];probs=o["pred_logits"].float().softmax(-1)[...,0]
        B,Q=boxes.shape[:2];ls=[];nd=0
        for b,(src,_) in enumerate(idx):
            if not len(src):ls.append(boxes[b].sum()*0);continue
            matched=torch.zeros(Q,dtype=torch.bool,device=boxes.device);matched[src]=True
            un=(~matched).nonzero(as_tuple=True)[0]
            if not len(un):ls.append(boxes[b].sum()*0);continue
            mb=box_cxcywh_to_xyxy(boxes[b,src]).detach();ub=box_cxcywh_to_xyxy(boxes[b,un])
            mi=pairwise_iou(ub,mb).max(1).values
            overlap=((mi-self.div_iou_thr)/(1-self.div_iou_thr)).clamp(0,1)
            active=overlap>0;nd+=int(active.sum())
            ls.append((probs[b,un][active]*overlap[active]).mean() if active.any() else boxes[b].sum()*0)
        return torch.stack(ls).mean(),nd

    def loss_coarse(self,o,t):
        gl=o["global_coarse_map"];sl=o["small_coarse_map"]
        Hg,Wg=gl.shape[-2:];Hs,Ws=sl.shape[-2:]
        gg=[];gs=[];ns=0
        for x in t:
            boxes=x["boxes"].to(gl.device).float()
            gg.append(gaussian_map(boxes,Hg,Wg,self.coarse_sigma))
            if len(boxes):
                area=boxes[:,2]*self.img_size*boxes[:,3]*self.img_size
                sb=boxes[area<self.small_area]
            else:sb=boxes
            ns+=len(sb);gs.append(gaussian_map(sb,Hs,Ws,self.coarse_sigma))
        return heatmap_focal_loss(gl,torch.stack(gg)),heatmap_focal_loss(sl,torch.stack(gs)),ns

    def forward(self,o,t):
        idx=self.matcher(o,t)
        lc=self.loss_labels(o,t,idx)
        lb,lg=self.loss_boxes(o,t,idx)
        lw,nw=self.loss_small_wh(o,t,idx)
        lq,nq=self.loss_small_quality(o,t,idx)
        lm,ld=self.loss_masks(o,t,idx)
        lv,nd=self.loss_diversity(o,idx)
        lG,lS,ns=self.loss_coarse(o,t)

        base=(self.w_cls*lc+self.w_bbox*lb+self.w_giou*lg+self.w_mask*lm+
              self.w_dice*ld+self.w_div*lv+self.w_global_coarse*lG+
              self.w_small_coarse*lS+self.w_small_wh*lw)
        total=base+self.w_small_quality*lq

        return {
            "loss_total":total,"loss_base":base,
            "loss_cls":lc,"loss_bbox":lb,"loss_giou":lg,
            "loss_mask":lm,"loss_dice":ld,"loss_div":lv,
            "loss_global_coarse":lG,"loss_small_coarse":lS,
            "loss_small_wh":lw,"loss_small_quality":lq,
            "num_matched":sum(len(x[0]) for x in idx),
            "num_dup":nd,"num_small_gt":ns,
            "num_small_wh":nw,"num_small_quality":nq
        }