import os,time,random
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.ops import box_iou
import config as cfg
from datasets.levir_object import LEVIRObjectDataset,collate_fn
from datasets.transforms import TrainTransform,ValTransform
from models.ermc_net import ERMCNet
from losses.matcher import HungarianMatcher
from losses.criterion import SetCriterion

VERSION="V3C-M-AUG-SCRATCH100"
SAVE_DIR="/home/wpf/WPF_CODE/Object_change_net/checkpoints_v3c_m_aug_scratch100"
LOG_DIR="/home/wpf/WPF_CODE/Object_change_net/logs_v3c_m_aug_scratch100"
MAX_EPOCHS=100
DETAIL_SLOW_START=19
DETAIL_LR_RATIO=.25

def C(n,d=None):return getattr(cfg,n,d)
def seed_all(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def move_targets(ts,d):return [{k:(v.to(d,non_blocking=True) if torch.is_tensor(v) else v) for k,v in t.items()} for t in ts]
def scalar(x):return float(x.detach().item()) if torch.is_tensor(x) else float(x)
def cxcywh2xyxy(x):
    y=x.clone();y[...,0]=x[...,0]-x[...,2]/2;y[...,1]=x[...,1]-x[...,3]/2
    y[...,2]=x[...,0]+x[...,2]/2;y[...,3]=x[...,1]+x[...,3]/2
    return y.clamp(0,1)

AMP=bool(C("AMP",True));AMP_NAME=str(C("AMP_DTYPE","bf16")).lower()
AMP_DTYPE=torch.bfloat16 if AMP_NAME in ("bf16","bfloat16") else torch.float16
W_SMALL_WH=C("W_SMALL_WH",.5);SMALL_WH_BETA=C("SMALL_WH_BETA",.1)
W_SMALL_QUALITY=C("W_SMALL_QUALITY",.5);QUALITY_ALPHA=C("QUALITY_ALPHA",.5)
NG=int(cfg.NUM_GLOBAL_QUERIES)

def amp_ctx(d):return torch.amp.autocast("cuda",dtype=AMP_DTYPE) if AMP and d.type=="cuda" else nullcontext()

def build_loader(split,train):
    ds=LEVIRObjectDataset(root=cfg.DATA_ROOT,split=split,transform=TrainTransform() if train else ValTransform())
    dl=DataLoader(ds,batch_size=cfg.BATCH_SIZE,shuffle=train,num_workers=cfg.NUM_WORKERS,
                  pin_memory=True,collate_fn=collate_fn,drop_last=False)
    print(f"[Data] {split}: {len(ds)}");return dl

def build_model(device):
    print("[DINO]",cfg.DINO_MODEL)
    dino=torch.hub.load(cfg.DINO_REPO,cfg.DINO_MODEL,source="local",weights=cfg.DINO_WEIGHTS).to(device)
    print("[DINO] loaded")
    m=ERMCNet(dino=dino,dino_dim=cfg.DINO_DIM,c=cfg.HIDDEN_DIM,num_queries=cfg.NUM_QUERIES,
              freeze_dino=cfg.FREEZE_DINO,num_global_queries=cfg.NUM_GLOBAL_QUERIES,
              num_small_queries=cfg.NUM_SMALL_QUERIES,small_box_bias=cfg.SMALL_BOX_BIAS,
              quality_alpha=QUALITY_ALPHA).to(device)
    print(f"[Model] total={sum(p.numel() for p in m.parameters())/1e6:.3f}M | "
          f"trainable={sum(p.numel() for p in m.parameters() if p.requires_grad)/1e6:.3f}M")
    return m

def build_criterion(device):
    matcher=HungarianMatcher(
        cost_class=cfg.COST_CLASS,cost_bbox=cfg.COST_BBOX,cost_giou=cfg.COST_GIOU,
        cost_mask=cfg.COST_MASK,cost_dice=cfg.COST_DICE,
        num_global_queries=cfg.NUM_GLOBAL_QUERIES,img_size=cfg.IMG_SIZE,small_area=cfg.SMALL_AREA,
        small_global_penalty=C("SMALL_GLOBAL_PENALTY",4.),
        normal_small_penalty=C("NORMAL_SMALL_PENALTY",2.))
    return SetCriterion(
        matcher=matcher,eos_coef=cfg.EOS_COEF,w_cls=cfg.W_CLS,w_bbox=cfg.W_BBOX,
        w_giou=cfg.W_GIOU,w_mask=cfg.W_MASK,w_dice=cfg.W_DICE,
        w_div=cfg.W_DIV,div_iou_thr=cfg.DIV_IOU_THR,
        w_global_coarse=cfg.W_GLOBAL_COARSE,w_small_coarse=cfg.W_SMALL_COARSE,
        img_size=cfg.IMG_SIZE,small_area=cfg.SMALL_AREA,
        num_global_queries=cfg.NUM_GLOBAL_QUERIES,
        w_small_wh=W_SMALL_WH,small_wh_beta=SMALL_WH_BETA,
        w_small_quality=W_SMALL_QUALITY).to(device)

def all_small_quality_loss(outputs,targets):
    logits=outputs["small_quality_logits"]
    if logits.ndim==3 and logits.shape[-1]==1:logits=logits.squeeze(-1)
    pred=outputs["pred_boxes"][:,NG:].detach().float()
    if logits.ndim!=2 or pred.shape[:2]!=logits.shape:
        raise RuntimeError(f"Quality shape mismatch: logits={tuple(logits.shape)}, boxes={tuple(pred.shape)}")
    target=torch.zeros_like(logits,dtype=torch.float32)
    with torch.no_grad():
        pxy=cxcywh2xyxy(pred)
        for b,t in enumerate(targets):
            gt=t["boxes"].detach().float()
            if gt.numel()==0:continue
            target[b]=box_iou(pxy[b],cxcywh2xyxy(gt)).max(dim=1).values.clamp_(0,1)
    loss=F.binary_cross_entropy_with_logits(logits.float(),target,reduction="mean")
    return loss,target

def criterion_m(criterion,outputs,targets):
    l=criterion(outputs,targets);q,t=all_small_quality_loss(outputs,targets)
    l["loss_small_quality"]=q
    l["num_small_quality"]=torch.tensor(float(t.numel()),device=q.device)
    l["quality_target_mean"]=t.mean()
    l["quality_bg_frac"]=(t<.1).float().mean()
    l["quality_good_frac"]=(t>=.5).float().mean()
    l["loss_total"]=l["loss_base"]+W_SMALL_QUALITY*q
    return l

class DetMeter:
    def __init__(self,score=.3,apscore=.01,iou=.5):self.score=score;self.apscore=apscore;self.iou=iou;self.items=[]
    def update(self,o,t):
        s=o["final_scores"].detach().float().cpu() if "final_scores" in o else o["pred_logits"].detach().float().softmax(-1)[...,0].cpu()
        b=cxcywh2xyxy(o["pred_boxes"].detach().float().cpu())
        for i,x in enumerate(t):self.items.append((s[i],b[i],cxcywh2xyxy(x["boxes"].detach().float().cpu())))
    @staticmethod
    def greedy(b,s,g,thr):
        if not len(b):return 0,0,len(g)
        if not len(g):return 0,len(b),0
        used=torch.zeros(len(g),dtype=torch.bool);tp=0
        for j in s.argsort(descending=True):
            z=box_iou(b[j:j+1],g)[0];z[used]=-1;v,k=z.max(0)
            if float(v)>=thr:used[k]=True;tp+=1
        return tp,len(b)-tp,len(g)-tp
    @staticmethod
    def ap_int(r,p):
        if not len(r):return 0.
        r=np.r_[0.,r,1.];p=np.r_[0.,p,0.]
        for i in range(len(p)-2,-1,-1):p[i]=max(p[i],p[i+1])
        x=np.where(r[1:]!=r[:-1])[0]
        return float(np.sum((r[x+1]-r[x])*p[x+1]))
    def fixed(self):
        TP=FP=FN=0
        for s,b,g in self.items:
            k=s>=self.score;tp,fp,fn=self.greedy(b[k],s[k],g,self.iou);TP+=tp;FP+=fp;FN+=fn
        p=TP/(TP+FP+1e-9);r=TP/(TP+FN+1e-9);f=2*p*r/(p+r+1e-9)
        return p,r,f,TP,FP,FN
    def ap(self,thr):
        ng=sum(len(x[2]) for x in self.items);rec=[]
        for i,(s,b,g) in enumerate(self.items):
            for q in (s>=self.apscore).nonzero(as_tuple=True)[0]:rec.append((float(s[q]),i,b[q]))
        if not ng or not rec:return 0.
        rec.sort(reverse=True,key=lambda x:x[0]);used=[torch.zeros(len(x[2]),dtype=torch.bool) for x in self.items];tp=[];fp=[]
        for _,i,b in rec:
            g=self.items[i][2]
            if not len(g):tp.append(0);fp.append(1);continue
            z=box_iou(b[None],g)[0];z[used[i]]=-1;v,j=z.max(0)
            if float(v)>=thr:used[i][j]=True;tp.append(1);fp.append(0)
            else:tp.append(0);fp.append(1)
        tp=np.cumsum(tp);fp=np.cumsum(fp)
        return self.ap_int(tp/(ng+1e-12),tp/(tp+fp+1e-12))
    def compute(self):
        p,r,f,tp,fp,fn=self.fixed()
        aps=[self.ap(x) for x in [.50,.55,.60,.65,.70,.75,.80,.85,.90,.95]]
        return {"precision":p,"recall":r,"f1":f,"map50":aps[0],"map5095":float(np.mean(aps)),
                "tp":tp,"fp":fp,"fn":fn}

LOSS_KEYS=["loss_total","loss_base","loss_cls","loss_bbox","loss_giou","loss_mask","loss_dice",
           "loss_div","loss_global_coarse","loss_small_coarse","loss_small_wh","loss_small_quality"]
AUX_KEYS=["num_matched","num_dup","num_small_gt","num_small_wh","num_small_quality",
          "quality_target_mean","quality_bg_frac","quality_good_frac"]

def stat0():return {**{k:0. for k in LOSS_KEYS},**{k:0. for k in AUX_KEYS}}
def addstat(s,l):
    for k in s:
        if k in l:s[k]+=scalar(l[k])
def avg(s,n):return {k:v/max(n,1) for k,v in s.items()}

def build_optimizer(model):
    main=[];detail=[]
    for n,p in model.named_parameters():
        if not p.requires_grad:continue
        (detail if n.startswith("backbone.detail.") else main).append(p)
    nm=sum(p.numel() for p in main);nd=sum(p.numel() for p in detail)
    print(f"[Optimizer] main={nm/1e6:.3f}M | detail={nd/1e6:.3f}M")
    if not detail:raise RuntimeError("No backbone.detail parameters found")
    return torch.optim.AdamW([
        {"params":main,"lr":cfg.LR,"name":"main"},
        {"params":detail,"lr":cfg.LR,"name":"detail"}],weight_decay=cfg.WEIGHT_DECAY)

def set_detail_slow(opt,sch):
    main_lr=opt.param_groups[0]["lr"];opt.param_groups[1]["lr"]=main_lr*DETAIL_LR_RATIO
    min_lr=C("MIN_LR",1e-6)
    if hasattr(sch,"min_lrs"):sch.min_lrs=[min_lr,min_lr*DETAIL_LR_RATIO]
    print(f"[Detail Slow] main={opt.param_groups[0]['lr']:.2e} | detail={opt.param_groups[1]['lr']:.2e} | ratio={DETAIL_LR_RATIO}")

def train_epoch(model,loader,criterion,opt,scaler,device,e,w):
    model.train();s=stat0();t0=time.time();opt.zero_grad(set_to_none=True)
    for i,(a,b,ts) in enumerate(loader,1):
        a=a.to(device,non_blocking=True);b=b.to(device,non_blocking=True);ts=move_targets(ts,device)
        gs=((i-1)//cfg.ACCUM_STEPS)*cfg.ACCUM_STEPS+1;gn=min(cfg.ACCUM_STEPS,len(loader)-gs+1);ge=min(gs+gn-1,len(loader))
        with amp_ctx(device):
            o=model(a,b);l=criterion_m(criterion,o,ts);x=l["loss_total"]/gn
        scaler.scale(x).backward() if scaler.is_enabled() else x.backward();gtxt="-"
        if i==ge:
            if scaler.is_enabled():scaler.unscale_(opt)
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.GRAD_CLIP);gtxt=f"{float(g):.2f}"
            if scaler.is_enabled():scaler.step(opt);scaler.update()
            else:opt.step()
            opt.zero_grad(set_to_none=True)
        addstat(s,l);step=(e-1)*len(loader)+i
        for tag,key in [("total","loss_total"),("base","loss_base"),("small_quality","loss_small_quality")]:
            w.add_scalar(f"Step/{tag}",scalar(l[key]),step)
        if i==1 or i%cfg.PRINT_FREQ==0 or i==len(loader):
            print(f"[Train] E{e:03d} {i:04d}/{len(loader):04d} | L {scalar(l['loss_total']):.4f} | "
                  f"base {scalar(l['loss_base']):.4f} | cls {scalar(l['loss_cls']):.4f} | "
                  f"box {scalar(l['loss_bbox']):.4f} | giou {scalar(l['loss_giou']):.4f} | "
                  f"Gc {scalar(l['loss_global_coarse']):.4f} | Sc {scalar(l['loss_small_coarse']):.4f} | "
                  f"SWH {scalar(l['loss_small_wh']):.4f} | SQ {scalar(l['loss_small_quality']):.4f} | "
                  f"Qmean {scalar(l['quality_target_mean']):.3f} | Qbg {scalar(l['quality_bg_frac']):.3f} | "
                  f"sq_n {int(scalar(l['num_small_quality']))} | grad {gtxt}")
    return avg(s,len(loader)),time.time()-t0

@torch.no_grad()
def validate(model,loader,criterion,device):
    model.eval();s=stat0();m=DetMeter(C("EVAL_SCORE_THR",.30),C("AP_SCORE_THR",.01),C("IOU_THR",.50))
    for a,b,ts in loader:
        a=a.to(device,non_blocking=True);b=b.to(device,non_blocking=True);ts=move_targets(ts,device)
        with amp_ctx(device):o=model(a,b);l=criterion_m(criterion,o,ts)
        addstat(s,l);m.update(o,ts)
    return avg(s,len(loader)),m.compute()

def save_ckpt(path,model,opt,sch,scaler,e,best_loss,best_map,best_map95):
    torch.save({
        "version":VERSION,"epoch":e,"model":model.state_dict(),
        "optimizer":opt.state_dict(),"scheduler":sch.state_dict(),
        "scaler":scaler.state_dict() if scaler.is_enabled() else None,
        "best_val_loss":best_loss,"best_map50":best_map,"best_map5095":best_map95,
        "detail_slow_start":DETAIL_SLOW_START,"detail_lr_ratio":DETAIL_LR_RATIO,
        "quality_target":"all_small_query_max_iou","from_scratch":True
    },path)

def write_tb(w,e,tr,va,m,opt):
    for k in ["loss_total","loss_base","loss_cls","loss_bbox","loss_giou","loss_mask","loss_dice","loss_div"]:
        n=k.replace("loss_","");w.add_scalar(f"Loss/train_{n}",tr[k],e);w.add_scalar(f"Loss/val_{n}",va[k],e)
    for n,k in [("global_coarse","loss_global_coarse"),("small_coarse","loss_small_coarse")]:
        w.add_scalar(f"Compare/{n}_train",tr[k],e);w.add_scalar(f"Compare/{n}_val",va[k],e)
    w.add_scalar("SmallWH/train",tr["loss_small_wh"],e);w.add_scalar("SmallWH/val",va["loss_small_wh"],e)
    w.add_scalar("Quality/train",tr["loss_small_quality"],e);w.add_scalar("Quality/val",va["loss_small_quality"],e)
    w.add_scalar("Quality/train_target_mean",tr["quality_target_mean"],e);w.add_scalar("Quality/val_target_mean",va["quality_target_mean"],e)
    w.add_scalar("Quality/train_bg_frac",tr["quality_bg_frac"],e);w.add_scalar("Quality/val_bg_frac",va["quality_bg_frac"],e)
    w.add_scalar("Quality/train_good_frac",tr["quality_good_frac"],e);w.add_scalar("Quality/val_good_frac",va["quality_good_frac"],e)
    for k in ["precision","recall","f1","map50","map5095"]:w.add_scalar(f"Metrics/{k}",m[k],e)
    w.add_scalar("LR/main",opt.param_groups[0]["lr"],e);w.add_scalar("LR/detail",opt.param_groups[1]["lr"],e);w.flush()

def main():
    seed_all(cfg.SEED);device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[System] {device} | AMP: {AMP} | dtype: {AMP_NAME}")
    print(f"[Mode] FROM SCRATCH | task network random init | DINO pretrained only | Epoch 1->{MAX_EPOCHS} | EarlyStop=OFF")
    train=build_loader("train",True);val=build_loader("val",False)
    model=build_model(device);criterion=build_criterion(device);opt=build_optimizer(model)
    min_lr=C("MIN_LR",1e-6)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,mode="min",factor=C("LR_FACTOR",.5),patience=C("LR_PATIENCE",2),min_lr=[min_lr,min_lr])
    scaler=torch.amp.GradScaler("cuda",enabled=AMP and device.type=="cuda" and AMP_DTYPE==torch.float16)
    os.makedirs(SAVE_DIR,exist_ok=True);os.makedirs(LOG_DIR,exist_ok=True);w=SummaryWriter(LOG_DIR)
    best_loss=float("inf");best_map=-1.;best_map95=-1.
    print(f"[{VERSION}] Global={cfg.NUM_GLOBAL_QUERIES} | Small={cfg.NUM_SMALL_QUERIES} | Total={cfg.NUM_QUERIES}")
    print(f"[{VERSION}] New TrainTransform | Quality=ALL Small Query max-IoU | Wq={W_SMALL_QUALITY} | Alpha={QUALITY_ALPHA}")
    print(f"[{VERSION}] Detail LR: E{DETAIL_SLOW_START}+ x{DETAIL_LR_RATIO}")
    print("[TensorBoard]",LOG_DIR);print("[Checkpoint]",SAVE_DIR)
    print(f"[Train] batch={cfg.BATCH_SIZE} | accum={cfg.ACCUM_STEPS} | effective={cfg.BATCH_SIZE*cfg.ACCUM_STEPS}")

    for e in range(1,MAX_EPOCHS+1):
        if e==DETAIL_SLOW_START:set_detail_slow(opt,sch)
        tr,sec=train_epoch(model,train,criterion,opt,scaler,device,e,w)
        va,m=validate(model,val,criterion,device)
        sch.step(va["loss_base"]);lm,ld=opt.param_groups[0]["lr"],opt.param_groups[1]["lr"]

        print(f"[Epoch {e:03d}] Total T/V {tr['loss_total']:.4f}/{va['loss_total']:.4f} | "
              f"Base {tr['loss_base']:.4f}/{va['loss_base']:.4f} Gap {va['loss_base']-tr['loss_base']:+.4f} | "
              f"SQ {tr['loss_small_quality']:.4f}/{va['loss_small_quality']:.4f} | "
              f"Qbg {tr['quality_bg_frac']:.3f}/{va['quality_bg_frac']:.3f} | "
              f"P {m['precision']:.4f} R {m['recall']:.4f} F1 {m['f1']:.4f} | "
              f"mAP50 {m['map50']:.4f} mAP50:95 {m['map5095']:.4f} | "
              f"LR M/D {lm:.2e}/{ld:.2e} | {sec/60:.1f} min")

        if va["loss_base"]<best_loss:
            best_loss=va["loss_base"]
            save_ckpt(os.path.join(SAVE_DIR,"best_loss_ckpt.pt"),model,opt,sch,scaler,e,best_loss,best_map,best_map95)
            print(f"[Best Base Loss] Epoch {e} | {best_loss:.6f}")
        if m["map50"]>best_map+C("EARLY_STOP_DELTA",1e-4):
            best_map=m["map50"]
            save_ckpt(os.path.join(SAVE_DIR,"best_map50_ckpt.pt"),model,opt,sch,scaler,e,best_loss,best_map,best_map95)
            print(f"[Best mAP50] Epoch {e} | {best_map:.6f}")
        if m["map5095"]>best_map95+C("EARLY_STOP_DELTA",1e-4):
            best_map95=m["map5095"]
            save_ckpt(os.path.join(SAVE_DIR,"best_map5095_ckpt.pt"),model,opt,sch,scaler,e,best_loss,best_map,best_map95)
            print(f"[Best mAP50:95] Epoch {e} | {best_map95:.6f}")

        save_ckpt(os.path.join(SAVE_DIR,"last_ckpt.pt"),model,opt,sch,scaler,e,best_loss,best_map,best_map95)
        if C("SAVE_FREQ",5)>0 and e%C("SAVE_FREQ",5)==0:
            save_ckpt(os.path.join(SAVE_DIR,f"epoch_{e:03d}.pt"),model,opt,sch,scaler,e,best_loss,best_map,best_map95)
        write_tb(w,e,tr,va,m,opt)
        print(f"[Track] best loss={best_loss:.6f} | best mAP50={best_map:.6f} | best mAP50:95={best_map95:.6f} | EarlyStop=OFF")

    w.close()
    print("\n"+"="*84)
    print(f"[{VERSION}] Training finished @ E{MAX_EPOCHS}")
    print(f"Best Base Val Loss : {best_loss:.6f}")
    print(f"Best mAP50         : {best_map:.6f}")
    print(f"Best mAP50:95      : {best_map95:.6f}")
    print(f"Best mAP50 CKPT    : {os.path.join(SAVE_DIR,'best_map50_ckpt.pt')}")
    print(f"Best mAP50:95 CKPT : {os.path.join(SAVE_DIR,'best_map5095_ckpt.pt')}")
    print("="*84)

if __name__=="__main__":main()
