import os,yaml

CFG_PATH=os.path.join(os.path.dirname(os.path.abspath(__file__)),"config.yaml")

with open(CFG_PATH,"r",encoding="utf-8") as f:
    C=yaml.safe_load(f)

P=C["paths"];D=C["dino"];M=C["model"];Q=C["query"];T=C["train"]
A=C["amp"];MT=C["matcher"];L=C["loss"];S=C["scheduler"]
ES=C["early_stop"];E=C["eval"];R=C["runtime"]

PROJECT_ROOT=P["project_root"]
DATA_ROOT=P["data_root"]
DINO_REPO=P["dino_repo"]
DINO_WEIGHTS=P["dino_weights"]

def path(x):
    return x if os.path.isabs(x) else os.path.join(PROJECT_ROOT,x)

SAVE_DIR=path(P["save_dir"])
LOG_DIR=path(P["log_dir"])
VIS_DIR=path(P["vis_dir"])
os.makedirs(SAVE_DIR,exist_ok=True)
os.makedirs(LOG_DIR,exist_ok=True)
os.makedirs(VIS_DIR,exist_ok=True)

DINO_MODEL=D["model"]
DINO_DIM=int(D["dim"])
FREEZE_DINO=bool(D["freeze"])

IMG_SIZE=int(M["img_size"])
NUM_CLASSES=int(M["num_classes"])
HIDDEN_DIM=int(M["hidden_dim"])
NUM_QUERIES=int(M["num_queries"])

NUM_GLOBAL_QUERIES=int(Q["num_global_queries"])
NUM_SMALL_QUERIES=int(Q["num_small_queries"])
SMALL_BOX_BIAS=float(Q["small_box_bias"])

BATCH_SIZE=int(T["batch_size"])
ACCUM_STEPS=int(T["accum_steps"])
NUM_WORKERS=int(T["num_workers"])
EPOCHS=int(T["epochs"])
LR=float(T["lr"])
WEIGHT_DECAY=float(T["weight_decay"])
GRAD_CLIP=float(T["grad_clip"])
SEED=int(T["seed"])

AMP=bool(A["enabled"])
AMP_DTYPE=A["dtype"]

COST_CLASS=float(MT["cost_class"])
COST_BBOX=float(MT["cost_bbox"])
COST_GIOU=float(MT["cost_giou"])
COST_MASK=float(MT["cost_mask"])
COST_DICE=float(MT["cost_dice"])

W_CLS=float(L["w_cls"])
W_BBOX=float(L["w_bbox"])
W_GIOU=float(L["w_giou"])
W_MASK=float(L["w_mask"])
W_DICE=float(L["w_dice"])
EOS_COEF=float(L["eos_coef"])

W_DIV=float(L["diversity"]["weight"])
DIV_IOU_THR=float(L["diversity"]["iou_thr"])

W_GLOBAL_COARSE=float(L["coarse"]["global_weight"])
W_SMALL_COARSE=float(L["coarse"]["small_weight"])
SMALL_AREA=float(L["coarse"]["small_area"])
COARSE_GAUSSIAN_SIGMA=float(L["coarse"]["gaussian_sigma"])

LR_FACTOR=float(S["factor"])
LR_PATIENCE=int(S["patience"])
MIN_LR=float(S["min_lr"])

EARLY_STOP_PATIENCE=int(ES["patience"])
EARLY_STOP_MIN_EPOCH=int(ES["min_epoch"])
EARLY_STOP_DELTA=float(ES["delta"])

EVAL_SCORE_THR=float(E["score_thr"])
AP_SCORE_THR=float(E["ap_score_thr"])
EVAL_IOU_THR=float(E["iou_thr"])
FINAL_SCORE_THR=float(E["final_score_thr"])
FINAL_NMS_THR=float(E["final_nms_thr"])

PRINT_FREQ=int(R["print_freq"])
SAVE_FREQ=int(R["save_freq"])
SMOKE_TEST=bool(R["smoke_test"])

if NUM_GLOBAL_QUERIES+NUM_SMALL_QUERIES!=NUM_QUERIES:
    raise ValueError(
        f"NUM_GLOBAL_QUERIES({NUM_GLOBAL_QUERIES}) + "
        f"NUM_SMALL_QUERIES({NUM_SMALL_QUERIES}) != NUM_QUERIES({NUM_QUERIES})"
    )

if __name__=="__main__":
    print("[Config]",CFG_PATH)
    print("[Data]",DATA_ROOT)
    print("[DINO]",DINO_MODEL,DINO_DIM)
    print("[Query]",NUM_GLOBAL_QUERIES,"global +",NUM_SMALL_QUERIES,"small =",NUM_QUERIES)
    print("[Train] batch",BATCH_SIZE,"accum",ACCUM_STEPS,"effective",BATCH_SIZE*ACCUM_STEPS)
    print("[Loss] div",W_DIV,"global coarse",W_GLOBAL_COARSE,"small coarse",W_SMALL_COARSE)
    print("[Save]",SAVE_DIR)
    print("[Smoke]",SMOKE_TEST)