import torch
import torch.nn as nn

try:
    from .backbone import SharedBackbone,DummyDINO
    from .temporal_interaction import CrossTemporalInteraction
    from .change_memory import ChangeMemory
    from .query_decoder import ChangeAwareQueryDecoder
    from .appearance_expert import AppearanceExpert
    from .semantic_expert import SemanticExpert
    from .relation_expert import RelationExpert
    from .evidence_router import EvidenceRouter
    from .heads import PredictionHeads
except ImportError:
    from backbone import SharedBackbone,DummyDINO
    from temporal_interaction import CrossTemporalInteraction
    from change_memory import ChangeMemory
    from query_decoder import ChangeAwareQueryDecoder
    from appearance_expert import AppearanceExpert
    from semantic_expert import SemanticExpert
    from relation_expert import RelationExpert
    from evidence_router import EvidenceRouter
    from heads import PredictionHeads

class ERMCNet(nn.Module):
    def __init__(self,dino,dino_dim=768,c=256,num_queries=128,freeze_dino=True,
                 num_global_queries=96,num_small_queries=32,small_box_bias=-3.,quality_alpha=.5):
        super().__init__()
        if num_global_queries+num_small_queries!=num_queries:
            raise ValueError(f"{num_global_queries}+{num_small_queries}!={num_queries}")
        self.num_queries=num_queries
        self.num_global_queries=num_global_queries
        self.num_small_queries=num_small_queries
        self.quality_alpha=float(quality_alpha)

        self.backbone=SharedBackbone(dino,dino_dim,c,freeze_dino)
        self.temporal=CrossTemporalInteraction(c)
        self.memory=ChangeMemory(c)
        self.query_decoder=ChangeAwareQueryDecoder(
            c=c,num_queries=num_queries,num_global_queries=num_global_queries,
            num_small_queries=num_small_queries,small_box_bias=small_box_bias
        )
        self.appearance=AppearanceExpert(c)
        self.semantic=SemanticExpert(c)
        self.relation=RelationExpert(c)
        self.router=EvidenceRouter(c)
        self.heads=PredictionHeads(c,2)

        h=max(c//2,64)
        self.small_quality_head=nn.Sequential(
            nn.Linear(c+4,h),nn.GELU(),nn.Dropout(.1),nn.Linear(h,1)
        )
        nn.init.zeros_(self.small_quality_head[-1].weight)
        nn.init.constant_(self.small_quality_head[-1].bias,2.1972246) # sigmoid=0.9

    def forward(self,img1,img2):
        b1=self.backbone(img1);b2=self.backbone(img2)
        t1,t2=self.temporal(b1,b2)
        memory=self.memory(t1,t2)

        qout=self.query_decoder(memory)
        query=qout["query_feat"];boxes=qout["query_boxes"]

        app=self.appearance(memory,boxes)
        sem=self.semantic(b1["semantic"],b2["semantic"],boxes)
        rel=self.relation(b1,b2,boxes,query)
        route=self.router(query,boxes,app,sem,rel)
        pred=self.heads(route["f_final"],boxes,memory)

        ng=self.num_global_queries
        if self.num_small_queries>0:
            qfeat=route["f_final"][:,ng:].detach()
            qbox=pred["pred_boxes"][:,ng:].detach()
            qin=torch.cat([qfeat,qbox],-1)
            small_quality_logits=self.small_quality_head(qin).squeeze(-1)
            small_quality_scores=small_quality_logits.float().sigmoid()
        else:
            B=pred["pred_boxes"].shape[0]
            small_quality_logits=pred["pred_boxes"].new_zeros((B,0))
            small_quality_scores=small_quality_logits.float()

        cls_scores=pred["pred_logits"].float().softmax(-1)[...,0]
        final_scores=cls_scores.clone()
        if self.num_small_queries>0:
            final_scores[:,ng:]=final_scores[:,ng:]*small_quality_scores.pow(self.quality_alpha)

        return {
            **pred,
            "query_boxes":boxes,
            "small_quality_logits":small_quality_logits,
            "small_quality_scores":small_quality_scores,
            "final_scores":final_scores,

            "coarse_map":qout["coarse_map"],
            "reference_points":qout["reference_points"],
            "topk_scores":qout["topk_scores"],
            "sampling_offsets":qout["sampling_offsets"],

            "global_coarse_map":qout["global_coarse_map"],
            "small_coarse_map":qout["small_coarse_map"],
            "global_reference_points":qout["global_reference_points"],
            "small_reference_points":qout["small_reference_points"],
            "global_topk_scores":qout["global_topk_scores"],
            "small_topk_scores":qout["small_topk_scores"],
            "query_types":qout["query_types"],

            "s_app":app["s_app"],"s_sem":sem["s_sem"],"s_rel":rel["s_rel"],
            "offset_mag":rel["offset_mag"],"context_conf":rel["context_conf"],
            "relation_weights":rel["relation_weights"],
            "relation_offsets":rel["relation_offsets"],
            "router_weights":route["router_weights"]
        }

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    dino=DummyDINO(768).to(device)
    model=ERMCNet(
        dino=dino,dino_dim=768,c=256,num_queries=144,freeze_dino=True,
        num_global_queries=96,num_small_queries=48,small_box_bias=-3.,quality_alpha=.5
    ).to(device).eval()
    a=torch.randn(1,3,512,512,device=device);b=torch.randn_like(a)
    with torch.no_grad():out=model(a,b)
    for k in ["pred_logits","pred_boxes","pred_masks","small_quality_logits",
              "small_quality_scores","final_scores","query_types"]:
        print(k,":",out[k].shape)
    print("quality mean:",out["small_quality_scores"].mean().item())
    print("global queries:",int((out["query_types"][0]==0).sum()))
    print("small queries :",int((out["query_types"][0]==1).sum()))