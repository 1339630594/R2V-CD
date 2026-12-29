import torch
import torch.nn as nn
import torch.nn.functional as F

def sample_points(feat,points):
    x=F.grid_sample(feat,points*2-1,mode="bilinear",padding_mode="border",align_corners=False)
    return x.permute(0,2,3,1)

def inverse_sigmoid(x,eps=1e-5):
    x=x.clamp(eps,1-eps)
    return torch.log(x/(1-x))

class DeformableQueryLayer(nn.Module):
    def __init__(self,c=256,heads=8,points=4,max_offset=.06,refine_step=.04):
        super().__init__()
        self.points=points;self.max_offset=max_offset;self.refine_step=refine_step
        self.n1=nn.LayerNorm(c);self.self_attn=nn.MultiheadAttention(c,heads,batch_first=True)
        self.n2=nn.LayerNorm(c);self.offset=nn.Linear(c,4*points*2);self.weight=nn.Linear(c,4*points);self.ctx_proj=nn.Linear(c,c)
        self.n3=nn.LayerNorm(c);self.ffn=nn.Sequential(nn.Linear(c,c*4),nn.GELU(),nn.Linear(c*4,c))
        self.refine=nn.Linear(c,2);nn.init.zeros_(self.refine.weight);nn.init.zeros_(self.refine.bias)

    def _group_self_attention(self,q,num_global):
        if num_global is None or num_global<=0 or num_global>=q.shape[1]:
            x=self.n1(q);return q+self.self_attn(x,x,x,need_weights=False)[0]
        g=q[:,:num_global];s=q[:,num_global:];gx=self.n1(g);sx=self.n1(s)
        g=g+self.self_attn(gx,gx,gx,need_weights=False)[0]
        s=s+self.self_attn(sx,sx,sx,need_weights=False)[0]
        return torch.cat([g,s],1)

    def forward(self,q,ref,memory,type_bias=None,num_global=None,small_anchor=None,small_anchor_shift=.025):
        if type_bias is not None:q=q+type_bias
        q=self._group_self_attention(q,num_global)
        x=self.n2(q);B,Q,C=x.shape
        offsets=torch.tanh(self.offset(x)).view(B,Q,4,self.points,2)*self.max_offset
        weights=torch.softmax(self.weight(x).view(B,Q,4*self.points),-1).view(B,Q,4,self.points,1)
        ctx=0
        for i,k in enumerate(["m2","m3","m4","m5"]):
            pts=(ref[:,:,None,:]+offsets[:,:,i]).clamp(0,1)
            ctx=ctx+(sample_points(memory[k],pts)*weights[:,:,i]).sum(2)
        q=q+self.ctx_proj(ctx);q=q+self.ffn(self.n3(q))
        ref=(ref+torch.tanh(self.refine(q))*self.refine_step).clamp(0,1)
        if small_anchor is not None and num_global is not None and num_global<Q:
            gref=ref[:,:num_global];sref=ref[:,num_global:]
            low=(small_anchor-small_anchor_shift).clamp(0,1);high=(small_anchor+small_anchor_shift).clamp(0,1)
            sref=torch.maximum(torch.minimum(sref,high),low);ref=torch.cat([gref,sref],1)
        return q,ref,offsets

class ChangeAwareQueryDecoder(nn.Module):
    def __init__(self,c=256,num_queries=128,num_layers=4,heads=8,points=4,
                 num_global_queries=96,num_small_queries=32,small_box_bias=-3.,
                 small_anchor_shift=.025,small_box_center_step=.01,small_wh_log_scale=1.2):
        super().__init__()
        if num_global_queries+num_small_queries!=num_queries:raise ValueError(f"{num_global_queries}+{num_small_queries}!={num_queries}")
        self.num_queries=num_queries;self.num_global=num_global_queries;self.num_small=num_small_queries
        self.global_box_bias=-2.;self.small_box_bias=float(small_box_bias)
        self.small_anchor_shift=float(small_anchor_shift);self.small_box_center_step=float(small_box_center_step);self.small_wh_log_scale=float(small_wh_log_scale)

        self.global_head=nn.Sequential(
            nn.Conv2d(c,c//2,3,1,1,bias=False),nn.BatchNorm2d(c//2),nn.GELU(),
            nn.Dropout2d(.1),nn.Conv2d(c//2,1,1)
        )
        self.small_head=nn.Sequential(
            nn.Conv2d(c,c//2,3,1,1,bias=False),nn.BatchNorm2d(c//2),nn.GELU(),
            nn.Dropout2d(.1),nn.Conv2d(c//2,1,1)
        )

        self.global_query_embed=nn.Embedding(num_global_queries,c)
        self.small_query_embed=nn.Embedding(num_small_queries,c)
        self.query_type_embed=nn.Embedding(2,c);nn.init.normal_(self.query_type_embed.weight,std=.02)
        self.init_fuse=nn.Sequential(nn.Linear(c*4,c),nn.LayerNorm(c),nn.GELU())
        self.pos=nn.Sequential(nn.Linear(2,c),nn.GELU(),nn.Linear(c,c))
        self.layers=nn.ModuleList([DeformableQueryLayer(c,heads,points) for _ in range(num_layers)])

        self.global_box_head=nn.Sequential(nn.Linear(c,c),nn.ReLU(),nn.Linear(c,c),nn.ReLU(),nn.Linear(c,4))
        self.small_box_head=nn.Sequential(nn.Linear(c,c),nn.ReLU(),nn.Linear(c,c),nn.ReLU(),nn.Linear(c,4))
        nn.init.zeros_(self.global_box_head[-1].weight);nn.init.zeros_(self.global_box_head[-1].bias)
        self.global_box_head[-1].bias.data[2:]=self.global_box_bias
        nn.init.zeros_(self.small_box_head[-1].weight);nn.init.zeros_(self.small_box_head[-1].bias)

    def _topk_reference(self,coarse,k):
        B,_,H,W=coarse.shape;score=coarse[:,0]
        peak=F.max_pool2d(score[:,None],3,1,1)[:,0]
        peak_score=score.masked_fill(score<peak,-1e4)
        value,index=torch.topk(peak_score.flatten(1),k,dim=1)
        y=torch.div(index,W,rounding_mode="floor");x=index%W
        ref=torch.stack([(x.float()+.5)/W,(y.float()+.5)/H],-1)
        return ref,value.sigmoid()

    def _init_query(self,memory,ref,embed):
        feats=[sample_points(memory[k],ref[:,:,None,:]).squeeze(2) for k in ["m2","m3","m4","m5"]]
        return self.init_fuse(torch.cat(feats,-1))+embed.unsqueeze(0)+self.pos(ref)

    def _type_bias(self,B):
        g=self.query_type_embed.weight[0].view(1,1,-1).expand(B,self.num_global,-1)
        if self.num_small==0:return g
        s=self.query_type_embed.weight[1].view(1,1,-1).expand(B,self.num_small,-1)
        return torch.cat([g,s],1)

    def forward(self,memory):
        global_coarse=self.global_head(memory["m3"]);small_coarse=self.small_head(memory["m2"])
        g_ref,g_score=self._topk_reference(global_coarse,self.num_global)
        s_ref,s_score=self._topk_reference(small_coarse,self.num_small);small_anchor=s_ref.clone()
        gq=self._init_query(memory,g_ref,self.global_query_embed.weight)
        sq=self._init_query(memory,s_ref,self.small_query_embed.weight)
        q=torch.cat([gq,sq],1);ref=torch.cat([g_ref,s_ref],1);topk_score=torch.cat([g_score,s_score],1)
        type_bias=self._type_bias(q.shape[0]);offsets=None

        for layer in self.layers:
            q,ref,offsets=layer(q,ref,memory,type_bias=type_bias,num_global=self.num_global,
                                small_anchor=small_anchor,small_anchor_shift=self.small_anchor_shift)

        gq=q[:,:self.num_global];sq=q[:,self.num_global:]
        graw=self.global_box_head(gq);sraw=self.small_box_head(sq)
        gref=ref[:,:self.num_global];sref=ref[:,self.num_global:]
        gcenter=torch.sigmoid(inverse_sigmoid(gref)+graw[...,:2]);gwh=torch.sigmoid(graw[...,2:])

        if self.num_small>0:
            sdelta=sref-small_anchor+torch.tanh(sraw[...,:2])*self.small_box_center_step
            sdelta=sdelta.clamp(-self.small_anchor_shift,self.small_anchor_shift)
            scenter=(small_anchor+sdelta).clamp(0,1)
            base_wh=torch.sigmoid(torch.tensor(self.small_box_bias,dtype=sraw.dtype,device=sraw.device))
            swh=base_wh*torch.exp(torch.tanh(sraw[...,2:])*self.small_wh_log_scale)
            swh=swh.clamp(1e-4,1.)
            center=torch.cat([gcenter,scenter],1);wh=torch.cat([gwh,swh],1)
        else:center=gcenter;wh=gwh

        boxes=torch.cat([center,wh],-1);B=q.shape[0]
        query_types=torch.cat([
            torch.zeros(self.num_global,dtype=torch.long,device=q.device),
            torch.ones(self.num_small,dtype=torch.long,device=q.device)
        ]).unsqueeze(0).expand(B,-1)

        return {
            "query_feat":q,"query_boxes":boxes,"coarse_map":global_coarse,"reference_points":ref,
            "topk_scores":topk_score,"sampling_offsets":offsets,
            "global_coarse_map":global_coarse,"small_coarse_map":small_coarse,
            "global_reference_points":g_ref,"small_reference_points":s_ref,
            "final_global_reference_points":gref,"final_small_reference_points":sref,
            "small_anchor_points":small_anchor,"global_topk_scores":g_score,
            "small_topk_scores":s_score,"query_types":query_types
        }

if __name__=="__main__":
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ChangeAwareQueryDecoder(c=256,num_queries=128,num_global_queries=96,num_small_queries=32,
                                  small_box_bias=-3.,small_anchor_shift=.025,
                                  small_box_center_step=.01,small_wh_log_scale=1.2).to(device)
    memory={
        "m2":torch.randn(1,256,128,128,device=device),
        "m3":torch.randn(1,256,64,64,device=device),
        "m4":torch.randn(1,256,32,32,device=device),
        "m5":torch.randn(1,256,16,16,device=device)
    }
    model.eval()
    with torch.no_grad():out=model(memory)
    for k,v in out.items():print(k,":",v.shape)
    boxes=out["query_boxes"];anchor=out["small_anchor_points"];final_ref=out["final_small_reference_points"]
    small_center=boxes[:,96:,:2];small_wh=boxes[:,96:,2:]
    ref_drift=(final_ref-anchor).abs().max().item();center_drift=(small_center-anchor).abs().max().item()
    print("\n[V3C-E CHECK]")
    print("global queries    :",out["global_reference_points"].shape[1])
    print("small queries     :",out["small_reference_points"].shape[1])
    print("global WH mean    :",boxes[:,:96,2:].mean().item())
    print("small WH mean     :",small_wh.mean().item())
    print("small WH min/max  :",small_wh.min().item(),small_wh.max().item())
    print("small ref drift   :",ref_drift)
    print("small box drift   :",center_drift)
    print("allowed max drift :",model.small_anchor_shift)
    assert boxes.shape==(1,128,4)
    assert ref_drift<=model.small_anchor_shift+1e-6
    assert center_drift<=model.small_anchor_shift+1e-6
    print("V3C-E smoke test  : OK")