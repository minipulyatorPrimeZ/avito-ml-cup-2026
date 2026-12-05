"""Isolated changes: transformer width/depth or whole legacy branch dropout."""
import torch
from torch import nn
import model as original


class ExtendedT3(original.T3Model):
    def __init__(self, nf, common, recipe, kind, pretraining=False):
        super().__init__(nf, common, recipe['t3_balance_branches'])
        self.kind = kind
        self.legacy_dropout = .2 if kind == 'T3d' and pretraining else 0.
        self.ablate_head_branch = None
        self.d = recipe['nn_d']
        if kind != 'T3L':
            assert (recipe['nn_d'], recipe['nn_layers'], recipe['nn_heads']) == (128, 4, 4)
            return
        d = self.d
        self.cp = nn.Linear(128, d); self.hp = nn.Linear(128, d); self.up = nn.Linear(128, d)
        self.cat = nn.Embedding(257, d, padding_idx=0)
        self.typ = nn.Embedding(257, d, padding_idx=0); self.src = nn.Embedding(257, d, padding_idx=0)
        self.pos = nn.Embedding(256, d)
        self.numeric = nn.Linear(self.width+16, d)
        self.blocks = nn.ModuleList([original.Block(d, recipe['nn_heads']) for _ in range(recipe['nn_layers'])])
        self.norm = nn.LayerNorm(d); self.branch_norm = nn.LayerNorm(d, elementwise_affine=False)
        if self.balance:
            for emb in (self.cat, self.typ, self.src, self.pos):
                nn.init.normal_(emb.weight, std=.02)
                if emb.padding_idx is not None:
                    with torch.no_grad(): emb.weight[emb.padding_idx].zero_()
        self.mlp = nn.Sequential(nn.Linear(d+self.g16_width,768),nn.GELU(),nn.Dropout(.1),
            nn.Linear(768,768),nn.GELU(),nn.Dropout(.1),nn.Linear(768,256),nn.GELU(),nn.Linear(256,1))

    def zero_tabular(self):
        with torch.no_grad():
            self.numeric.weight[:,:2*self.nf].zero_()
            self.mlp[0].weight[:,self.d+5*64:self.d+5*64+2*self.nf].zero_()
        assert self.numeric.weight[:,:2*self.nf].count_nonzero() == 0
        assert self.mlp[0].weight[:,self.d+320:self.d+320+2*self.nf].count_nonzero() == 0

    def forward(self,c,cat,x,mask,y,h,hc,ht,hs,hm,u):
        rel=self.feed_rel_features(c,cat,x,mask,h,hm,u)
        encoded=self.transformer_output(c,cat,x,mask,h,hc,ht,hs,hm,u,rel,self.cat(cat))
        legacy=self.g16(c,cat,x,mask,y,h,hc,ht,hs,hm,u)
        if self.training and self.legacy_dropout:
            keep = torch.rand((len(legacy),1,1),device=legacy.device) >= self.legacy_dropout
            legacy = legacy * keep.to(legacy.dtype) / (1-self.legacy_dropout)
        if self.ablate_head_branch == 'legacy': legacy=torch.zeros_like(legacy)
        if self.ablate_head_branch == 'transformer': encoded=torch.zeros_like(encoded)
        return self.mlp(torch.cat([encoded,legacy],-1)).squeeze(-1)


def install(e, kind, pretraining=False):
    factory=lambda nf,common,r: ExtendedT3(nf,common,r,kind,pretraining)
    e.nh.make_model=factory
    # a2.install compiles run into a copied globals dict, separate from nh.
    e.nh.run.__globals__['make_model']=factory
    assert e.nh.run.__globals__['make_model'] is e.nh.make_model
