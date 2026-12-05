"""Early history/candidate fusion. Candidate order is never encoded."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.nn_hist import MatchBlock, Model as G16Model


class Block(nn.Module):
    def __init__(self, d=128, heads=4, dropout=.1):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d); self.out = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*d, d))
        self.drop = nn.Dropout(dropout); self.p = dropout

    def forward(self, x, allowed):
        b, s, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, s, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=self.p if self.training else 0.)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, s, d)))
        return x + self.drop(self.ff(self.n2(x)))


class Model(nn.Module):
    # Same label-free G16r relative features, without learned MatchBlock terms.
    feed_rel_features = G16Model.feed_rel_features

    def __init__(self, nf=104, common=True, match_heads=0):
        super().__init__()
        self.nf = nf; self.common = common; self.match_heads = 0
        self.width = 2*nf + (10 if common else 0)
        self.cp = nn.Linear(128, 128); self.hp = nn.Linear(128, 128); self.up = nn.Linear(128, 128)
        self.cat = nn.Embedding(257, 128, padding_idx=0)
        self.typ = nn.Embedding(257, 128, padding_idx=0); self.src = nn.Embedding(257, 128, padding_idx=0)
        self.pos = nn.Embedding(256, 128)
        self.numeric = nn.Linear(self.width+16, 128)
        self.blocks = nn.ModuleList([Block() for _ in range(4)])
        self.norm = nn.LayerNorm(128)
        self.match = MatchBlock(match_heads, 16) if match_heads else None
        # Transformer output + raw candidate embedding/category/numerics/feed_rel.
        self.raw_width = 128+128+self.width+16
        self.mlp = nn.Sequential(nn.Linear(128+self.raw_width+3*match_heads, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 1))

    def zero_tabular(self):
        # P0 pretraining has no tabular columns; FT enables them with zero weights.
        with torch.no_grad():
            self.numeric.weight[:, :2*self.nf].zero_()
            self.mlp[0].weight[:, 128+128+128:128+128+128+2*self.nf].zero_()
        assert self.numeric.weight[:, :2*self.nf].count_nonzero() == 0
        assert self.mlp[0].weight[:, 384:384+2*self.nf].count_nonzero() == 0

    def forward(self, c, cat, x, mask, y, h, hc, ht, hs, hm, u):
        # y is accepted only to retain the existing batch interface; it is unused.
        rel = self.feed_rel_features(c, cat, x, mask, h, hm, u)
        ce = self.cat(cat)
        encoded = self.transformer_output(c, cat, x, mask, h, hc, ht, hs, hm, u, rel, ce)
        inputs = [encoded, c, ce, x, rel]
        if self.match is not None: inputs.append(self.match(c, cat, h, hc, ht, hs, hm))
        return self.mlp(torch.cat(inputs, -1)).squeeze(-1)

    def transformer_output(self, c, cat, x, mask, h, hc, ht, hs, hm, u, rel, ce, future=None):
        cb, hb, ub = self.token_branches(c, cat, x, h, hc, ht, hs, u, rel, ce)
        if future is not None:
            cb["cand_future"] = future
        drop = getattr(self, 'ablate_token_branch', None)
        cand = sum(v for k,v in cb.items() if k != drop)
        hist = sum(v for k,v in hb.items() if k != drop)
        user = ub['user'] if drop != 'user' else torch.zeros_like(ub['user'])
        context = 1+h.shape[1]
        tokens = torch.cat([user[:, None], hist, cand], 1)
        valid = torch.cat([torch.ones_like(hm[:, :1]), hm, mask], 1)
        s = tokens.shape[1]; p = torch.arange(s, device=c.device)
        # Boolean SDPA mask: True means allowed. No batch flattening.
        structure = (p[:, None] >= context) | (p[None, :] < context)
        allowed = structure[None, None] & valid[:, None, None, :]
        for block in self.blocks: tokens = block(tokens, allowed)
        return self.norm(tokens[:, context:])

    def token_branches(self, c, cat, x, h, hc, ht, hs, u, rel, ce=None):
        if ce is None: ce = self.cat(cat)
        cb = dict(cand_item=self.cp(c), cand_category=ce,
                  cand_numeric=self.numeric(torch.cat([x, rel], -1)))
        hb = dict(hist_item=self.hp(h), hist_category=self.cat(hc), hist_type=self.typ(ht),
                  hist_source=self.src(hs), hist_position=self.pos(torch.arange(h.shape[1],device=h.device))[None].expand(h.shape[0],-1,-1))
        return cb, hb, dict(user=self.up(u))


def make_model(nf, common, recipe):
    if recipe.get('id') == 'T3':
        return T3Model(nf, common, recipe.get('t3_balance_branches', True))
    return Model(nf, common, recipe.get('nn_match_heads', 0))


class T3Model(Model):
    """T2 Transformer plus every canonical G16r head input, with fixed branch gains."""
    def __init__(self, nf=104, common=True, balance=True):
        super().__init__(nf, common, match_heads=0)
        self.balance = balance
        self.branch_norm = nn.LayerNorm(128, elementwise_affine=False)
        if balance:
            for emb in [self.cat,self.typ,self.src,self.pos]:
                nn.init.normal_(emb.weight, std=.02)
                if emb.padding_idx is not None:
                    with torch.no_grad():emb.weight[emb.padding_idx].zero_()
        # Identity exposes the exact [q,att,user,q*att,pool,x,recency7,match24,rel24].
        self.g16 = G16Model(nf,common,recency=True,d=64,layers=1,heads=2,
                            match_heads=8,match_rank=16,feed_rel=True)
        width = self.g16.mlp[0].in_features
        self.g16.mlp = nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(128+width,768),nn.GELU(),nn.Dropout(.1),
                                 nn.Linear(768,768),nn.GELU(),nn.Dropout(.1),
                                 nn.Linear(768,256),nn.GELU(),nn.Linear(256,1))
        self.g16_width = width
        self.future_projection = None

    def token_branches(self, *args, **kwargs):
        cb,hb,ub = super().token_branches(*args,**kwargs)
        if self.balance:
            for branch in [cb,hb,ub]:
                for k,v in branch.items():
                    branch[k]=self.branch_norm(v)*(1. if k in ['cand_item','hist_item','user'] else .25)
        return cb,hb,ub

    def zero_tabular(self):
        with torch.no_grad():
            self.numeric.weight[:,:2*self.nf].zero_()
            # G16r head x starts after its five d64 representation blocks.
            self.mlp[0].weight[:,128+5*64:128+5*64+2*self.nf].zero_()
        assert self.numeric.weight[:,:2*self.nf].count_nonzero()==0
        assert self.mlp[0].weight[:,448:448+2*self.nf].count_nonzero()==0

    def forward(self,c,cat,x,mask,y,h,hc,ht,hs,hm,u):
        future = None
        if self.future_projection is not None:
            future = self.future_projection(x[..., self.width:].contiguous())
            future = future.masked_fill(~mask[..., None], 0)
            x = x[..., :self.width].contiguous()
        rel=self.feed_rel_features(c,cat,x,mask,h,hm,u)
        encoded=self.transformer_output(c,cat,x,mask,h,hc,ht,hs,hm,u,rel,self.cat(cat),future)
        legacy=self.g16(c,cat,x,mask,y,h,hc,ht,hs,hm,u)
        return self.mlp(torch.cat([encoded,legacy],-1)).squeeze(-1)
