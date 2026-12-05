"""Opt-in PostSetDCN + CatRel + DualHM T3 variant ported from Gate 3."""
import torch
from torch import nn
from torch.nn import functional as F
from src.nn_hist import MatchBlock, Model as G16Model
import model as original


class PostSetBlock(nn.Module):
    def __init__(self, d_post=192, heads=6, dropout=.1):
        super().__init__()
        self.heads = heads; self.p = dropout
        self.n1 = nn.LayerNorm(d_post); self.n2 = nn.LayerNorm(d_post)
        self.qkv = nn.Linear(d_post, 3*d_post); self.out = nn.Linear(d_post, d_post)
        self.pair_proj = nn.Linear(4, heads, bias=False)
        nn.init.zeros_(self.pair_proj.weight)
        self.ff = nn.Sequential(nn.Linear(d_post, 2*d_post), nn.GELU(), nn.Dropout(dropout), nn.Linear(2*d_post, d_post))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask, pair_feats):
        b, m, d = x.shape
        m_f = mask[..., None].to(x.dtype)
        x = x * m_f
        q, k, v = self.qkv(self.n1(x)).view(b, m, 3, self.heads, d//self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.pair_proj(pair_feats.to(self.pair_proj.weight.dtype)).permute(0, 3, 1, 2)
        eye = torch.eye(m, dtype=torch.bool, device=x.device)[None, None, :, :]
        # Allow self-attention on padded query rows so softmax never encounters all -inf.
        allowed = mask[:, None, None, :] | (eye & (~mask[:, None, :, None]))
        attn_mask = bias.to(q.dtype).masked_fill(~allowed, float('-inf'))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=self.p if self.training else 0.)
        x = x + self.drop(self.out(a.transpose(1, 2).reshape(b, m, d)))
        x = x + self.drop(self.ff(self.n2(x)))
        return x * m_f


class PostSetDCN(nn.Module):
    def __init__(self, d_tot, tab_start, tab_end, d_post=192, heads=6, rank=64, layers=2, dcn_layers=2, dropout=.1):
        super().__init__()
        self.d_tot = d_tot; self.tab_start = tab_start; self.tab_end = tab_end
        self.tab_dim = tab_end - tab_start; self.nontab_dim = d_tot - self.tab_dim; self.d_post = d_post
        self.nontab_norm = nn.LayerNorm(self.nontab_dim)
        self.nontab_proj = nn.Linear(self.nontab_dim, d_post)
        self.tab_proj = nn.Linear(self.tab_dim, d_post, bias=False)
        self.dcn_nontab = nn.Linear(self.nontab_dim, d_post)
        self.dcn_tab = nn.Linear(self.tab_dim, d_post, bias=False)
        self.dcn_u = nn.ModuleList([nn.Linear(d_post, rank, bias=False) for _ in range(dcn_layers)])
        self.dcn_v = nn.ModuleList([nn.Linear(rank, d_post, bias=True) for _ in range(dcn_layers)])
        for v in self.dcn_v:
            nn.init.normal_(v.weight, std=.02); nn.init.zeros_(v.bias)
        self.dcn_norm = nn.LayerNorm(d_post)
        self.dcn_proj_out = nn.Linear(d_post, d_tot)
        nn.init.normal_(self.dcn_proj_out.weight, std=.01); nn.init.zeros_(self.dcn_proj_out.bias)
        self.set_blocks = nn.ModuleList([PostSetBlock(d_post, heads, dropout) for _ in range(layers)])
        self.set_norm = nn.LayerNorm(d_post)
        self.proj_out = nn.Linear(d_post, d_tot)
        nn.init.normal_(self.proj_out.weight, std=.01); nn.init.zeros_(self.proj_out.bias)
        self.post_gate = nn.Parameter(torch.tensor(.1))

    def zero_tabular(self):
        with torch.no_grad():
            self.tab_proj.weight.zero_()
            self.dcn_tab.weight.zero_()
        assert self.tab_proj.weight.count_nonzero() == 0
        assert self.dcn_tab.weight.count_nonzero() == 0

    def _pair_feats(self, c, cat, mask):
        with torch.autocast(device_type=c.device.type, enabled=False):
            c_valid = mask & (c.detach().float().square().sum(-1) > 0)
            cn = F.normalize(c.float().masked_fill(~c_valid.unsqueeze(-1), 0.), dim=-1)
            cand_cos = torch.bmm(cn, cn.transpose(1, 2))
            pair_c = c_valid[:, :, None] & c_valid[:, None, :]
            cand_cos = cand_cos.masked_fill(~pair_c, 0.)
            same_cat = ((cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & mask[:, :, None] & mask[:, None, :]).float()
            cos90 = ((cand_cos > .90) & pair_c).float()
            cos97 = ((cand_cos > .97) & pair_c).float()
            return torch.stack([same_cat, cand_cos, cos90, cos97], -1)

    def forward(self, u_in, c, cat, mask):
        # Split raw tabular slice so LayerNorm stats never shift when FT enables tabular columns.
        u_nontab = torch.cat([u_in[..., :self.tab_start], u_in[..., self.tab_end:]], -1)
        u_tab = u_in[..., self.tab_start:self.tab_end]
        u_ln = self.nontab_norm(u_nontab)
        dcn_x0 = self.dcn_nontab(u_ln) + self.dcn_tab(u_tab)
        dcn_h = dcn_x0
        for u_lin, v_lin in zip(self.dcn_u, self.dcn_v):
            dcn_h = dcn_h + dcn_x0 * v_lin(u_lin(dcn_h))
        dcn_out = self.dcn_proj_out(self.dcn_norm(dcn_h))
        set_h = self.nontab_proj(u_ln) + self.tab_proj(u_tab) + dcn_h
        pair_feats = self._pair_feats(c, cat, mask)
        for blk in self.set_blocks:
            set_h = blk(set_h, mask, pair_feats)
        set_out = self.proj_out(self.set_norm(set_h))
        return (u_in + dcn_out + self.post_gate * set_out) * mask[..., None].to(u_in.dtype)


class PostSetBaseModel(nn.Module):
    feed_rel_features = G16Model.feed_rel_features
    feed_rel_width = G16Model.feed_rel_width

    def __init__(self, nf=104, common=True, match_heads=0, d=128, layers=4, heads=4, dual_hm=False, cat_rel=False):
        super().__init__()
        self.nf = nf; self.common = common; self.match_heads = 0; self.d = d
        self.dual_hm = bool(dual_hm); self.cat_rel = bool(cat_rel)
        self.width = 2*nf + (10 if common else 0)
        self.rel_width = (10 if common else 0) + 6 + (22 if self.cat_rel else 0)
        self.cp = nn.Linear(128, d); self.hp = nn.Linear(128, d); self.up = nn.Linear(128, d)
        self.cat = nn.Embedding(257, d, padding_idx=0)
        self.typ = nn.Embedding(257, d, padding_idx=0); self.src = nn.Embedding(257, d, padding_idx=0)
        self.pos = nn.Embedding(256, d)
        self.numeric = nn.Linear(self.width+self.rel_width, d)
        self.blocks = nn.ModuleList([original.Block(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.match = MatchBlock(match_heads, 16) if match_heads else None
        self.raw_width = 128+128+self.width+self.rel_width
        self.mlp = nn.Sequential(nn.Linear(d+self.raw_width+3*match_heads, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 1))

    def zero_tabular(self):
        with torch.no_grad():
            self.numeric.weight[:, :2*self.nf].zero_()
            self.mlp[0].weight[:, self.d+128+128:self.d+128+128+2*self.nf].zero_()
        assert self.numeric.weight[:, :2*self.nf].count_nonzero() == 0
        assert self.mlp[0].weight[:, self.d+256:self.d+256+2*self.nf].count_nonzero() == 0

    def transformer_output(self, c, cat, x, mask, h, hc, ht, hs, hm, u, rel, ce):
        cb, hb, ub = self.token_branches(c, cat, x, h, hc, ht, hs, u, rel, ce)
        drop = getattr(self, 'ablate_token_branch', None)
        cand = sum(v for k, v in cb.items() if k != drop)
        hist = sum(v for k, v in hb.items() if k != drop)
        user = ub['user'] if drop != 'user' else torch.zeros_like(ub['user'])
        context = 1 + h.shape[1]
        tokens = torch.cat([user[:, None], hist, cand], 1)
        valid = torch.cat([torch.ones((hm.shape[0], 1), dtype=hm.dtype, device=hm.device), hm, mask], 1)
        s = tokens.shape[1]; p = torch.arange(s, device=c.device)
        structure = (p[:, None] >= context) | (p[None, :] < context)
        allowed = structure[None, None] & valid[:, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, allowed)
        return self.norm(tokens[:, context:])

    def token_branches(self, c, cat, x, h, hc, ht, hs, u, rel, ce=None):
        if ce is None: ce = self.cat(cat)
        cb = dict(cand_item=self.cp(c), cand_category=ce,
                  cand_numeric=self.numeric(torch.cat([x, rel], -1)))
        hb = dict(hist_item=self.hp(h), hist_category=self.cat(hc), hist_type=self.typ(ht),
                  hist_source=self.src(hs), hist_position=self.pos(torch.arange(h.shape[1], device=h.device))[None].expand(h.shape[0], -1, -1))
        return cb, hb, dict(user=self.up(u))


class PostSetT3Model(PostSetBaseModel):
    """T3Model extended with dual_hm, cat_rel, and optional PostSetDCN head."""
    def __init__(self, nf=104, common=True, balance=True, d=128, layers=4, heads=4, dual_hm=False, cat_rel=False, postset=False):
        super().__init__(nf, common, match_heads=0, d=d, layers=layers, heads=heads, dual_hm=dual_hm, cat_rel=cat_rel)
        self.balance = balance
        self.branch_norm = nn.LayerNorm(d, elementwise_affine=False)
        if balance:
            for emb in (self.cat, self.typ, self.src, self.pos):
                nn.init.normal_(emb.weight, std=.02)
                if emb.padding_idx is not None:
                    with torch.no_grad(): emb.weight[emb.padding_idx].zero_()
        self.g16 = G16Model(nf, common, recency=True, d=64, layers=1, heads=2,
                            match_heads=8, match_rank=16, feed_rel=True,
                            dual_hm=self.dual_hm, cat_rel=self.cat_rel)
        width = self.g16.mlp[0].in_features
        self.g16.mlp = nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(d+width, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 768), nn.GELU(), nn.Dropout(.1),
                                 nn.Linear(768, 256), nn.GELU(), nn.Linear(256, 1))
        self.g16_width = width
        self.postset = PostSetDCN(d+width, d+320, d+320+2*nf) if postset else None

    def token_branches(self, *args, **kwargs):
        cb, hb, ub = super().token_branches(*args, **kwargs)
        if self.balance:
            for branch in (cb, hb, ub):
                for k, v in branch.items():
                    branch[k] = self.branch_norm(v) * (1. if k in ('cand_item', 'hist_item', 'user') else .25)
        return cb, hb, ub

    def zero_tabular(self):
        with torch.no_grad():
            self.numeric.weight[:, :2*self.nf].zero_()
            self.mlp[0].weight[:, self.d+5*64:self.d+5*64+2*self.nf].zero_()
        assert self.numeric.weight[:, :2*self.nf].count_nonzero() == 0
        assert self.mlp[0].weight[:, self.d+320:self.d+320+2*self.nf].count_nonzero() == 0
        if self.postset is not None:
            self.postset.zero_tabular()

    def forward(self, c, cat, x, mask, y, h, hc, ht, hs, hm, u):
        if self.dual_hm or self.cat_rel or self.postset is not None:
            c = c.masked_fill(~mask.unsqueeze(-1), 0.)
            x = x.masked_fill(~mask.unsqueeze(-1), 0.)
            cat = cat.masked_fill(~mask, 0)
            h = h.masked_fill(~hm.unsqueeze(-1), 0.)
            hc = hc.masked_fill(~hm, 0); ht = ht.masked_fill(~hm, 0); hs = hs.masked_fill(~hm, 0)
        rel = self.feed_rel_features(c, cat, x, mask, h, hm, u, hc=hc) if self.cat_rel else self.feed_rel_features(c, cat, x, mask, h, hm, u)
        encoded = self.transformer_output(c, cat, x, mask, h, hc, ht, hs, hm, u, rel, self.cat(cat))
        legacy = self.g16(c, cat, x, mask, y, h, hc, ht, hs, hm, u)
        feat = torch.cat([encoded, legacy], -1)
        if self.postset is not None:
            feat = self.postset(feat, c, cat, mask)
        return self.mlp(feat).squeeze(-1)
