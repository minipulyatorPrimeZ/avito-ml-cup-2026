"""g146 T56+v3 ARCH: three zero-start architectural additions from the open solution (hivaze, docs/03-solution.md,
avito_ranker/model/{blocks,ranker}.py, features/feed_context.py; read only) on top of the control T3 model
(native/model.py T3Model: d128 x 4 blocks over [user, 256 events, M candidates] + G16 legacy branch + MLP head).
DEFAULT OFF: install(rt, ()) and upgrade(model, ()) change nothing; the run is the control byte for byte.

  x01 retrieval : for every candidate the 16 history events with the highest cosine (events with an embedding);
                  weight = softmax over [sink, -|k_c - k_e|^2 + a*cos + beta[type]], k = Linear(128 -> 64) of unit vectors;
                  value = LN(type + source + recency bucket floor(log2(1+pos)) + MLP(k_c - k_e)); the weighted sum goes
                  through Linear(128, 128) with zero weight and bias and is added to the candidate token before the blocks.
  x02 attention : in each of the 4 blocks the attention output (before out-proj) is multiplied by 2*sigmoid(W n1(x) + b),
                  W = b = 0 (multiplier exactly 1); the logits candidate -> [user, history] get s[block, head] * cos(c, key)
                  (key 0 = user, history keys = events, 0 for events without embedding), s = 0 at start.
  x03 feed ctx  : 10 near-duplicate features among the candidates of the feed (hivaze ctx_nd_*: max, top5u, top5h, knn_u,
                  knn_h, knn_f1, ucent, hcent, knn_u_dev, knn_h_dev), computed in forward from the batch (no labels, no
                  table), enter the candidate numeric branch and the first head layer through zero Linears;
                  candidate item branch += Linear(unit(c) * unit(u)) (zero); score += Linear([x, rel, nd] -> 1) (zero, fp32).

Zero start: the control model is built first (same RNG draws); every new module is created afterwards from its own CPU
stream (torch.initial_seed() + offset + stride*i; CPU state restored, CUDA generators untouched), so the control weights,
the global RNG and therefore batch order and dropout masks equal the control; every new path outputs exactly 0 at step 0,
so the first loss equals the control. x01 dropout draws from a private generator (seed buffer + step counter buffer),
never from the global RNG; with recompute the same mask is reproduced in backward.
Interface: install(rt, arms) patches rt.build_model / rt.runtime_recipe / rt.prepare_inputs only (never Trainer.__init__),
so g143 (Muon: install AFTER this one) and g144 (fastload: wraps Trainer.run / loaders) compose with it.
"""
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent
CFG_PATH = ROOT / 'ARCH.json'
ARMS = ('x01', 'x02', 'x03')
N_ND = 10
_CLASSES = {}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_cfg(path=CFG_PATH):
    cfg = json.loads(Path(path).read_bytes())
    x1, x3 = cfg['x01'], cfg['x03']
    need(x1['slots'] >= 1 and x1['key_dim'] >= 1 and x1['hidden'] >= 1 and 0 <= x1['dropout'] < 1, 'bad x01 config')
    need(x1['recency_buckets'] == 9, 'x01 recency buckets: floor(log2(1+pos)) for pos < 256 needs 9')
    need(cfg['x02']['cos_scale_init'] == 0.0, 'x02 cos scale must start at 0 (step 0 = control)')
    need(x3['near_dup'] == N_ND and x3['top_k'] >= 1 and x3['knn_temperature'] > 0, 'bad x03 config')
    return cfg


def parse_arms(spec):
    if spec is None:
        return ()
    if isinstance(spec, str):
        spec = [s for s in spec.replace(' ', '').split(',') if s]
    arms = tuple(sorted(set(spec)))
    need(all(a in ARMS for a in arms), f'unknown arm in {spec}; known {ARMS}')
    return arms


def arm_name(arms):
    return ''.join(parse_arms(arms)) or 'control'


@contextlib.contextmanager
def side_stream(base, index, cfg):
    """Initialise new weights from their own CPU stream; the CPU state is restored, CUDA generators are not touched."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed((int(base) + cfg['side_stream']['offset']
                                             + cfg['side_stream']['stride'] * index) % (2 ** 63))
        yield


def zero_(*modules):
    with torch.no_grad():
        for m in modules:
            for p in m.parameters():
                p.zero_()


def act_dtype(device):
    """Dtype of autocast matmul outputs on this device (bf16 under the production autocast), else float32."""
    try:
        if torch.is_autocast_enabled(device.type):
            return torch.get_autocast_dtype(device.type)
    except TypeError:
        if device.type == 'cuda' and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return torch.float32


def recompute_active():
    ar = sys.modules.get('activation_runtime')
    return bool(ar is not None and getattr(ar, 'ACTIVE', False))


# ---------------------------------------------------------------- x01
class DiffRetrieval(nn.Module):
    """hivaze HistoryRetrieval (blocks.py) in our coordinates: 257-row type/source tables (0 = padding), d = 128."""

    def __init__(self, d, slots, key_dim, hidden, scale_init, dropout, recency_buckets, seed, **_):
        super().__init__()
        self.slots, self.p, self.buckets = int(slots), float(dropout), int(recency_buckets)
        self.key = nn.Linear(128, key_dim, bias=False)
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        self.type_bias = nn.Embedding(257, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1))
        self.typ = nn.Embedding(257, d)
        self.src = nn.Embedding(257, d)
        self.rec = nn.Embedding(self.buckets, d)
        self.diff_in = nn.Linear(key_dim, hidden)
        self.diff_out = nn.Linear(hidden, d, bias=False)
        self.value_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, d)
        zero_(self.out)
        self.register_buffer('rng_seed', torch.tensor(int(seed) % (2 ** 31), dtype=torch.int64))
        self.register_buffer('rng_step', torch.zeros((), dtype=torch.int64))

    def next_seed(self):
        """Seed of this forward's dropout mask (None = no dropout). Advances the step counter (saved with the model)."""
        if not (self.training and torch.is_grad_enabled()) or self.p == 0:
            return None
        seed = (int(self.rng_seed) * 1_000_003 + int(self.rng_step)) % (2 ** 62)
        self.rng_step += 1
        return seed

    def dropout(self, x, seed):
        if seed is None:
            return x
        g = torch.Generator(device=x.device)
        g.manual_seed(seed)
        dtype = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float32
        keep = torch.rand(x.shape, generator=g, device=x.device, dtype=dtype) >= self.p
        return x.masked_fill(~keep, 0) * (1.0 / (1.0 - self.p))

    def forward(self, cn, hn, cos, c_ok, h_ok, ht, hs, seed=None):
        """cn [B,M,128], hn [B,H,128] unit vectors (0 rows where absent), cos [B,M,H] fp32; c_ok [B,M], h_ok [B,H]
        (has an embedding); ht/hs [B,H] event type/source (+1 shifted, 0 = padding). Returns [B,M,d]."""
        b, m, _ = cn.shape
        n_h = hn.shape[1]
        k = min(self.slots, n_h)
        dev = cn.device.type
        with torch.autocast(device_type=dev, enabled=False):
            top, slot = cos.float().masked_fill(~h_ok[:, None, :], -2.0).topk(k, -1)
        valid = (top > -1.5) & c_ok[..., None]
        ck = self.key(cn)
        hk = self.key(hn)
        flat = (slot + (torch.arange(b, device=cn.device) * n_h)[:, None, None]).reshape(-1)
        nk = hk.reshape(b * n_h, -1)[flat].view(b, m, k, -1)
        diff = ck[:, :, None, :] - nk
        ntype = ht.reshape(-1)[flat].view(b, m, k)
        nsrc = hs.reshape(-1)[flat].view(b, m, k)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp_max(self.buckets - 1)
        with torch.autocast(device_type=dev, enabled=False):
            logit = -(diff.float() ** 2).sum(-1) + self.scale * top + self.type_bias(ntype).squeeze(-1).float()
            logit = logit.masked_fill(~valid, float('-inf'))
            logit = torch.cat([self.sink.float().expand(b, m, 1), logit], -1)
            weight = torch.softmax(logit, -1)[..., 1:]
        hidden = self.dropout(F.relu(self.diff_in(diff)), seed)
        value = self.typ(ntype) + self.src(nsrc) + self.rec(bucket) + self.diff_out(hidden)
        value = self.value_norm(value)
        summary = (weight[..., None].to(value.dtype) * value).sum(2)
        return self.out(summary)


# ---------------------------------------------------------------- x02
def gated_block_forward(self, x, allowed, prior=None):
    """native model.Block.forward + elementwise output gate 2*sigmoid(W n1(x) + b) + cos prior on the logits."""
    b, s, d = x.shape
    xn = self.n1(x)
    q, k, v = self.qkv(xn).view(b, s, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
    mask = allowed
    if prior is not None:
        bias = prior.to(q.dtype) * self.g146_cos.to(q.dtype).view(1, -1, 1, 1)
        mask = bias.masked_fill(~allowed, float('-inf'))
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.p if self.training else 0.)
    a = a.transpose(1, 2).reshape(b, s, d)
    a = a * (2.0 * torch.sigmoid(self.g146_gate(xn)))
    x = x + self.drop(self.out(a))
    return x + self.drop(self.ff(self.n2(x)))


def _gated_forward(self, x, allowed, prior=None):
    # Same activation-recompute rule as native activation_runtime (read at call time: g144 --no-recompute switches it off).
    if recompute_active() and self.training and torch.is_grad_enabled():
        return checkpoint(lambda a, m, p: gated_block_forward(self, a, m, p), x, allowed, prior,
                          use_reentrant=False, preserve_rng_state=True)
    return gated_block_forward(self, x, allowed, prior)


def gated_class(cls):
    key = ('block', cls)
    if key not in _CLASSES:
        _CLASSES[key] = type('G146' + cls.__name__, (cls,), {'forward': _gated_forward})
    return _CLASSES[key]


# ---------------------------------------------------------------- x03
def _top_mean(S, score, sok, ar, top):
    """Mean S[i, j] over the `top` candidates j != i with the highest score (score valid), as the hivaze loop."""
    b, m, _ = S.shape
    k = min(top + 1, m)
    idx = score.masked_fill(~sok, -9.0).topk(k, -1).indices                       # [B,k] descending
    sj = torch.gather(S, 2, idx[:, None, :].expand(b, m, k))
    okj = torch.gather(sok, 1, idx)[:, None, :] & (idx[:, None, :] != ar[None, :, None])
    keep = okj & (okj.long().cumsum(-1) <= top)
    n = keep.sum(-1)
    return (sj * keep).sum(-1) / n.clamp_min(1), n > 0


@torch.no_grad()
def near_dup_features(geo, mask, x, nf, cfg):
    """hivaze feed_context._neighbours (ctx_nd_*), batched; missing values -> 0. Returns fp32 [B,M,10]."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        cn, hn, un, ok, h_ok, cos = geo['cn'], geo['hn'], geo['un'], geo['c_ok'], geo['h_ok'], geo['cos']
        b, m, _ = cn.shape
        ar = torch.arange(m, device=cn.device)
        V = cn * ok[..., None]
        S = torch.bmm(V, V.transpose(1, 2))
        pair = ok[:, :, None] & ok[:, None, :] & (ar[:, None] != ar[None, :])[None]
        uok = un.square().sum(-1) > 0
        cu = (V * un[:, None, :]).sum(-1)
        cu_ok = ok & uok[:, None]
        rank = h_ok.long().cumsum(1)
        first_max = h_ok & (rank <= cfg['hist_max_events'])
        first_mean = h_ok & (rank <= cfg['hist_mean_events'])
        ch = cos.float().masked_fill(~first_max[:, None, :], -2.0).max(-1).values
        ch_ok = ok & first_max.any(1)[:, None]
        hmean = (hn * first_mean[..., None]).sum(1)
        hmean_ok = hmean.square().sum(-1) > 0
        hmean = F.normalize(hmean, dim=-1)
        fm = F.normalize(V.sum(1), dim=-1)
        f1 = x[..., 2 * nf].float()
        f1_ok = mask & (x[..., 2 * nf + 5] < .5)
        mx = S.masked_fill(~pair, -2.0).max(-1).values
        mx_ok = pair.any(-1)
        t5u, t5u_ok = _top_mean(S, cu, cu_ok, ar, cfg['top_k'])
        t5h, t5h_ok = _top_mean(S, ch, ch_ok, ar, cfg['top_k'])
        w = torch.exp(cfg['knn_temperature'] * (S - 1.0)) * pair

        def knn(v, vok):
            ww = w * vok[:, None, :]
            den = ww.sum(-1)
            return (ww * v.masked_fill(~vok, 0.0)[:, None, :]).sum(-1) / den.clamp_min(1e-30), den > 0
        ku, ku_ok = knn(cu, cu_ok)
        kh, kh_ok = knn(ch, ch_ok)
        kf, kf_ok = knn(f1, f1_ok)
        cfm = (V * fm[:, None, :]).sum(-1)
        hc_ = (V * hmean[:, None, :]).sum(-1)
        cols = [(mx, mx_ok), (t5u, t5u_ok), (t5h, t5h_ok), (ku, ku_ok), (kh, kh_ok), (kf, kf_ok),
                (cu - cfm, cu_ok), (hc_ - cfm, ok & hmean_ok[:, None]), (cu - ku, cu_ok & ku_ok), (ch - kh, ch_ok & kh_ok)]
        out = torch.stack([torch.where(o & ok, v, torch.zeros_like(v)) for v, o in cols], -1)
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------- the arm model
class ArmMixin:
    """Forward of the control T3Model (model.py lines 56-87, 117-137) with the g146 additions at their places."""

    def g146_geometry(self, c, mask, h, hm, u):
        with torch.no_grad(), torch.autocast(device_type=c.device.type, enabled=False):
            cf, hf, uf = c.float(), h.float(), u.float()
            geo = dict(c_ok=mask & (cf.square().sum(-1) > 0), h_ok=hm & (hf.square().sum(-1) > 0),
                       cn=F.normalize(cf, dim=-1), hn=F.normalize(hf, dim=-1), un=F.normalize(uf, dim=-1))
            geo['cn'] = geo['cn'] * geo['c_ok'][..., None]
            geo['hn'] = geo['hn'] * geo['h_ok'][..., None]
            geo['cos'] = torch.bmm(geo['cn'], geo['hn'].transpose(1, 2))
        return geo

    def g146_branches(self, c, cat, x, h, hc, ht, hs, u, rel, ce, geo, nd):
        # = Model.token_branches + T3Model.token_branches (balance), with x03 terms added before the branch norm
        if ce is None:
            ce = self.cat(cat)
        item = self.cp(c)
        if getattr(self, 'g146_eu', None) is not None:
            item = item + self.g146_eu(geo['cn'] * geo['un'][:, None, :])
        numeric = self.numeric(torch.cat([x, rel], -1))
        if nd is not None:
            numeric = numeric + self.g146_nd_tok(nd)
        cb = dict(cand_item=item, cand_category=ce, cand_numeric=numeric)
        hb = dict(hist_item=self.hp(h), hist_category=self.cat(hc), hist_type=self.typ(ht),
                  hist_source=self.src(hs), hist_position=self.pos(torch.arange(h.shape[1], device=h.device))[None].expand(h.shape[0], -1, -1))
        ub = dict(user=self.up(u))
        if self.balance:
            for branch in [cb, hb, ub]:
                for k, v in branch.items():
                    branch[k] = self.branch_norm(v) * (1. if k in ['cand_item', 'hist_item', 'user'] else .25)
        return cb, hb, ub

    def g146_retrieve(self, geo, ht, hs):
        r = self.g146_retrieval
        seed = r.next_seed()
        args = (geo['cn'], geo['hn'], geo['cos'], geo['c_ok'], geo['h_ok'], ht, hs, seed)
        if self.g146_cfg['x01'].get('recompute', True) and recompute_active() and self.training and torch.is_grad_enabled():
            return checkpoint(r, *args, use_reentrant=False, preserve_rng_state=False)
        return r(*args)

    def g146_prior(self, geo, context, s, device):
        """[B,1,S,S] in the attention dtype: rows = candidates, cols 0 = cos(c,u), 1..H = cos(c,event); else 0."""
        with torch.no_grad():
            dtype = act_dtype(device)
            with torch.autocast(device_type=device.type, enabled=False):
                cu = (geo['cn'] * geo['un'][:, None, :]).sum(-1)
                block = torch.cat([cu[..., None], geo['cos']], -1).to(dtype)
            prior = torch.zeros(block.shape[0], s, s, dtype=dtype, device=device)
            prior[:, context:, :context] = block
        return prior[:, None]

    def g146_transformer(self, c, cat, x, mask, h, hc, ht, hs, hm, u, rel, ce, geo, nd, future=None):
        cb, hb, ub = self.g146_branches(c, cat, x, h, hc, ht, hs, u, rel, ce, geo, nd)
        if future is not None:
            cb['cand_future'] = future
        drop = getattr(self, 'ablate_token_branch', None)
        cand = sum(v for k, v in cb.items() if k != drop)
        hist = sum(v for k, v in hb.items() if k != drop)
        user = ub['user'] if drop != 'user' else torch.zeros_like(ub['user'])
        if getattr(self, 'g146_retrieval', None) is not None:
            cand = cand + self.g146_retrieve(geo, ht, hs)
        context = 1 + h.shape[1]
        tokens = torch.cat([user[:, None], hist, cand], 1)
        valid = torch.cat([torch.ones_like(hm[:, :1]), hm, mask], 1)
        s = tokens.shape[1]
        p = torch.arange(s, device=c.device)
        structure = (p[:, None] >= context) | (p[None, :] < context)
        allowed = structure[None, None] & valid[:, None, None, :]
        if 'x02' in self.g146_arms:
            prior = self.g146_prior(geo, context, s, c.device)
            for block in self.blocks:
                tokens = block(tokens, allowed, prior)
        else:
            for block in self.blocks:
                tokens = block(tokens, allowed)
        return self.norm(tokens[:, context:])

    def forward(self, c, cat, x, mask, y, h, hc, ht, hs, hm, u):
        future = None
        if getattr(self, 'future_projection', None) is not None:      # K1 engine model (pkg4070_d29_ft) only
            future = self.future_projection(x[..., self.width:].contiguous()).masked_fill(~mask[..., None], 0)
            x = x[..., :self.width].contiguous()
        rel = self.feed_rel_features(c, cat, x, mask, h, hm, u)
        geo = self.g146_geometry(c, mask, h, hm, u)
        nd = near_dup_features(geo, mask, x, self.nf, self.g146_cfg['x03']) if 'x03' in self.g146_arms else None
        encoded = self.g146_transformer(c, cat, x, mask, h, hc, ht, hs, hm, u, rel, self.cat(cat), geo, nd, future)
        legacy = self.g16(c, cat, x, mask, y, h, hc, ht, hs, hm, u)
        feat = torch.cat([encoded, legacy], -1)
        if nd is None:
            return self.mlp(feat).squeeze(-1)
        z = self.mlp[0](feat) + self.g146_nd_head(nd)
        for layer in list(self.mlp)[1:]:
            z = layer(z)
        score = z.squeeze(-1)
        if getattr(self, 'g146_wide', None) is not None:
            with torch.autocast(device_type=c.device.type, enabled=False):
                score = score.float() + self.g146_wide(torch.cat([x.float(), rel.float(), nd], -1)).squeeze(-1)
        return score


def arm_class(cls):
    key = ('model', cls)
    if key not in _CLASSES:
        _CLASSES[key] = type('G146' + cls.__name__, (ArmMixin, cls), {})
    return _CLASSES[key]


def upgrade(model, arms, cfg=None, seed=None):
    """Attach the arms to an already built T3Model (in place; returns it). No arms -> the model is returned untouched."""
    arms = parse_arms(arms)
    if not arms:
        return model
    cfg = cfg or load_cfg()
    need(not hasattr(model, 'g146_arms'), 'model already upgraded')
    need(hasattr(model, 'g16') and hasattr(model, 'blocks') and hasattr(model, 'branch_norm'), 'g146 needs a T3Model')
    base = torch.initial_seed() if seed is None else int(seed)
    d = model.norm.normalized_shape[0]
    rel_width = model.numeric.in_features - model.width
    model.g146_arms = arms
    model.g146_cfg = cfg
    if 'x01' in arms:
        with side_stream(base, 1, cfg):
            model.g146_retrieval = DiffRetrieval(d, seed=base, **cfg['x01'])
    if 'x02' in arms:
        for i, blk in enumerate(model.blocks):
            with side_stream(base, 3 + 2 * i, cfg):
                blk.g146_gate = nn.Linear(d, d)
            zero_(blk.g146_gate)
            blk.g146_cos = nn.Parameter(torch.full((blk.heads,), float(cfg['x02']['cos_scale_init'])))
            blk.__class__ = gated_class(type(blk))
    if 'x03' in arms:
        x3 = cfg['x03']
        with side_stream(base, 11, cfg):
            model.g146_nd_tok = nn.Linear(N_ND, d)
            model.g146_nd_head = nn.Linear(N_ND, model.mlp[0].out_features)
            model.g146_eu = nn.Linear(128, d, bias=False) if x3['eu'] else None
            model.g146_wide = nn.Linear(model.width + rel_width + N_ND, 1) if x3['wide'] else None
        zero_(*[m for m in (model.g146_nd_tok, model.g146_nd_head, model.g146_eu, model.g146_wide) if m is not None])
    model.__class__ = arm_class(type(model))
    return model


def arms_from_state_dict(sd):
    """Which arms a saved state dict carries (for K1 / zero-shot rebuilds)."""
    keys = list(sd)
    found = []
    if any(k.startswith('g146_retrieval.') for k in keys):
        found.append('x01')
    if any('.g146_gate.' in k for k in keys):
        found.append('x02')
    if any(k.startswith('g146_nd_tok.') for k in keys):
        found.append('x03')
    return tuple(found)


def patch_make_model(t3_module, arms, cfg=None):
    """K1 engine hook (pkg4070_d29_ft native model.make_model): build the native model, then upgrade it. Untested on K1."""
    native = t3_module.make_model

    def make_model(nf, common, recipe):
        return upgrade(native(nf, common, recipe), arms, cfg)
    t3_module.make_model = make_model
    return native


def new_param_names(model):
    return [n for n, _ in model.named_parameters() if 'g146_' in n]


def install(rt, arms, cfg=None, extra_sha=None):
    """Patch an already configured native runtime (control configure() ran first). No arms -> nothing is patched.
    Order with g143: g146.install BEFORE full_pre_muon.install (Muon re-compiles Trainer.__init__ with a copy of the
    runtime globals, so build_model must already be the g146 one). g144 fastload hooks configure()/Trainer.run: free order."""
    arms = parse_arms(arms)
    if not arms:
        return None
    cfg = cfg or load_cfg()
    need(rt.Trainer.__init__.__module__ == rt.__name__,
         'Trainer.__init__ is already replaced (g143?): install g146 first, then g143')
    need(not getattr(rt, 'G146_INSTALLED', False), 'g146 already installed on this runtime')
    native_build = rt.build_model

    def build_model(recipe, nf):
        model = native_build(recipe, nf)
        need(type(model) is rt.T3Model, f'g146 needs the d128 T3 model, got {type(model).__name__}')
        return upgrade(model, arms, cfg)

    native_recipe = rt.runtime_recipe

    def runtime_recipe(**kw):
        r = native_recipe(**kw)
        r['g146_arch'] = dict(arms=list(arms), x01=cfg['x01'] if 'x01' in arms else None,
                              x02=cfg['x02'] if 'x02' in arms else None, x03=cfg['x03'] if 'x03' in arms else None,
                              note='zero-start additions: x01 diff-retrieval 16 events, x02 attention gate + cos prior, '
                                   'x03 near-duplicate features + e*u + linear bypass')
        return r

    prepare = rt.prepare_inputs

    def prepare_inputs(recipe=None):
        inputs = prepare(recipe)
        inputs['data_fingerprint'] += (':G146:' + ','.join(arms) + ':' + sha(CFG_PATH) + ':' + sha(Path(__file__))
                                       + ''.join(':' + sha(p) for p in (extra_sha or ())))
        inputs['format'] += '; g146 arch ' + ','.join(arms)
        return inputs

    rt.build_model = build_model
    rt.runtime_recipe = runtime_recipe
    rt.prepare_inputs = prepare_inputs
    rt.G146_INSTALLED = arms
    return cfg
