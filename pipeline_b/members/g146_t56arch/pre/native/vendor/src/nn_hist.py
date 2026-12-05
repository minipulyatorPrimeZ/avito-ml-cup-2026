# Native method/class bodies copied verbatim; unused FT/CLI imports omitted.
from pathlib import Path
import math
import numpy as np
import polars as pl
import torch
from torch import nn
from src import data
H = 256

class FeedData:
    def __init__(self, split, cfg, feats=None, common=False, tabular=True):
        root = Path(cfg['data_dir']) / split
        raw = pl.concat([pl.read_parquet(p, columns=['feed_id', 'item_id', 'item_id__embedding_idx',
            'history__item_id__embedding_idx', 'history__category_id', 'history__event_type',
            'history__event_source', 'user_embedding']) for p in data.part_files(root)], how='vertical_relaxed')
        assert raw['feed_id'].n_unique() == len(raw)
        raw = raw.sort('feed_id')
        cache = data.load_cached(split, cfg=cfg, version='v1').sort(['feed_id', 'cand_idx'])
        if feats is None:
            feats = feature_list(cache, {})
        self.feats = feats
        self.common = common
        if common: self.common_x = cache.select([f"f{i}" for i in range(1, 6)]).cast(pl.Float32).to_numpy()
        # Assert both keys and item identities, not just matching row counts.
        keys = raw.select('feed_id', 'item_id').with_columns(
            pl.int_ranges(0, pl.col('item_id').list.len()).alias('cand_idx')).explode(['item_id', 'cand_idx'])
        assert keys.select('feed_id', 'item_id', 'cand_idx').equals(cache.select('feed_id', 'item_id', 'cand_idx'))
        self.frame = cache.select([c for c in ['feed_id', 'item_id', 'user_id', 'cand_idx', 'target', 'f1'] if c in cache.columns])
        self.x = cache.select(feats).cast(pl.Float32).to_numpy() if tabular else None
        self.cat = cache['category_id'].to_numpy().astype(np.int64)
        self.cidx = raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
        self.lens = raw['item_id'].list.len().to_numpy().astype(np.int64)
        self.offset = np.r_[0, np.cumsum(self.lens)]
        self.raw = raw
        # val/test: эмбеддинги своего split небольшие (0.3–0.6 ГБ) — целиком в RAM, без чтений с диска.
        self.emb = np.asarray(data.open_embeddings(root))
        assert self.offset[-1] == len(cache)

    def _prep(self):
        # Плоские numpy-массивы истории и пользователя — один раз на файл вместо polars.row() на каждую ленту.
        if getattr(self, '_ready', False):
            return
        raw = self.raw
        hist = raw['history__item_id__embedding_idx'].fill_null([]).list.head(H)
        self.h_len = hist.list.len().to_numpy().astype(np.int64)
        self.h_off = np.r_[0, np.cumsum(self.h_len)]
        self.h_idx = hist.explode().drop_nulls().to_numpy().astype(np.int64) if self.h_off[-1] else np.zeros(0, np.int64)
        self.h_cols = {}
        for name in ('history__category_id', 'history__event_type', 'history__event_source'):
            col = raw[name].fill_null([]).list.head(H)
            arr = col.explode().drop_nulls().to_numpy().astype(np.int64) if self.h_off[-1] else np.zeros(0, np.int64)
            self.h_cols[name] = arr
        self.u_emb = np.stack(raw['user_embedding'].to_numpy()).astype(np.float32) / 127
        self.y_flat = (self.frame['target'].to_numpy().astype(np.float32) if 'target' in self.frame.columns else None)
        self._ready = True

    def batch(self, ids, mean, std):
        # Векторная сборка батча: те же тензоры, что batch_slow (проверено сравнением), но без цикла по лентам.
        self._prep()
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids); lens = self.lens[ids]; m = int(lens.max()); f = len(self.feats)
        c = np.zeros((n, m, 128), np.float32); cat = np.zeros((n, m), np.int64)
        x = np.zeros((n, m, 2*f + (10 if self.common else 0)), np.float32); mask = np.zeros((n, m), bool)
        y = np.zeros((n, m), np.float32); h = np.zeros((n, H, 128), np.float32)
        hc = np.zeros((n, H), np.int64); ht = hc.copy(); hs = hc.copy(); hm = np.zeros((n, H), bool)
        total = int(lens.sum())
        rows = np.repeat(np.arange(n), lens)
        cols = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        flat = np.repeat(self.offset[ids], lens) + cols
        ix = self.cidx[flat]; ok = ix >= 0
        if ok.any():
            c[rows[ok], cols[ok]] = self.emb[ix[ok]].astype(np.float32) / 127
        cat[rows, cols] = np.clip(self.cat[flat] + 1, 0, 256)
        if self.x is not None:
            v = self.x[flat]; valid = np.isfinite(v)
            if isinstance(mean, tuple):
                center, log_mask, clip = mean
                v = np.where(log_mask, np.sign(v) * np.log1p(np.abs(v)), v)
                normalized = (v-center)/std
                if clip is not None: normalized = np.clip(normalized, -clip, clip)
            else:
                normalized = (v-mean)/std
            x[rows, cols, :f] = np.where(valid, normalized, 0)
            x[rows, cols, f:2*f] = ~valid
        if self.common:
            v = self.common_x[flat]; valid = np.isfinite(v)
            x[rows, cols, 2*f:2*f+5] = np.where(valid, np.sign(v)*np.log1p(np.abs(v)), 0)
            x[rows, cols, 2*f+5:] = ~valid
        mask[rows, cols] = True
        if self.y_flat is not None: y[rows, cols] = self.y_flat[flat]
        hl = self.h_len[ids]; htotal = int(hl.sum())
        if htotal:
            hrows = np.repeat(np.arange(n), hl)
            hcols = np.arange(htotal) - np.repeat(np.cumsum(hl) - hl, hl)
            hflat = np.repeat(self.h_off[ids], hl) + hcols
            hix = self.h_idx[hflat]; hok = hix >= 0
            if hok.any():
                h[hrows[hok], hcols[hok]] = self.emb[hix[hok]].astype(np.float32) / 127
            hm[hrows, hcols] = True
            for dest, name in [(hc, 'history__category_id'), (ht, 'history__event_type'), (hs, 'history__event_source')]:
                dest[hrows, hcols] = np.clip(self.h_cols[name][hflat] + 1, 0, 256)
        u = self.u_emb[ids].copy()
        result = [torch.from_numpy(t) for t in (c, cat, x, mask, y, h, hc, ht, hs, hm, u)]
        if getattr(self, 'pos_tower', False):
            pos = np.zeros((n, m), np.int64)
            pos[rows, cols] = self.positions[flat]
            result.append(torch.from_numpy(pos))
        return result

    def batch_slow(self, ids, mean, std):
        n = len(ids); m = int(self.lens[ids].max()); f = len(self.feats)
        c = np.zeros((n, m, 128), np.float32); cat = np.zeros((n, m), np.int64)
        x = np.zeros((n, m, 2*f + (10 if self.common else 0)), np.float32); mask = np.zeros((n, m), bool)
        y = np.zeros((n, m), np.float32); h = np.zeros((n, H, 128), np.float32)
        hc = np.zeros((n, H), np.int64); ht = hc.copy(); hs = hc.copy(); hm = np.zeros((n, H), bool)
        u = np.zeros((n, 128), np.float32)
        for j, i in enumerate(ids):
            a, b = self.offset[i:i+2]; z = b-a
            ix = self.cidx[a:b]; ok = ix >= 0
            c[j, :z][ok] = self.emb[ix[ok]].astype(np.float32) / 127
            cat[j, :z] = np.clip(self.cat[a:b] + 1, 0, 256)
            if self.x is not None:
                v = self.x[a:b]; valid = np.isfinite(v)
                if isinstance(mean, tuple):
                    center, log_mask, clip = mean
                    v = np.where(log_mask, np.sign(v) * np.log1p(np.abs(v)), v)
                    normalized = (v-center)/std
                    if clip is not None: normalized = np.clip(normalized, -clip, clip)
                else:
                    normalized = (v-mean)/std
                x[j, :z, :f] = np.where(valid, normalized, 0)
                x[j, :z, f:2*f] = ~valid
            if self.common:
                v = self.common_x[a:b]; valid = np.isfinite(v)
                x[j, :z, 2*f:2*f+5] = np.where(valid, np.sign(v)*np.log1p(np.abs(v)), 0)
                x[j, :z, 2*f+5:] = ~valid
            mask[j, :z] = True
            if 'target' in self.frame.columns: y[j, :z] = self.frame['target'][a:b].to_numpy()
            row = self.raw.row(int(i), named=True)
            ix = np.asarray((row['history__item_id__embedding_idx'] or [])[:H], dtype=np.int64)
            k = len(ix); ok = ix >= 0
            if k:
                h[j, :k][ok] = self.emb[ix[ok]].astype(np.float32) / 127
                hm[j, :k] = True
                for dest, name in [(hc, 'history__category_id'), (ht, 'history__event_type'), (hs, 'history__event_source')]:
                    dest[j, :k] = np.clip(np.asarray(row[name][:k], dtype=np.int64) + 1, 0, 256)
            u[j] = np.asarray(row['user_embedding'], dtype=np.float32) / 127
        result = [torch.from_numpy(t) for t in (c, cat, x, mask, y, h, hc, ht, hs, hm, u)]
        if getattr(self, 'pos_tower', False):
            pos = np.zeros((n, m), np.int64)
            for j, i in enumerate(ids):
                a, b = self.offset[i:i+2]
                pos[j, :b-a] = self.positions[a:b]
            result.append(torch.from_numpy(pos))
        return result


class MatchBlock(nn.Module):
    """nn_match_heads: K обучаемых метрик сходства кандидата со ВСЕМИ событиями истории (fp32), s_k = cos + <cU_k, hV_k>/√r
    + β_k·[та же категория]; V=0 и β=0 на старте, т. е. все головы начинают с точного косинуса. По каждой голове 3 признака
    в голову сети: (logsumexp(a·s + сдвиг тип/источник/давность) − log n)/a, max по всей истории, max по первым 32 событиям."""
    AGE = (1, 3, 10, 32, 64, 128, 192)

    def __init__(self, heads, rank):
        super().__init__()
        self.k = heads; self.r = rank
        self.U = nn.Parameter(torch.randn(128, heads * rank) / math.sqrt(128))
        self.V = nn.Parameter(torch.zeros(128, heads * rank))
        self.scale = nn.Parameter(torch.full((heads,), 8.0))
        self.b_cat = nn.Parameter(torch.zeros(heads))
        self.b_type = nn.Embedding(257, heads); self.b_src = nn.Embedding(257, heads); self.b_age = nn.Embedding(len(self.AGE) + 1, heads)
        for e in (self.b_type, self.b_src, self.b_age): nn.init.zeros_(e.weight)

    def forward(self, c, cat, h, hc, ht, hs, hm):
        with torch.autocast(device_type=c.device.type, enabled=False):
            b, m, _ = c.shape; n_h = h.shape[1]; k, r = self.k, self.r
            if n_h == 0:
                return c.new_zeros((b, m, 3 * k), dtype=torch.float32)
            cn = nn.functional.normalize(c.float(), dim=-1); hn = nn.functional.normalize(h.float(), dim=-1)
            cos = torch.bmm(cn, hn.transpose(1, 2))  # (B,M,H)
            cu = (cn @ self.U).view(b, m, k, r).transpose(1, 2)  # (B,K,M,r)
            hv = (hn @ self.V).view(b, n_h, k, r).transpose(1, 2)  # (B,K,H,r)
            same = (cat[:, :, None] == hc[:, None, :]).float()
            s = cos[:, None] + torch.matmul(cu, hv.transpose(-1, -2)) / math.sqrt(r) + self.b_cat[None, :, None, None] * same[:, None]
            valid = hm[:, None, None, :]
            pos = torch.arange(n_h, device=h.device)
            age = torch.bucketize(pos, pos.new_tensor(self.AGE))
            bias = (self.b_type(ht) + self.b_src(hs) + self.b_age(age)[None]).permute(0, 2, 1)[:, :, None, :]  # (B,K,1,H)
            a = self.scale.clamp(min=1.0)[None, :, None]
            logits = (a[..., None] * s + bias).masked_fill(~valid, -1e4)
            lse = (torch.logsumexp(logits, -1) - hm.sum(1).clamp(min=1).float().log()[:, None, None]) / a
            mx = s.masked_fill(~valid, -4.0).max(-1).values
            v32 = valid & (pos < 32)
            mx32 = torch.where(v32.any(-1), s.masked_fill(~v32, -4.0).max(-1).values, torch.zeros_like(mx))
            out = torch.cat([lse, mx, mx32], 1).masked_fill(~hm.any(1)[:, None, None], 0)  # (B,3K,M)
        return out.transpose(1, 2)


def _feed_z(v, valid, clip=5.0):
    """z-оценка внутри ленты по допустимым кандидатам (дифференцируемо); вне допустимых — 0."""
    w = valid.to(v.dtype); n = w.sum(1, keepdim=True).clamp(min=1)
    mu = (v * w).sum(1, keepdim=True) / n
    sd = ((((v - mu) ** 2) * w).sum(1, keepdim=True) / n + 1e-6).sqrt().clamp(min=1e-3)
    return ((v - mu) / sd).clamp(-clip, clip) * w


@torch.no_grad()
def _feed_pct(v, valid):
    """Средний ранг внутри ленты в [0,1] (ничьи — пополам): доля допустимых кандидатов ленты со значением ниже."""
    vm = valid[:, None, :]
    less = ((v[:, None, :] < v[:, :, None]) & vm).sum(-1).to(v.dtype)
    eq = (((v[:, None, :] == v[:, :, None]) & vm).sum(-1) - 1).clamp(min=0).to(v.dtype)
    n = valid.sum(1, keepdim=True).to(v.dtype)
    return (less + .5 * eq) / (n - 1).clamp(min=1) * valid.to(v.dtype)


def _masked_max(sim, mask):
    out = sim.masked_fill(~mask, -2.0).max(-1).values
    return torch.where(mask.any(-1), out, torch.zeros_like(out))


def _cat_stats(v, cat, valid_mask):
    """Within-(feed, category) shrinkage z-score, midpoint percentile, and dmax in FP32."""
    v = torch.where(valid_mask, v.float(), 0.0)
    active = valid_mask & (cat > 0)
    g = (cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & valid_mask[:, None, :] & valid_mask[:, :, None]
    gf = g.to(torch.float32)
    n_g = gf.sum(-1)

    w_f = valid_mask.to(torch.float32)
    n_f = w_f.sum(1, keepdim=True).clamp(min=1.0)
    mu_f = (v * w_f).sum(1, keepdim=True) / n_f
    var_f = (((v - mu_f) ** 2) * w_f).sum(1, keepdim=True) / n_f

    mu_g = (v[:, None, :] * gf).sum(-1) / n_g.clamp(min=1.0)
    ss_g = (((v[:, None, :] - mu_g[:, :, None]) ** 2) * gf).sum(-1)
    sigma_g = torch.sqrt((ss_g + 2.0 * var_f) / (n_g + 1.0).clamp(min=1.0) + 1e-6)
    cat_z = ((v - mu_g) / sigma_g) * active.to(torch.float32)

    with torch.no_grad():
        less = ((v[:, None, :] < v[:, :, None]) & g).sum(-1).to(torch.float32)
        eq = ((v[:, None, :] == v[:, :, None]) & g).sum(-1).to(torch.float32)
        cat_pct = torch.where(n_g > 1.0, (less + 0.5 * eq) / n_g.clamp(min=1.0), 0.5) * valid_mask.to(torch.float32)

    b, m = v.shape
    row_floor = v.amin(dim=-1, keepdim=True).unsqueeze(1) - 1.0
    eye = torch.eye(m, dtype=torch.bool, device=v.device).unsqueeze(0)
    g_safe = g | (eye & (~active[:, :, None]))
    mx_g = torch.where(g_safe, v[:, None, :].expand(b, m, m), row_floor).max(-1).values
    cat_dmax = torch.where(active, v - mx_g, 0.0)
    return cat_z, cat_pct, cat_dmax


class Model(nn.Module):
    def __init__(self, nf, common=False, recency=False, set_layer=False, score='mha', d=64, layers=1, heads=2, residual=False, match_heads=0, match_rank=16, feed_rel=False, dual_hm=False, cat_rel=False):
        super().__init__()
        self.nf = nf; self.common = common; self.match_heads = match_heads; self.feed_rel = feed_rel
        self.dual_hm = dual_hm; self.cat_rel = cat_rel
        self.recency = recency; self.set_layer_enabled = set_layer; self.score = score; self.residual = residual
        if residual and score != 'mha': raise ValueError('nn_residual requires nn_score=mha')
        self.category = nn.Embedding(257, 16, padding_idx=0)
        self.event = nn.Embedding(257, 8, padding_idx=0)
        self.source = nn.Embedding(257, 8, padding_idx=0)
        self.pos = nn.Embedding(H, 8)
        self.cp = nn.Sequential(nn.Linear(144, d), nn.ReLU())
        self.hp = nn.Sequential(nn.Linear(168, d), nn.ReLU())
        self.up = nn.Sequential(nn.Linear(128, d), nn.ReLU())
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.extra_attn = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in range(layers-1)])
        if residual:
            self.attn_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.hist_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.ff_norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
            self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 2*d), nn.ReLU(), nn.Linear(2*d, d)) for _ in range(layers)])
        if score == 'din_mlp': self.din = nn.Sequential(nn.Linear(4*d, d), nn.ReLU(), nn.Linear(d, 1))
        if set_layer: self.set_attn = nn.MultiheadAttention(d, heads if heads != 2 else 4, batch_first=True)
        extra = 3 * match_heads + (self.feed_rel_width() if feed_rel else 0)
        self.mlp = nn.Sequential(nn.Linear(5*d + 2*nf + (10 if common else 0) + (7 if recency else 0) + extra, 2*d), nn.ReLU(), nn.Linear(2*d, 1))

        if match_heads: self.match = MatchBlock(match_heads, match_rank)

    def forward(self, c, cat, x, mask, y, h, hc, ht, hs, hm, u):
        n_h = h.shape[1]
        q = self.cp(torch.cat([c, self.category(cat)], dim=-1))
        p = self.pos(torch.arange(n_h, device=h.device)).unsqueeze(0).expand(h.shape[0], -1, -1)
        hist = self.hp(torch.cat([h, self.category(hc), self.event(ht), self.source(hs), p], dim=-1))
        pool = (hist * hm.unsqueeze(-1)).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
        empty = ~hm.any(1)
        if n_h == 0:
            att = torch.zeros_like(q)
        else:
            # Avoid softmax over an entirely masked history; zero its output afterwards.
            safe = hm.clone(); safe[empty, 0] = True
            if self.residual:
                att = q
                for i, layer in enumerate([self.attn, *self.extra_attn]):
                    hn = self.hist_norm[i](hist)
                    delta, _ = layer(self.attn_norm[i](att), hn, hn, key_padding_mask=~safe, need_weights=False)
                    att = att + delta.masked_fill(empty[:, None, None], 0)
                    att = att + self.ff[i](self.ff_norm[i](att))
            elif self.score == 'din_mlp':
                weights = din_scores(self.din, q, hist)
                weights = torch.softmax(weights.masked_fill(~safe[:, None, :], -1e9), dim=-1)
                att = torch.bmm(weights, hist)
            else:
                att, _ = self.attn(q, hist, hist, key_padding_mask=~safe, need_weights=False)
            if not self.residual:
                for layer in self.extra_attn:
                    att, _ = layer(att, hist, hist, key_padding_mask=~safe, need_weights=False)
            att = att.masked_fill(empty[:, None, None], 0)
        if self.set_layer_enabled:
            sa, _ = self.set_attn(q, q, q, key_padding_mask=~mask, need_weights=False)
            q = q + .1 * sa
        user = self.up(u).unsqueeze(1).expand_as(q)
        pool = pool.unsqueeze(1).expand_as(q)
        inputs = [q, att, user, q*att, pool, x]
        if self.recency:
            if getattr(self, 'dual_hm', False):
                with torch.autocast(device_type=c.device.type, enabled=False):
                    emb_hm = hm & (h.detach().float().square().sum(-1) > 0)
                    empty_emb = ~emb_hm.any(1)
                    if n_h == 0:
                        zeros = c.new_zeros((c.shape[0], c.shape[1]), dtype=torch.float32)
                        ones = c.new_ones((c.shape[0], c.shape[1]), dtype=torch.float32)
                        inputs.append(torch.stack([zeros, zeros, zeros, ones, ones, ones, ones], -1))
                    else:
                        cs = nn.functional.normalize(c.float(), dim=-1)
                        hn_ = nn.functional.normalize(h.float().masked_fill(~emb_hm.unsqueeze(-1), 0.0), dim=-1)
                        sim = torch.bmm(cs, hn_.transpose(1, 2))
                        valid = emb_hm[:, None, :]
                        last1 = sim[:, :, 0].masked_fill(~valid[:, :, 0], 0.0)
                        v3 = valid[:, :, :3]
                        last3 = sim[:, :, :3].masked_fill(~v3, -1e4).max(-1).values
                        last3 = torch.where(v3.any(-1), last3, 0.0)
                        pos_r = torch.arange(n_h, device=h.device, dtype=torch.float32)
                        decay = torch.pow(sim.new_tensor(.9), pos_r) * valid.to(torch.float32)
                        avg = ((sim * decay).sum(-1) / decay.sum(-1).clamp(min=1e-12)).masked_fill(empty_emb[:, None], 0.0)
                        age = []
                        for tau in (.85, .90, .95):
                            hit = (sim > tau) & valid
                            first = torch.where(hit, pos_r, float(n_h)).min(-1).values / float(n_h)
                            age.append(first)
                        flag = empty_emb[:, None].expand_as(last1).to(sim.dtype)
                        inputs.append(torch.stack([last1, last3, avg, *age, flag], -1))
            else:
                cs = nn.functional.normalize(c, dim=-1); hn_ = nn.functional.normalize(h, dim=-1)
                sim = torch.bmm(cs, hn_.transpose(1, 2))
                valid = hm[:, None, :]
                last1 = sim[:, :, 0].masked_fill(~valid[:, :, 0], 0)
                last3 = sim[:, :, :3].masked_fill(~valid[:, :, :3], -torch.inf).max(-1).values
                last3 = torch.where(valid[:, :, :3].any(-1), last3, 0)
                decay = torch.pow(sim.new_tensor(.9), torch.arange(H, device=h.device)) * valid
                avg = (sim * decay).sum(-1) / decay.sum(-1).clamp(min=1e-12)
                age = []
                for tau in (.85, .90, .95):
                    hit = (sim > tau) & valid
                    first = torch.where(hit, torch.arange(H, device=h.device), H).min(-1).values / H
                    age.append(first.masked_fill(empty[:, None], 0))
                flag = empty[:, None].expand_as(last1).to(sim.dtype)
                inputs.append(torch.stack([last1, last3, avg, *age, flag], -1))
        match = None
        if self.match_heads:
            match = self.match(c, cat, h, hc, ht, hs, hm); inputs.append(match)
        if self.feed_rel:
            inputs.append(self.feed_rel_features(c, cat, x, mask, h, hm, u, match, hc=hc))
        return self.mlp(torch.cat(inputs, -1)).squeeze(-1)


    def feed_rel_width(self):
        return (10 if self.common else 0) + 6 + self.match_heads + (22 if getattr(self, 'cat_rel', False) else 0)

    def feed_rel_features(self, c, cat, x, mask, h, hm, u, match=None, hc=None):
        """nn_feed_rel: относительное положение кандидата внутри ленты, считается в forward — есть и на предобучении:
        z и средний ранг f1..f5 (общий блок), z/ранг max-cos к истории, z max-cos к 32 последним, z cos к пользователю,
        доля кандидатов ленты той же категории, log длины ленты, z признаков lse MatchBlock."""
        feats = []
        f_vals = []
        if self.common:
            base = 2 * self.nf
            for j in range(5):
                v = x[..., base + j].float(); ok = mask & (x[..., base + 5 + j] < .5)
                feats += [_feed_z(v, ok), _feed_pct(v, ok)]
                if getattr(self, 'cat_rel', False):
                    f_vals.append((v, ok))
        with torch.autocast(device_type=c.device.type, enabled=False):
            n_h = h.shape[1]
            dual = getattr(self, 'dual_hm', False)
            emb_hm = (hm & (h.detach().float().square().sum(-1) > 0)) if dual else hm
            if n_h == 0:
                mx = c.new_zeros((c.shape[0], c.shape[1]), dtype=torch.float32)
                mx32 = mx
            else:
                hn_in = h.float().masked_fill(~emb_hm.unsqueeze(-1), 0.0) if dual else h.float()
                sim = torch.bmm(nn.functional.normalize(c.float(), dim=-1), nn.functional.normalize(hn_in, dim=-1).transpose(1, 2))
                valid = emb_hm[:, None, :].expand_as(sim)
                pos = torch.arange(n_h, device=h.device)
                mx = _masked_max(sim, valid); mx32 = _masked_max(sim, valid & (pos < 32)[None, None, :])
            cu = nn.functional.cosine_similarity(c.float(), u.float()[:, None, :].expand_as(c), dim=-1)
            has_emb = mask & emb_hm.any(1)[:, None]
            has = mask & hm.any(1)[:, None]
            feats += [_feed_z(mx, has_emb), _feed_pct(mx, has_emb), _feed_z(mx32, has_emb), _feed_z(cu, mask)]
            n = mask.sum(1, keepdim=True).clamp(min=1).float()
            same = (cat[:, :, None] == cat[:, None, :]) & mask[:, None, :]
            feats.append(same.sum(-1).float() / n * mask)
            feats.append((torch.log1p(n) / math.log(301)).expand_as(mx) * mask)
            if match is not None:
                for k in range(self.match_heads): feats.append(_feed_z(match[..., k].float(), has))
            if getattr(self, 'cat_rel', False):
                if self.common:
                    cat_z_f = []; cat_dmax_f = []
                    for j, (v, ok) in enumerate(f_vals):
                        cz, _, cd = _cat_stats(v, cat, ok)
                        cat_z_f.append(cz)
                        if j in (0, 1, 3, 4):
                            cat_dmax_f.append(cd)
                    feats += cat_z_f + cat_dmax_f
                else:
                    zeros = torch.zeros_like(mx)
                    feats += [zeros] * 9
                for val, val_ok in ((mx, has_emb), (mx32, has_emb), (cu, mask)):
                    cz, cp, cd = _cat_stats(val, cat, val_ok)
                    feats += [cz, cp, cd]
                cat_active = mask & (cat > 0)
                g_cat = (cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] > 0) & mask[:, None, :] & mask[:, :, None]
                n_g_cat = g_cat.sum(-1).to(torch.float32)
                feats.append((torch.log1p(n_g_cat) / math.log(301)) * mask.to(torch.float32))
                n_cat_active = cat_active.sum(1, keepdim=True).to(torch.float32)
                p_cand = torch.where(cat_active, n_g_cat / n_cat_active.clamp(min=1.0), 1.0)
                raw_ent = (-(torch.where(cat_active, p_cand.log(), 0.0)).sum(1, keepdim=True)) / n_cat_active.clamp(min=1.0)
                ent_denom = torch.where(n_cat_active > 1.0, n_cat_active.clamp(min=1.0).log(), 1.0)
                feats.append((raw_ent / ent_denom).expand_as(mx) * mask.to(torch.float32))
                if hc is not None and n_h > 0:
                    cand_pos = cat_active
                    same_hist = (cat[:, :, None] == hc[:, None, :]) & cand_pos[:, :, None] & hm[:, None, :]
                    h_len = hm.sum(1, keepdim=True).clamp(min=1).to(torch.float32)
                    feats.append((same_hist.sum(-1).to(torch.float32) / h_len) * mask.to(torch.float32))
                    has_same = same_hist.any(-1)
                    pos_h = torch.arange(n_h, device=h.device, dtype=torch.float32)[None, None, :]
                    first_pos = torch.where(same_hist, pos_h, float(n_h)).min(-1).values
                    feats.append(torch.where(has_same, torch.exp(-0.1 * first_pos), 0.0) * mask.to(torch.float32))
                else:
                    zeros = torch.zeros_like(mx)
                    feats += [zeros, zeros]
        return torch.stack(feats, -1)


class TrainFile(FeedData):
    def __init__(self, path, cfg, feats, emb, pos_tower=False, cascade_margin=None, local_emb=True):
        columns = ['feed_id', 'item_id', 'item_id__embedding_idx', 'category_id',
                   'target', 'user_embedding', 'history__item_id__embedding_idx',
                   'history__category_id', 'history__event_type', 'history__event_source'] + [f'f{i}' for i in range(1, 6)]
        if pos_tower or cascade_margin is not None: columns.append('pos')
        raw = pl.read_parquet(path, columns=columns).filter(pl.col('target').list.sum() > 0)
        if cascade_margin is not None:
            raw = cascade_truncate(raw, int(cascade_margin))
        self.pos_tower = pos_tower
        if pos_tower: self.positions = raw['pos'].explode().to_numpy().astype(np.int64)
        self.raw = raw; self.feats = feats; self.common = True; self.emb = emb
        self.lens = raw['item_id'].list.len().to_numpy().astype(np.int64)
        self.offset = np.r_[0, np.cumsum(self.lens)]
        self.cidx = raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
        self.cat = raw['category_id'].explode().to_numpy().astype(np.int64)
        self.common_x = raw.select([pl.col(f'f{i}').explode() for i in range(1, 6)]).cast(pl.Float32).to_numpy()
        self.x = None
        self.frame = raw.select(pl.col('target').explode())
        if local_emb and isinstance(emb, np.memmap):
            self.localize_embeddings()

    def localize_embeddings(self):
        # Главный тормоз загрузчика — случайные чтения 9.7 ГБ memmap эмбеддингов train. Читаем один раз
        # только нужные этому файлу строки (по возрастанию — быстро), держим их в RAM и перенумеровываем.
        self._prep()
        both = np.concatenate([self.cidx, self.h_idx])
        uniq = np.unique(both[both >= 0])
        self.emb = np.asarray(self.emb[uniq]) if len(uniq) else np.zeros((0, 128), np.int8)
        self.cidx = np.where(self.cidx >= 0, np.searchsorted(uniq, self.cidx), -1)
        self.h_idx = np.where(self.h_idx >= 0, np.searchsorted(uniq, self.h_idx), -1)


def nn_options(r):
    return {k: r.get(k, v) for k, v in [('nn_seed', 42), ('nn_pos_tower', False), ('nn_recency', False), ('nn_set_layer', False), ('nn_score', 'mha'), ('nn_d', 64), ('nn_layers', 1), ('nn_heads', 2), ('nn_hist_len', 64), ('nn_cand_attn', False), ('nn_residual', False), ('nn_match_heads', 0), ('nn_match_rank', 16), ('nn_feed_rel', False)]}

