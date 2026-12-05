from __future__ import annotations

import copy
import gc
import math
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('POLARS_MAX_THREADS', '4')
import numpy as np
import polars as pl
import psutil
import torch
from torch import nn
from src import data, export, metric, recipe
from src.train_lgb import group_key, val_split, feature_list

torch.set_num_threads(1)
H = 64
WORKERS = 1
AMP = False
SCALER = None


class FeedData:
    def __init__(self, split, cfg, feats=None, common=False, tabular=True, *, raw=None, cache=None):
        root = Path(cfg['data_dir']) / split
        if raw is None:
            raw = pl.concat([pl.read_parquet(p, columns=['feed_id', 'item_id', 'item_id__embedding_idx',
                'history__item_id__embedding_idx', 'history__category_id', 'history__event_type',
                'history__event_source', 'user_embedding']) for p in data.part_files(root)], how='vertical_relaxed')
        assert raw['feed_id'].n_unique() == len(raw)
        raw = raw.sort('feed_id')
        if cache is None:
            cache = data.load_cached(split, cfg=cfg, version='v1')
        if feats is None:
            feats = feature_list(cache, {})
        self.feats = feats
        self.common = common
        # Reorder columns directly into the arrays used by the loader. A sorted
        # copy of the entire test cache would coexist with both input and output.
        order = cache.select(pl.arg_sort_by(['feed_id', 'cand_idx'])).to_series()
        frame_cols = [c for c in ('feed_id', 'item_id', 'user_id', 'cand_idx', 'target', 'f1') if c in cache.columns]
        self.frame = cache.select(frame_cols)[order]
        # Assert both keys and item identities, not just matching row counts.
        keys = raw.select('feed_id', 'item_id').with_columns(
            pl.int_ranges(0, pl.col('item_id').list.len()).alias('cand_idx')).explode(['item_id', 'cand_idx'])
        assert keys.select('feed_id', 'item_id', 'cand_idx').equals(self.frame.select('feed_id', 'item_id', 'cand_idx'))
        del keys
        if common:
            self.common_x = self._ordered_features(cache, order, [f'f{i}' for i in range(1, 6)])
        self.x = self._ordered_features(cache, order, feats) if tabular else None
        self.cat = cache['category_id'].gather(order).to_numpy().astype(np.int64)
        self.cidx = raw['item_id__embedding_idx'].explode().to_numpy().astype(np.int64)
        self.lens = raw['item_id'].list.len().to_numpy().astype(np.int64)
        self.offset = np.r_[0, np.cumsum(self.lens)]
        self.raw = raw
        # val/test: эмбеддинги своего split небольшие (0.3–0.6 ГБ) — целиком в RAM, без чтений с диска.
        self.emb = np.asarray(data.open_embeddings(root))
        assert self.offset[-1] == len(cache)

    @staticmethod
    def _ordered_features(cache, order, features):
        values = np.empty((len(cache), len(features)), dtype=np.float32, order='F')
        for index, name in enumerate(features):
            values[:, index] = cache[name].gather(order).cast(pl.Float32).to_numpy()
        return values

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

    def batch(self, ids, mean, std, *, candidate_width=None):
        # Векторная сборка батча: те же тензоры, что batch_slow (проверено сравнением), но без цикла по лентам.
        self._prep()
        ids = np.asarray(ids, dtype=np.int64)
        n = len(ids); lens = self.lens[ids]; f = len(self.feats)
        m = int(lens.max()) if candidate_width is None else candidate_width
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


class Model(nn.Module):
    def __init__(self, nf, common=False, recency=False, set_layer=False, score='mha', d=64, layers=1, heads=2, residual=False, match_heads=0, match_rank=16, feed_rel=False):
        super().__init__()
        self.nf = nf; self.common = common; self.match_heads = match_heads; self.feed_rel = feed_rel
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
        q = self.cp(torch.cat([c, self.category(cat)], dim=-1))
        positions = torch.arange(h.shape[1], device=h.device)
        p = self.pos(positions).unsqueeze(0).expand(h.shape[0], -1, -1)
        hist = self.hp(torch.cat([h, self.category(hc), self.event(ht), self.source(hs), p], dim=-1))
        pool = (hist * hm.unsqueeze(-1)).sum(1) / hm.sum(1, keepdim=True).clamp(min=1)
        # Avoid softmax over an entirely masked history; zero its output afterwards.
        safe = hm.clone(); empty = ~safe.any(1); safe[empty, 0] = True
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
            cs = nn.functional.normalize(c, dim=-1); hn_ = nn.functional.normalize(h, dim=-1)
            sim = torch.bmm(cs, hn_.transpose(1, 2))
            valid = hm[:, None, :]
            last1 = sim[:, :, 0].masked_fill(~valid[:, :, 0], 0)
            last3 = sim[:, :, :3].masked_fill(~valid[:, :, :3], -torch.inf).max(-1).values
            last3 = torch.where(valid[:, :, :3].any(-1), last3, 0)
            decay = torch.pow(sim.new_tensor(.9), positions) * valid
            avg = (sim * decay).sum(-1) / decay.sum(-1).clamp(min=1e-12)
            age = []
            for tau in (.85, .90, .95):
                hit = (sim > tau) & valid
                first = torch.where(hit, positions, H).min(-1).values / H
                age.append(first.masked_fill(empty[:, None], 0))
            flag = empty[:, None].expand_as(last1).to(sim.dtype)
            inputs.append(torch.stack([last1, last3, avg, *age, flag], -1))
        match = None
        if self.match_heads:
            match = self.match(c, cat, h, hc, ht, hs, hm); inputs.append(match)
        if self.feed_rel:
            inputs.append(self.feed_rel_features(c, cat, x, mask, h, hm, u, match))
        return self.mlp(torch.cat(inputs, -1)).squeeze(-1)


    def feed_rel_width(self):
        return (10 if self.common else 0) + 6 + self.match_heads

    def feed_rel_features(self, c, cat, x, mask, h, hm, u, match=None):
        """nn_feed_rel: относительное положение кандидата внутри ленты, считается в forward — есть и на предобучении:
        z и средний ранг f1..f5 (общий блок), z/ранг max-cos к истории, z max-cos к 32 последним, z cos к пользователю,
        доля кандидатов ленты той же категории, log длины ленты, z признаков lse MatchBlock."""
        feats = []
        if self.common:
            base = 2 * self.nf
            for j in range(5):
                v = x[..., base + j].float(); ok = mask & (x[..., base + 5 + j] < .5)
                feats += [_feed_z(v, ok), _feed_pct(v, ok)]
        with torch.autocast(device_type=c.device.type, enabled=False):
            sim = torch.bmm(nn.functional.normalize(c.float(), dim=-1), nn.functional.normalize(h.float(), dim=-1).transpose(1, 2))
            valid = hm[:, None, :].expand_as(sim)
            pos = torch.arange(h.shape[1], device=h.device)
            mx = _masked_max(sim, valid); mx32 = _masked_max(sim, valid & (pos < 32)[None, None, :])
            cu = nn.functional.cosine_similarity(c.float(), u.float()[:, None, :].expand_as(c), dim=-1)
            has = mask & hm.any(1)[:, None]
            feats += [_feed_z(mx, has), _feed_pct(mx, has), _feed_z(mx32, has), _feed_z(cu, mask)]
            n = mask.sum(1, keepdim=True).clamp(min=1).float()
            same = (cat[:, :, None] == cat[:, None, :]) & mask[:, None, :]
            feats.append(same.sum(-1).float() / n * mask)
            feats.append((torch.log1p(n) / math.log(301)).expand_as(mx) * mask)
            if match is not None:
                for k in range(self.match_heads): feats.append(_feed_z(match[..., k].float(), has))
        return torch.stack(feats, -1)


def make_model(nf, common, r):
    return Model(nf, common, r.get('nn_recency', False), r.get('nn_cand_attn', r.get('nn_set_layer', False)), r.get('nn_score', 'mha'), r.get('nn_d', 64), r.get('nn_layers', 1), r.get('nn_heads', 2), r.get('nn_residual', False), r.get('nn_match_heads', 0), r.get('nn_match_rank', 16), r.get('nn_feed_rel', False))



def trim_working_set():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        trim = ctypes.WinDLL('psapi', use_last_error=True).EmptyWorkingSet
        trim.argtypes = [wintypes.HANDLE]; trim.restype = wintypes.BOOL
        if not trim(wintypes.HANDLE(-1)): raise ctypes.WinError(ctypes.get_last_error())

def batches(ds, ids, mean, std, batch, device, stats=None):
    # Batch construction is deterministic: randomness is confined to the ordered
    # permutation in the training thread, so workers do not share an RNG.
    chunks = iter(ids[start:start+batch] for start in range(0, len(ids), batch))
    workers = stats['workers'] if stats is not None else WORKERS
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = []
        def submit():
            chunk = next(chunks, None)
            if chunk is not None:
                pending.append((chunk, pool.submit(ds.batch, chunk, mean, std)))
        for _ in range(workers): submit()
        count = 0
        while pending:
            if count % 8 == 0 and psutil.Process().memory_info().rss > 5.5 * 2**30:
                trim_working_set()
            count += 1
            current, future = pending.pop(0)
            start = time.perf_counter()
            args = future.result()
            if stats is not None:
                waited = time.perf_counter() - start
                stats['wait'] += waited; stats['file_wait'] += waited
            submit()
            if stats is not None and stats['verify'] < 20 and workers > 1 and os.environ.get('NN_VERIFY') == '1':
                reference = ds.batch(current, mean, std)
                assert all(torch.equal(a, b) for a, b in zip(args, reference)), 'prefetch batch mismatch'
                stats['reference'] = reference
            yield current, [t.to(device) for t in args]



def _din_core(q, k, w, b, w2, b2):
    # Linear(4d->d) on [q, k, q-k, q*k] == q@(W1+W3)^T + k@(W2-W3)^T + (q*k)@W4^T + b  (no B×M×H×4d concat)
    d = q.shape[-1]
    w1, w2_, w3, w4 = w[:, :d], w[:, d:2*d], w[:, 2*d:3*d], w[:, 3*d:]
    pre = (q @ (w1 + w3).T).unsqueeze(2) + (k @ (w2_ - w3).T).unsqueeze(1) + (q.unsqueeze(2) * k.unsqueeze(1)) @ w4.T + b
    return (torch.relu(pre) @ w2.T).squeeze(-1) + b2


def din_scores(mlp, q, k):
    """Memory-lean, mathematically identical version of mlp(cat([q,k,q-k,q*k])) for all (candidate, history) pairs;
    activations are recomputed in backward (checkpoint) instead of being stored."""
    w = (mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias)
    out = []
    for s in range(0, q.shape[1], DIN_CHUNK):  # chunk over candidates: peak B×chunk×H×d instead of B×M×H×d
        qc = q[:, s:s + DIN_CHUNK]
        if torch.is_grad_enabled() and DIN_CHECKPOINT:
            out.append(torch.utils.checkpoint.checkpoint(_din_core, qc, k, *w, use_reentrant=False))
        else:
            out.append(_din_core(qc, k, *w))
    return torch.cat(out, 1)


DIN_CHUNK = 32
# Пересчёт активаций DIN в backward ради экономии памяти (нужен на XPU 16 ГБ). На CUDA 3090 падает
# «dependency not found for ReluBackward0» — там выключаем (nn_din_checkpoint=false); математика та же.
DIN_CHECKPOINT = True


CAND_LISTS = ['item_id', 'item_id__embedding_idx', 'category_id', 'target', 'pos'] + [f'f{i}' for i in range(1, 6)]


def cascade_truncate(raw, margin):
    """Train feeds are logged on click: candidates far below the last click were probably never examined.
    Keep candidates with pos <= (pos of last positive) + margin; list order inside a feed is preserved."""
    other = [c for c in raw.columns if c not in CAND_LISTS]
    e = raw.select(CAND_LISTS).with_row_index('_r').explode(CAND_LISTS)
    e = e.filter(pl.col('pos') <= pl.col('pos').filter(pl.col('target') == 1).max().over('_r') + margin)
    g = e.group_by('_r', maintain_order=True).agg([pl.col(c) for c in CAND_LISTS])
    out = raw.select(other).with_row_index('_r').join(g, on='_r', how='inner', maintain_order='left').drop('_r')
    assert out.height == raw.height and (out['target'].list.sum() > 0).all()
    return out.select(raw.columns)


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


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        if not 0 < self.decay < 1: raise ValueError('EMA decay must be between 0 and 1')
        self.state = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            if value.is_floating_point(): self.state[key].lerp_(value.detach(), 1 - self.decay)
            else: self.state[key].copy_(value)



class WarmEMA:
    def __init__(self, model, decay, warmup):
        self.decay = decay; self.warmup = warmup; self.steps = 0; self.count = 0
        self.state = copy.deepcopy(model.state_dict())

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        if self.steps <= self.warmup: return
        self.count += 1
        # Equivalent to a zero-initialized EMA divided by 1-decay**count.
        weight = (1 - self.decay) / (1 - self.decay ** self.count)
        for key, value in model.state_dict().items():
            if value.is_floating_point(): self.state[key].lerp_(value.detach(), weight)
            else: self.state[key].copy_(value)


def average_states(states):
    result = copy.deepcopy(states[0])
    for key, value in result.items():
        if value.is_floating_point():
            value.zero_()
            for state in states: value.add_(state[key], alpha=1 / len(states))
        elif any(not torch.equal(value, state[key]) for state in states[1:]):
            raise ValueError(f'non-floating state differs: {key}')
    return result


def train_epoch(model, ds, ids, mean, std, batch, device, opt, stats=None, tower=None, ema=None, grad_clip=None):
    model.train()
    step_start = time.perf_counter()
    for _, args in batches(ds, ids, mean, std, batch, device, stats):
        def scored(batch_args):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if AMP and torch.cuda.is_bf16_supported() else torch.float16, enabled=AMP):
                scores = model(*batch_args[:11])
            scores = scores.float()
            if tower is not None:
                positions = batch_args[11]
                pb = torch.bucketize(positions, positions.new_tensor([1, 2, 3, 6, 11, 21, 41, 81, 151]), right=True)
                lengths = batch_args[3].sum(1)
                mb = torch.bucketize(lengths, lengths.new_tensor([21, 51, 101, 201]), right=True)
                scores = scores + tower[0](pb).squeeze(-1) + tower[1](mb).squeeze(-1)[:, None]
            return scores
        scores = scored(args)
        mask, y = args[3], args[4]; logits = scores.masked_fill(~mask, -1e9)
        denom = y.sum(1); has = denom > 0
        rankloss = (-(y * torch.log_softmax(logits, 1)).sum(1) / denom.clamp(min=1)).sum() / has.sum().clamp(min=1)
        bce = nn.functional.binary_cross_entropy_with_logits(scores[mask], y[mask])
        loss = rankloss + .3*bce
        if tower is not None: loss = loss + .01 * sum(p.square().sum() for p in tower.parameters())
        if stats is not None and stats.get('reference') is not None:
            with torch.no_grad():
                ref = [t.to(device) for t in stats.pop('reference')]
                rs = scored(ref); rm, ry = ref[3], ref[4]
                rd = ry.sum(1); rh = rd > 0
                rl = (-(ry * torch.log_softmax(rs.masked_fill(~rm, -1e9), 1)).sum(1) / rd.clamp(min=1)).sum() / rh.sum().clamp(min=1)
                rl = rl + .3*nn.functional.binary_cross_entropy_with_logits(rs[rm], ry[rm])
                if tower is not None: rl = rl + .01 * sum(p.square().sum() for p in tower.parameters())
                torch.testing.assert_close(loss.detach(), rl, rtol=1e-6, atol=1e-7)
                stats['verify'] += 1
                if stats['verify'] == 20: print('PREFETCH_VERIFY first_20_batches=identical losses=close_float32', flush=True)
        opt.zero_grad()
        if SCALER is not None:
            SCALER.scale(loss).backward()
            if grad_clip is not None:
                SCALER.unscale_(opt); nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], grad_clip)
            SCALER.step(opt); SCALER.update()
        else:
            loss.backward()
            if grad_clip is not None: nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']], grad_clip)
            opt.step()
        if ema is not None: ema.update(model)
        if stats is not None:
            if device.type == 'xpu': torch.xpu.synchronize()
            step_elapsed = time.perf_counter() - step_start
            stats['elapsed'] += step_elapsed; stats['file_elapsed'] += step_elapsed
            stats['steps'] += 1
            if stats['steps'] % 200 == 0:
                ratio = stats['wait'] / max(stats['elapsed'], 1e-9)
                print(f"LOADER_WAIT step={stats['steps']} fraction={ratio:.4f} workers={stats['workers']}", flush=True)
                if ratio > .20 and stats['workers'] == 1:
                    stats['next_workers'] = 2
                    print('LOADER_WAIT enabling 2 workers at next file', flush=True)
                stats['wait'] = stats['elapsed'] = 0.
            step_start = time.perf_counter()


def pretrain(r, cfg, feats, device, batch):
    files = data.part_files(Path(cfg['data_dir']) / 'train')
    count = r['nn_pretrain_files']; assert count <= len(files)
    selected = np.linspace(0, len(files)-1, count, dtype=int)
    seed = r.get('nn_seed', 42)
    torch.manual_seed(seed)
    model = make_model(len(feats), True, r).to(device)
    tower = None
    if r.get('nn_pos_tower', False):
        tower = nn.ModuleList([nn.Embedding(10, 1), nn.Embedding(5, 1)]).to(device)
        for p in tower.parameters(): nn.init.zeros_(p)
    params = list(model.parameters()) + (list(tower.parameters()) if tower is not None else [])
    opt = torch.optim.Adam(params, lr=float(r.get('nn_lr', .001)))
    ema = EMA(model, r['nn_ema']) if r.get('nn_ema_pretrain') and r.get('nn_ema', 0) else None
    emb = data.open_embeddings(Path(cfg['data_dir']) / 'train')
    if r.get('nn_emb_in_ram'):
        # Весь train (9.7 ГБ int8) — в RAM одним последовательным чтением; дальше никаких чтений с диска.
        t0 = time.time(); emb = np.array(emb); print(f'EMB_IN_RAM gb={emb.nbytes/2**30:.1f} seconds={time.time()-t0:.0f}', flush=True)
    mean = np.zeros(len(feats), np.float32); std = np.ones(len(feats), np.float32)
    rng = np.random.default_rng(seed); times = []
    stats = dict(workers=WORKERS, next_workers=WORKERS, steps=0, wait=0., elapsed=0., verify=0, file_wait=0., file_elapsed=0.)
    ckpt = Path(r['nn_pretrain_ckpt']); ckpt.parent.mkdir(parents=True, exist_ok=True)
    progress = ckpt.with_suffix(ckpt.suffix + '.progress')
    signature = dict(features=feats, files=selected.tolist(), epochs=r['nn_pretrain_epochs'],
                     options=nn_options(r), batch=batch, lr=float(r.get('nn_lr', .001)),
                     amp=AMP, device=device.type, data_dir=str(Path(cfg['data_dir']).resolve()))
    if ema is not None: signature['ema'] = ema.decay
    if r.get('nn_bucket'): signature['bucket'] = True
    if r.get('nn_grad_clip') is not None: signature['grad_clip'] = r['nn_grad_clip']
    if r.get('nn_cascade_margin') is not None: signature['cascade_margin'] = r['nn_cascade_margin']
    start_epoch = start_file = 0
    if r.get('nn_resume') and progress.exists():
        saved = torch.load(progress, map_location=device, weights_only=False)
        saved['signature']['options'].setdefault('nn_residual', False)
        if saved['signature'] != signature: raise ValueError('resume checkpoint does not match recipe')
        model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer'])
        if ema is not None: ema.state = saved['ema']
        if tower is not None: tower.load_state_dict(saved['tower'])
        if SCALER is not None: SCALER.load_state_dict(saved['scaler'])
        rng.bit_generator.state = saved['rng']; torch.set_rng_state(saved['torch_rng'].cpu())
        if device.type == 'cuda': torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        if device.type == 'xpu': torch.xpu.set_rng_state_all([x.cpu() for x in saved['xpu_rng']])
        start_epoch, start_file = saved['epoch'], saved['file']; times = saved['times']
        stats.update(saved['stats']); stats.setdefault('file_wait', 0.); stats.setdefault('file_elapsed', 0.)
        print(f'resuming epoch={start_epoch+1} file={start_file+1}', flush=True)
    def save_progress(epoch, number):
        state = dict(signature=signature, model=model.state_dict(), optimizer=opt.state_dict(),
                     ema=ema.state if ema is not None else None,
                     tower=tower.state_dict() if tower is not None else None,
                     scaler=SCALER.state_dict() if SCALER is not None else None,
                     rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                     xpu_rng=torch.xpu.get_rng_state_all() if device.type == 'xpu' else None,
                     epoch=epoch, file=number, times=times, stats=stats)
        fd, tmp = tempfile.mkstemp(prefix=progress.name, suffix='.tmp', dir=progress.parent); os.close(fd)
        try:
            torch.save(state, tmp); os.replace(tmp, progress)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
    every = int(r.get('nn_checkpoint_every', 1))
    if every < 1: raise ValueError('nn_checkpoint_every must be positive')
    # Следующий файл (parquet + его строки эмбеддингов) готовится в фоне, пока учится текущий.
    plan = [(epoch, number, ix) for epoch in range(start_epoch, r['nn_pretrain_epochs'])
            for number, ix in enumerate(selected) if not (epoch == start_epoch and number < start_file)]
    def load(ix):
        return TrainFile(files[ix], cfg, feats, emb, tower is not None, r.get('nn_cascade_margin'))
    prefetch = ThreadPoolExecutor(max_workers=1)
    upcoming = prefetch.submit(load, plan[0][2]) if plan else None
    for step, (epoch, number, ix) in enumerate(plan):
        if True:
            trim_working_set()
            start = time.time(); stats['file_wait'] = stats['file_elapsed'] = 0.
            ds = upcoming.result()
            print(f'FILE_READY wait={time.time()-start:.1f}', flush=True)
            upcoming = prefetch.submit(load, plan[step + 1][2]) if step + 1 < len(plan) else None
            stats['workers'] = stats['next_workers']
            order = rng.permutation(len(ds.lens))
            if r.get('nn_bucket', False):
                order = order[np.argsort(ds.lens[order], kind='stable')]
                chunks = [order[i:i+batch] for i in range(0, len(order), batch)]
                tail = chunks.pop() if len(chunks[-1]) < batch else None
                chunks = [chunks[i] for i in rng.permutation(len(chunks))]
                if tail is not None: chunks.append(tail)
                order = np.concatenate(chunks)
            slots = sum(len(order[i:i+batch]) * int(ds.lens[order[i:i+batch]].max()) for i in range(0, len(order), batch))
            print(f'PADDING real_fraction={ds.lens[order].sum()/slots:.6f}', flush=True)
            train_epoch(model, ds, order, mean, std, batch, device, opt, stats, tower, ema, r.get('nn_grad_clip'))
            if device.type == 'xpu': torch.xpu.synchronize()
            elapsed = time.time()-start; times.append(elapsed)
            print(f"LOADER_WAIT file={number+1} fraction={stats['file_wait']/max(stats['file_elapsed'], 1e-9):.4f}", flush=True)
            print(f'pretrain epoch={epoch+1} file={number+1}/{count} source={ix} feeds={len(ds.lens)} seconds={elapsed:.1f} peak_rss_gb={getattr(psutil.Process().memory_info(), "peak_wset", psutil.Process().memory_info().rss)/2**30:.2f}', flush=True)
            del ds
            gc.collect()
            if device.type == 'xpu': torch.xpu.empty_cache()
            next_epoch, next_file = (epoch + 1, 0) if number + 1 == count else (epoch, number + 1)
            deadline = float(os.environ.get('NN_STOP_AT', 'inf'))
            stopping = time.time() >= deadline
            if r.get('nn_resume') and ((number + 1) % every == 0 or next_file == 0 or stopping):
                save_progress(next_epoch, next_file)
            if stopping:
                if not r.get('nn_resume'): raise RuntimeError('deadline requires nn_resume')
                print('Stopped at file boundary; checkpoint saved', flush=True)
                raise SystemExit(75)
    if ema is not None: model.load_state_dict(ema.state)
    ckpt = Path(r['nn_pretrain_ckpt']); ckpt.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=ckpt.stem + '.', suffix='.tmp', dir=ckpt.parent)
    os.close(fd)
    try:
        torch.save({'state_dict': model.cpu().state_dict(), 'features': feats, 'files': selected.tolist(), 'file_seconds': times, 'epochs': r['nn_pretrain_epochs'], 'nn_options': nn_options(r)}, tmp)
        os.link(tmp, ckpt)  # Atomic, and never replaces a checkpoint created by another run.
    finally:
        os.unlink(tmp)
    if progress.exists(): progress.unlink()
    print(f'pretrain checkpoint={ckpt} seconds_per_file={np.mean(times):.1f}', flush=True)
    return ckpt


def nn_options(r):
    return {k: r.get(k, v) for k, v in [('nn_seed', 42), ('nn_pos_tower', False), ('nn_recency', False), ('nn_set_layer', False), ('nn_score', 'mha'), ('nn_d', 64), ('nn_layers', 1), ('nn_heads', 2), ('nn_hist_len', 64), ('nn_cand_attn', False), ('nn_residual', False), ('nn_match_heads', 0), ('nn_match_rank', 16), ('nn_feed_rel', False)]}

def predict(model, ds, ids, mean, std, batch, device):
    model.eval(); out = np.empty(int(ds.lens[ids].sum()), np.float32); at = 0
    with torch.no_grad():
        for ii, args in batches(ds, ids, mean, std, batch, device):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if AMP and torch.cuda.is_bf16_supported() else torch.float16, enabled=AMP):
                s = model(*args).float().cpu().numpy()
            for j, i in enumerate(ii):
                n = ds.lens[i]; out[at:at+n] = s[j, :n]; at += n
    return out


def row_indices(ds, ids):
    return np.concatenate([np.arange(ds.offset[i], ds.offset[i+1]) for i in ids])


def run(path):
    global H, WORKERS, AMP, SCALER, DIN_CHECKPOINT
    t0 = time.time(); r = recipe.load(path)
    H = r.get('nn_hist_len', 64); WORKERS = r.get('nn_workers', 1); DIN_CHECKPOINT = r.get('nn_din_checkpoint', True)
    requested = r.get('nn_device', 'xpu' if torch.xpu.is_available() else 'cpu')
    if requested == 'auto': requested = 'cuda' if torch.cuda.is_available() else ('xpu' if torch.xpu.is_available() else 'cpu')
    device = torch.device(requested)
    if device.type == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    AMP = device.type == 'cuda' and r.get('nn_amp', False)
    SCALER = torch.amp.GradScaler('cuda', enabled=True) if AMP and not torch.cuda.is_bf16_supported() else None
    if device.type == 'cuda': torch.backends.cuda.matmul.allow_tf32 = True
    if device.type == 'xpu' and not torch.xpu.is_available():
        raise RuntimeError('nn_device=xpu requested but XPU is unavailable')
    print(f'device={device}', flush=True)
    assert r['train_on'] == 'val_kfold' and r.get('feature_version') == 'v1'
    assert not r['addons'] and r.get('export_test', True) and r.get('tiebreak', 'f1') == 'f1'
    folds = int(r.get('nn_folds', 5)); assert 2 <= folds <= 5
    epochs = int(r.get('nn_epochs', 5)); batch = int(r.get('nn_batch_size', 32))
    cfg = data.load_cfg(); out = Path('runs') / r['id']; out.mkdir(parents=True, exist_ok=True)
    common = bool(r.get('nn_pretrain_files'))
    if common:
        sample = data.load_cached('val', n_files=1, cfg=cfg, version='v1')
        feats = feature_list(sample, {}); del sample
        ckpt = Path(r.get('nn_finetune_only', r['nn_pretrain_ckpt']))
        if r.get('nn_finetune_only') and not ckpt.exists(): raise FileNotFoundError(ckpt)
        if not ckpt.exists(): ckpt = pretrain(r, cfg, feats, device, batch)
        else: print(f'pretrain reuse checkpoint={ckpt}', flush=True)
        saved = torch.load(ckpt, map_location='cpu', weights_only=True)
        expected = np.linspace(0, len(data.part_files(Path(cfg['data_dir']) / 'train'))-1, r['nn_pretrain_files'], dtype=int).tolist()
        if saved['features'] != feats or saved['files'] != expected or (saved.get('epochs') is not None and saved['epochs'] != r['nn_pretrain_epochs']):
            raise ValueError('pretrain checkpoint does not match recipe')
        check_options = nn_options(r)
        if r.get('nn_finetune_only'):
            check_options['nn_seed'] = saved.get('nn_options', {}).get('nn_seed', 42)
        if {**nn_options({}), **saved.get('nn_options', {})} != check_options:
            raise ValueError('pretrain checkpoint NN options do not match recipe')
        prestate = saved['state_dict']
    else:
        prestate = None
    tabular = r.get('nn_tabular', True)
    val = FeedData('val', cfg, common=common, tabular=tabular); frame = val_split(val.frame)
    if common: assert val.feats == feats
    groups = frame.select(group_key(frame)).to_series().to_numpy()
    # Split candidate rows, as train_lgb does; all rows of a feed share its group.
    from sklearn.model_selection import GroupKFold
    splits = GroupKFold(folds).split(np.zeros(len(frame)), groups=groups)
    feed_index = np.repeat(np.arange(len(val.lens)), val.lens)
    soup = int(r.get('nn_soup', 1)); decay = float(r.get('nn_ema', 0))
    if r.get('nn_input_clip') is not None and float(r['nn_input_clip']) <= 0: raise ValueError('nn_input_clip must be positive')
    if r.get('nn_grad_clip') is not None and float(r['nn_grad_clip']) <= 0: raise ValueError('nn_grad_clip must be positive')
    horizon = r.get('nn_ema_horizon')
    if horizon is not None and (not 0 < float(horizon) <= 1 or decay): raise ValueError('invalid nn_ema_horizon or conflicting nn_ema')
    if soup < 1 or not 0 <= decay < 1: raise ValueError('invalid nn_soup or nn_ema')
    if soup > 1 and prestate is None: raise ValueError('nn_soup requires a shared pretrained checkpoint')
    oof = np.empty(len(frame), np.float32); ens_oof = np.empty(len(frame), np.float32) if soup > 1 else None
    models = []; ensemble_models = []; epoch_times = []
    for fold, (tr, te) in enumerate(splits):
        trfeeds = np.unique(feed_index[tr]); tefeeds = np.unique(feed_index[te])
        feed_frame = frame[val.offset[trfeeds]]
        inner = feed_frame.select(group_key(feed_frame).hash(seed=fold) % 10 == 0).to_series().to_numpy()
        fitids, esids = trfeeds[~inner], trfeeds[inner]
        frac = float(r.get('nn_ft_frac', 1.0))
        if frac < 1:  # learning-curve probe: keep a random share of fine-tune feeds (ES/eval feeds untouched)
            keep = np.random.default_rng(1000 + fold).choice(len(fitids), max(1, int(round(frac * len(fitids)))), replace=False)
            fitids = np.sort(fitids[keep])
            print(f'fold {fold+1} nn_ft_frac={frac} fit_feeds={len(fitids)}', flush=True)
        assert len(fitids) and len(esids)
        fitrows = row_indices(val, fitids); trainx = val.x[fitrows].astype(np.float64) if tabular else np.zeros((1, len(val.feats)), np.float64)
        trainx[~np.isfinite(trainx)] = np.nan
        log_mask = np.zeros(trainx.shape[1], dtype=bool)
        if r.get('nn_input_log', False):
            raw_std = np.nanstd(trainx, axis=0)
            log_mask = np.nanmax(np.abs(trainx), axis=0) > 20 * raw_std
            trainx[:, log_mask] = np.sign(trainx[:, log_mask]) * np.log1p(np.abs(trainx[:, log_mask]))
        mean = np.nanmean(trainx, axis=0); std = np.nanstd(trainx, axis=0)
        mean = np.nan_to_num(mean, nan=0, posinf=0, neginf=0).astype(np.float32)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1).astype(np.float32)
        del trainx, fitrows
        if r.get('nn_input_log', False) or r.get('nn_input_clip') is not None:
            mean = (mean, log_mask, r.get('nn_input_clip'))
        seed = r.get('nn_finetune_seed', r.get('nn_seed', 42))
        states = []; members = []
        rows = row_indices(val, tefeeds); esrows = row_indices(val, esids)
        for member in range(soup):
            member_seed = seed if member == 0 else seed + member
            fold_seed = fold if member_seed == 42 else member_seed * 100 + fold
            torch.manual_seed(fold_seed); rng = np.random.default_rng(fold_seed)
            model = make_model(len(val.feats), common, r).to(device)
            if prestate is not None: model.load_state_dict(prestate)
            opt = torch.optim.Adam(model.parameters(), lr=float(r.get('nn_finetune_lr', 0.0003) if common else r.get('nn_lr', 0.001)))
            total_steps = epochs * ((len(fitids) + batch - 1) // batch)
            if decay and 1 / (1-decay) > total_steps: print(f'WARNING nn_ema horizon exceeds training steps: {1/(1-decay):.1f} > {total_steps}', flush=True)
            if horizon is not None:
                if float(horizon) * total_steps < 1: raise ValueError('nn_ema_horizon is shorter than one step')
                ema_decay = 1 - 1 / (float(horizon) * total_steps)
                ema = WarmEMA(model, ema_decay, int(.1 * total_steps))
                print(f'EMA steps={total_steps} warmup={ema.warmup} decay={ema_decay:.8f}', flush=True)
            else: ema = EMA(model, decay) if decay else None
            best = -1.; beststate = None; stale = 0
            for epoch in range(epochs):
                start = time.time(); model.train()
                order = rng.permutation(fitids)
                train_epoch(model, val, order, mean, std, batch, device, opt, ema=ema, grad_clip=r.get('nn_grad_clip'))
                if ema is not None:
                    rawstate = copy.deepcopy(model.state_dict()); model.load_state_dict(ema.state)
                p = predict(model, val, esids, mean, std, batch, device)
                _, ndcg = metric.ndcg_per_feed(frame['feed_id'].to_numpy()[esrows], frame['target'].to_numpy()[esrows], p)
                score = float(ndcg.mean()); elapsed = time.time()-start; epoch_times.append(elapsed)
                print(f'fold {fold+1} member {member+1} epoch {epoch+1} seconds={elapsed:.1f} inner_ndcg={score:.6f}', flush=True)
                if score > best:
                    best = score; beststate = copy.deepcopy(model.state_dict()); stale = 0
                else: stale += 1
                if ema is not None: model.load_state_dict(rawstate)
                if stale >= int(r.get('nn_patience', 2)): break
            model.load_state_dict(beststate)
            states.append(beststate); members.append(model)
        if soup > 1:
            ens_oof[rows] = np.mean([predict(m, val, tefeeds, mean, std, batch, device) for m in members], axis=0)
            model = make_model(len(val.feats), common, r).to(device)
            model.load_state_dict(average_states(states))
            ensemble_models.append((members, mean, std))
        oof[rows] = predict(model, val, tefeeds, mean, std, batch, device)
        models.append((model, mean, std))
        torch.save(dict(state_dict=model.cpu().state_dict(),mean=mean,std=std,features=val.feats,fold=fold), out/f'fold_{fold}.pt')
        model.to(device)
    frame = frame.with_columns(pl.Series('score', oof)); ev = frame.filter(~pl.col('_es'))
    fids, per = metric.ndcg_per_feed(ev['feed_id'].to_numpy(), ev['target'].to_numpy(), ev['score'].to_numpy())
    result = dict(device=str(device), id=r['id'], val_eval_ndcg=float(per.mean()), n_eval_feeds=len(fids), val_full_ndcg=metric.ndcg_frame(frame), features=val.feats, n_features=len(val.feats), epoch_seconds=epoch_times)
    frame.select('feed_id','item_id','score','target','_es').write_parquet(out/'val_pred.parquet')
    np.save(out/'per_feed.npy', np.stack([fids, per]))
    if r.get('control'):
        cp = Path('runs')/r['control']/'per_feed.npy'
        if cp.exists():
            cf, cv = np.load(cp); lookup = dict(zip(cf.astype(np.int64), cv)); matched = np.array([int(f) in lookup for f in fids])
            result['vs_control'] = metric.paired_bootstrap(per[matched], np.array([lookup[int(f)] for f in fids[matched]]))
    if soup > 1:
        ef = frame.with_columns(pl.Series('score', ens_oof)); eev = ef.filter(~pl.col('_es'))
        efids, eper = metric.ndcg_per_feed(eev['feed_id'].to_numpy(), eev['target'].to_numpy(), eev['score'].to_numpy())
        er = dict(val_eval_ndcg=float(eper.mean()), val_full_ndcg=metric.ndcg_frame(ef))
        if r.get('control') and cp.exists():
            matched = np.array([int(f) in lookup for f in efids])
            er['vs_control'] = metric.paired_bootstrap(eper[matched], np.array([lookup[int(f)] for f in efids[matched]]))
        result['prediction_ensemble'] = er
        ef.select('feed_id','item_id','score','target','_es').write_parquet(out/'val_pred_ensemble.parquet')
        np.save(out/'per_feed_ensemble.npy', np.stack([efids, eper]))
    feats = val.feats; del val, frame
    test = FeedData('test', cfg, feats, common=common, tabular=tabular); ids = np.arange(len(test.lens)); pred = np.zeros(len(test.frame), np.float32)
    for model, mean, std in models: pred += predict(model, test, ids, mean, std, batch, device) / len(models)
    tf = test.frame.with_columns(pl.Series('score', pred)); tf.select('feed_id','item_id','score','f1').write_parquet(out/'test_pred.parquet')
    if soup > 1:
        epred = np.zeros(len(test.frame), np.float32)
        for members, mean, std in ensemble_models:
            for member in members: epred += predict(member, test, ids, mean, std, batch, device) / (len(ensemble_models) * soup)
        etf = test.frame.with_columns(pl.Series('score', epred))
        etf.select('feed_id','item_id','score','f1').write_parquet(out/'test_pred_ensemble.parquet')
        esub = Path('submissions') / f"{r['id']}_ensemble.parquet"
        result['prediction_ensemble']['submission_sha256'] = export.write_submission(etf, esub, cfg['sample_submission'], tiebreak='f1')
        result['prediction_ensemble']['submission'] = str(esub).replace('\\', '/')
    sub = Path('submissions') / f"{r['id']}.parquet"
    result['submission_sha256'] = None
    result['submission'] = str(sub).replace('\\', '/')
    result['minutes'] = round((time.time()-t0)/60, 2)
    mem = psutil.Process().memory_info(); result['peak_rss_gb'] = round(getattr(mem, 'peak_wset', mem.rss)/2**30, 2)
    (out/'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['a2_normalization','features']}), flush=True)


if __name__ == '__main__':
    run(sys.argv[-1])
