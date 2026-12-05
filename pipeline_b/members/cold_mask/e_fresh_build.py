"""Build E with the 'fresh' gate on test: route feed iff share of (cold & not seen on any strictly earlier val/test day) >= 0.5.
Label-free, causal in time. Bases: S989 (current best public E_S989 d14143c4) and #8 (E 12f77d58). Dose m40 unchanged.
Step 0: reconstruct E_S989 (abs gate) and check equality with the submitted file before touching the gate."""
import sys, os, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import polars as pl
from scipy.stats import spearmanr
from bank_lib import Base, sha256
from e_cold_build_lib import wzp, load

T = {'8': r'artifacts/subs/FD_cand8_p2b_cap50_mf75_s981out_20_40_2831d51d.parquet',
     'S989': r'artifacts/subs/FD_me16dedup_S989_wzrp_sym_tr_a16_4aeadd35.parquet'}
M_T = r'artifacts/subs/FD_H3_D7w100_e7f394c0.parquet'
REF = {'8': r'artifacts/subs/FD_E_cold50_m40_12f77d58.parquet', 'S989': r'artifacts/subs/FD_E_cold50_m40_S989_d14143c4.parquet'}
W = 0.4
B = Base('test'); st, ct = B.start, B.counts; fi = np.repeat(np.arange(len(st)), ct)
bv = pl.read_parquet(r'artifacts/bank_work/base_val.parquet', columns=['item_id', 'day'])
bt = pl.read_parquet(r'artifacts/bank_work/base_test.parquet', columns=['feed_id', 'item_id', 'cold', 'cold_frac', 'day'])
kb = (bt['feed_id'].to_numpy().astype(np.int64) << 32) | bt['item_id'].to_numpy().astype(np.int64)
assert np.array_equal(kb, B.key)
first = pl.concat([bv, bt.select('item_id', 'day')]).group_by('item_id').agg(pl.col('day').min().alias('fd'))
j = bt.join(first, on='item_id', how='left', maintain_order='left')
seen = (j['fd'] < j['day']).to_numpy()
fresh = (bt['cold'].to_numpy() & ~seen).astype(float)
hi_abs = bt['cold_frac'].to_numpy()[st] >= 0.5
hi_fr = (np.add.reduceat(fresh, st) / ct) >= 0.5
day = bt['day'].to_numpy().astype('datetime64[D]')[st]
pub = np.isin(day, np.array(['2026-09-26', '2026-09-27'], dtype='datetime64[D]'))
M = load(B, M_T)
rep = {'routed_public_abs': float(hi_abs[pub].mean()), 'routed_public_fresh': float(hi_fr[pub].mean()),
       'routed_all_abs': float(hi_abs.mean()), 'routed_all_fresh': float(hi_fr.mean()),
       'fresh_subset_of_abs': bool((~hi_fr | hi_abs).all())}
print(json.dumps(rep))
top = lambda v: st + np.array([np.argmax(v[a:a + c]) for a, c in zip(st, ct)])
for base in ('S989', '8'):
    vb = load(B, T[base]); Wb = wzp(vb, st, ct)
    E_abs = np.where(hi_abs[fi], (1 - W) * Wb + W * M, Wb)
    ref = load(B, REF[base])
    eq = float(np.max(np.abs(ref - E_abs)))
    sp = np.nanmedian([spearmanr(ref[a:a + c], E_abs[a:a + c])[0] for a, c in zip(st[:3000], ct[:3000]) if c > 1])
    print(base, 'reconstruct max|diff|', eq, 'median spearman (3000 feeds)', sp, flush=True)
    assert eq < 1e-4 or sp > 0.99999, 'reconstruction mismatch'
    E_fr = np.where(hi_fr[fi], (1 - W) * Wb + W * M, Wb)
    t_abs, t_fr = top(E_abs), top(E_fr)
    g = {'top1_changed_vs_Eabs': int((t_abs != t_fr).sum()), 'top1_changed_vs_Eabs_public': int(((t_abs != t_fr) & pub).sum()),
         'feeds_reverted_public': int((hi_abs & ~hi_fr & pub).sum()), 'feeds_newly_routed': int((hi_fr & ~hi_abs).sum())}
    t8 = pl.read_parquet(REF[base]).select('feed_id', 'item_id')
    k8 = (t8['feed_id'].to_numpy().astype(np.int64) << 32) | t8['item_id'].to_numpy().astype(np.int64)
    pos = np.searchsorted(B.key, k8); assert np.array_equal(B.key[pos], k8)
    out = t8.with_columns(pl.Series('score', E_fr[pos].astype(np.float32)))
    assert out.height == 2_904_806 and out['feed_id'].n_unique() == 28_595
    assert out.select(pl.struct('feed_id', 'item_id').is_duplicated().any()).item() is False
    assert np.isfinite(out['score'].to_numpy()).all()
    tag = 'S989_' if base == 'S989' else ''
    tmp = rf'artifacts/subs/FD_Efresh_cold50_m40_{tag}tmp.parquet'; out.write_parquet(tmp)
    fin = rf'artifacts/subs/FD_Efresh_cold50_m40_{tag}{sha256(tmp)[:8]}.parquet'; os.replace(tmp, fin)
    open(fin + '.sha256', 'w').write(f'{sha256(fin)}  {os.path.basename(fin)}\n')
    g['file'] = fin; g['sha256'] = sha256(fin); rep[base] = g
    print(base, json.dumps(g), flush=True)
json.dump(rep, open(r'out/e_fresh_build.json', 'w'), indent=1)
print('done')
