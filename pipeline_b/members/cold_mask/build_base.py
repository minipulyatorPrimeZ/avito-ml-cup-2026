"""Базовая таблица кандидатов val/test: ключи, пользователь, день, split, label, cand_tr, cold, категория, h-группа, M, cold_frac.
Выход: artifacts/bank_work/base_{val,test}.parquet (сортировка feed_id, item_id).
h_grp (прокси, в данных поля «h-группа» нет): 0 — категория кандидата не встречается в истории пользователя,
1 — встречается, но не самая частая, 2 — самая частая категория истории (при ничьей любая из лидеров)."""
import glob, os, sys
import numpy as np, polars as pl
from pathlib import Path
COMP = Path(os.environ.get('AVITO_DATA', 'data'))
_FEATS = Path(os.environ.get('AVITO_FEATS', 'feats'))
W = Path(r'artifacts/bank_work'); W.mkdir(parents=True, exist_ok=True)
cand = pl.read_parquet(Path(os.environ.get('AVITO_CACHE', 'cache')) / 'stats' / 'item_cand.parquet', columns=['item_id', 'cand_tr'])
man = pl.read_parquet(_FEATS / 'release' / 'split_manifest_val_a2.parquet', columns=['feed_id', 'date_msk'])
lv = (pl.read_parquet(_FEATS / 'probe21' / 'lastval.parquet', columns=['feed_id', 'LASTVAL', '_es'])
      .group_by('feed_id').agg(pl.col('LASTVAL').first(), pl.col('_es').first()))
tr_users = pl.concat([pl.read_parquet(f, columns=['user_id']) for f in sorted(glob.glob(str(COMP / 'train/impressions/*.parquet')))])['user_id'].unique()
print('train users', len(tr_users), flush=True)

def build(split):
    cols = ['feed_id', 'timestamp', 'user_id', 'item_id', 'category_id', 'history__category_id'] + (['target'] if split == 'val' else [])
    out = []
    for f in sorted(glob.glob(str(COMP / split / 'impressions/*.parquet'))):
        d = pl.read_parquet(f, columns=cols)
        hc = (d.select('feed_id', pl.col('history__category_id').alias('hc')).explode('hc').drop_nulls()
              .group_by('feed_id', 'hc').len())
        top = hc.sort('len', descending=True).group_by('feed_id').agg(pl.col('hc').first().alias('top_hc'))
        d = d.drop('history__category_id').explode([c for c in d.columns if c not in ('feed_id', 'timestamp', 'user_id', 'history__category_id')])
        d = (d.with_columns(pl.col('category_id').cast(pl.Int16))
             .join(hc.rename({'hc': 'category_id'}).with_columns(pl.col('category_id').cast(pl.Int16)).select('feed_id', 'category_id', pl.lit(1).alias('inh')), on=['feed_id', 'category_id'], how='left')
             .join(top.with_columns(pl.col('top_hc').cast(pl.Int16)), on='feed_id', how='left')
             .with_columns(pl.when(pl.col('inh').is_null()).then(0).when(pl.col('category_id') == pl.col('top_hc')).then(2).otherwise(1).cast(pl.Int8).alias('h_grp'))
             .drop('inh', 'top_hc'))
        out.append(d)
    b = pl.concat(out).rename({'target': 'label'} if split == 'val' else {})
    b = (b.with_columns(pl.col('feed_id').cast(pl.Int32), pl.col('item_id').cast(pl.Int32))
         .join(cand, on='item_id', how='left').with_columns(pl.col('cand_tr').fill_null(0).cast(pl.Int64))
         .with_columns((pl.col('cand_tr') == 0).alias('cold'), pl.len().over('feed_id').alias('n_cand'))
         .with_columns(pl.col('cold').mean().over('feed_id').alias('cold_frac'),
                       pl.col('user_id').is_in(tr_users.implode()).alias('user_in_train'))
         .sort('feed_id', 'item_id'))
    if split == 'val':
        b = (b.join(man.with_columns(pl.col('feed_id').cast(pl.Int32)), on='feed_id', how='left')
             .join(lv.with_columns(pl.col('feed_id').cast(pl.Int32)), on='feed_id', how='left')
             .with_columns(pl.when(pl.col('LASTVAL') & ~pl.col('_es')).then(pl.lit('EVAL')).when(pl.col('LASTVAL') & pl.col('_es')).then(pl.lit('ES')).otherwise(pl.lit('OTHER')).alias('split'),
                           pl.col('date_msk').alias('day'))
             .drop('LASTVAL', '_es', 'date_msk'))
    else:
        b = b.with_columns(pl.lit('TEST').alias('split'),
                           pl.from_epoch('timestamp', time_unit='s').dt.offset_by('3h').dt.date().alias('day'))
    b = b.rename({'category_id': 'cat'})
    b.write_parquet(W / f'base_{split}.parquet')
    print(split, b.shape, b['feed_id'].n_unique(), flush=True)
    if split == 'val':
        print(b.group_by('split').agg(pl.col('feed_id').n_unique()), flush=True)

for s in ('val', 'test'):
    build(s)
