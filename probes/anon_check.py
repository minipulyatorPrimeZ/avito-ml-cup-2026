"""05.12: осталось ли что-то от утечки «более поздняя лента того же человека раскрывает клик».
Оценивается последняя лента каждого user_id. Считаем: сколько лент test у анонимов (user_id 0), сколько пользователей с > 1 лентой,
и (для анонимов) есть ли более поздние ленты с почти тем же эмбеддингом пользователя — признак того же человека."""
import glob
import numpy as np
import pyarrow.parquet as pq

for split in ("val", "test"):
    t = pq.read_table(sorted(glob.glob(rf"D:\avitoTech\competition\competition\{split}\impressions\*.parquet")),
                      columns=["feed_id", "user_id", "timestamp", "user_embedding"])
    u = t.column("user_id").to_numpy().astype(np.int64)
    n = len(u)
    anon = u == 0
    nu = len(np.unique(u[~anon]))
    _, cnt = np.unique(u[~anon], return_counts=True)
    print(f"{split}: лент {n}, у анонимов {int(anon.sum())}, пользователей (без анонимов) {nu}, из них с > 1 лентой {int((cnt > 1).sum())}"
          f" (лишних лент {int((cnt - 1).sum())})")
    if anon.sum() > 1:
        E = np.stack(t.column("user_embedding").to_numpy(zero_copy_only=False)[anon]).astype(np.float32)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-6
        S = E @ E.T
        np.fill_diagonal(S, -1)
        print(f"   аноним: максимум cos с другой анонимной лентой — медиана {np.median(S.max(1)):.3f}, доля > 0.99: {(S.max(1) > 0.99).mean():.3f}")
