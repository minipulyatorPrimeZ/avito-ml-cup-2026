import glob, numpy as np, pyarrow.parquet as pq, collections
fs = sorted(glob.glob(r"D:\avitoTech\competition\competition\train\impressions\*.parquet"))[::64]
cnt = collections.Counter(); nfeeds = 0; users = {}; nev = 0
for f in fs:
    t = pq.read_table(f, columns=["user_id", "timestamp", "history__event_type", "history__event_source", "history__item_id", "target"])
    et = t.column("history__event_type").combine_chunks(); src = t.column("history__event_source").combine_chunks()
    e = et.values.to_numpy(); s = src.values.to_numpy(); nev += len(e)
    for (a, b), c in collections.Counter(zip(e.tolist(), s.tolist())).items(): cnt[(a, b)] += c
    u = t.column("user_id").to_numpy(); L = np.diff(et.offsets.to_numpy()); ts = t.column("timestamp").to_numpy()
    for ui, li in zip(u, L):
        if ui != 0: users[ui] = max(users.get(ui, 0), li)
    nfeeds += t.num_rows
    pos = t.column("target").combine_chunks().values.to_numpy().sum()
    print(f, t.num_rows, "pos", pos)
tot = sum(cnt.values())
print("feeds", nfeeds, "events (with repeats)", nev, "per feed", nev / nfeeds)
print("users", len(users), "max-hist sum (unique events lower bound)", sum(users.values()))
for k, c in cnt.most_common(25): print(k, round(c / tot, 4))
