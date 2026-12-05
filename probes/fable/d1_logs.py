import re, sys, os, json, collections
root = r"D:\avitoTech\competition"
names = sys.argv[1:]
pat = re.compile(r"эп (\d+)/(\d+) .*шаг (\d+)/.*loss ([\d.]+) lr ([\d.e+-]+) ([\d.]+) it/s")
for n in names:
    p = os.path.join(root, "runs_%s.log" % n)
    if not os.path.exists(p):
        print(n, "нет лога"); continue
    ep = collections.defaultdict(list); its = []; npar = None; vals = []
    for line in open(p, encoding="utf-8", errors="replace"):
        m = pat.search(line)
        if m:
            ep[int(m.group(1))].append(float(m.group(4))); its.append(float(m.group(6)))
        if "параметров" in line:
            npar = line.split("параметров:")[1].split(";")[0].strip()
        m2 = re.search(r"step (\d+): val NDCG = ([\d.]+)", line)
        if m2: vals.append((int(m2.group(1)), float(m2.group(2))))
    # последние 60% шагов эпохи (после разгона) и вся эпоха
    s = " ".join("%d:%.4f" % (e, sum(v)/len(v)) for e, v in sorted(ep.items()))
    its.sort()
    print("%-22s par %s it/s %.1f | loss/эп %s" % (n, npar, its[len(its)//2] if its else 0, s))
    print("      val: " + " ".join("%dk:%.4f" % (a//1000, b) for a, b in vals))
