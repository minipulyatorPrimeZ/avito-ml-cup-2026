import re, sys, csv
out = sys.argv[1]
pat = re.compile(r"\[\s*(\d+)s\].*?эп (\d+)/\d+.*?шаг (\d+)/\S+\s+loss ([\d.]+)\s+lr ([\d.e+-]+)")
with open(out, "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo); w.writerow(["run", "sec", "epoch", "step", "train_loss", "lr"])
    for n in sys.argv[2:]:
        for line in open(f"runs_{n}.log", encoding="utf-8", errors="replace"):
            m = pat.search(line)
            if m: w.writerow([n, *m.groups()])
