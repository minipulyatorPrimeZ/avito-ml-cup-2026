import os
c='CLAUDE.md'
t=open(c,encoding='utf-8',newline='').read()
nl='\r\n' if '\r\n' in t else '\n'
anchor='Дальше по результатам (идеи, которые ближний val показать не мог)'
assert t.count(anchor)==1
new=("- **lr и потери (09.11 02:47, база far_hn_e3 0.38153):** far_hn_lr2 (`--lr 2e-3`) 0.3781, −0.0034 ± 0.0008 — без срыва, но хуже; far_hn_excl (`--loss excl`) 0.3813, −0.0002 ± 0.0006 (−0.0010 / +0.0006) — шум. Оставляем lr 1e-3 и listwise. С 02:46 считается 037 nn_cv_e16 (16 эп., `--hist-norm`), ожидание ~08:15."+nl+nl)
i=t.index(anchor)
t=t[:i]+new+t[i:]
open(c+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(c+'.tmp',c)
