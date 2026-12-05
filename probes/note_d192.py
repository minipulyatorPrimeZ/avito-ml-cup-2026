import os
c='CLAUDE.md'
t=open(c,encoding='utf-8',newline='').read()
nl='\r\n' if '\r\n' in t else '\n'
anchor='Дальше по результатам (идеи, которые ближний val показать не мог)'
assert t.count(anchor)==1
new=("- **Ширина не помогает (09.11 01:10):** far_hn_d192_e6 (d192, 6 голов, lr 7e-4, `--hist-norm`, 6 эп., без срыва) 0.38311 против far_cv_e6 0.38470: −0.0016 ± 0.0008 (день 16 −0.0033, день 18 +0.0003); бленд с базой −0.0007 ± 0.0005. d128 остаётся; более широкие сети не пробуем."+nl+nl)
i=t.index(anchor)
t=t[:i]+new+t[i:]
open(c+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(c+'.tmp',c)
