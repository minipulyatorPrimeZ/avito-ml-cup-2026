import os
p='nn_rank.py'
t=open(p,encoding='utf-8',newline='').read()
nl='\r\n' if 'def loss_fn(logit, y, mask, kind, w=None):\r\n' in t else '\n'
a='    if kind in ("bce", "both"):'+nl
assert t.count(a)==1
new=('    if kind == "excl":                # каждый позитив против негативов ленты: другие позитивы не мешают друг другу'+nl+
'        lneg = torch.logsumexp(logit.masked_fill(~(mask & (y == 0)), -1e4), 1, keepdim=True)'+nl+
'        lw = ((torch.logaddexp(logit, lneg.expand_as(logit)) - logit) * ypos).sum(1) / ypos.sum(1).clamp(min=1)'+nl+
'        if w is None:'+nl+
'            losses.append(lw[has].mean() if has.any() else lw.sum() * 0)'+nl+
'        else:'+nl+
'            ww = w.float() * has.float()'+nl+
'            losses.append((lw * ww).sum() / ww.sum().clamp(min=1e-6))'+nl)
t=t.replace(a,new+a)
b='choices=["listwise", "bce", "both"])'
assert t.count(b)==1
t=t.replace(b,'choices=["listwise", "bce", "both", "excl"])')
open(p+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(p+'.tmp',p)
T = r'''@echo off
REM 09.11 far: loss where each positive competes only with negatives (other positives do not suppress it); baseline far_hn_e3 0.38153, seed 21
if not exist D:\avitoTech\feats\covis_nn\DONE (echo covis features not ready >> runs_far_hn_excl.log & goto :eof)
if not exist runs\far_hn_excl\submission.parquet (
  %PY% nn_rank.py train --data "%DATA%" --out runs\far_hn_excl --aux-pos 0.3 --epochs 3 --eval-every 6000 --seed 21 --ema 0.999 --istat --covis --day-max 8 --ist-eval-window 2 --hist-norm --loss excl >> runs_far_hn_excl.log 2>&1
)
if exist runs\far_hn_excl\submission.parquet echo done > tasks\036e_far_hn_excl.done
'''
open(r'tasks\036e_far_hn_excl.bat','w',newline='\r\n',encoding='ascii').write(T)
c='CLAUDE.md'
t=open(c,encoding='utf-8',newline='').read()
nl='\r\n' if '\r\n' in t else '\n'
anchor='Дальше по результатам (идеи, которые ближний val показать не мог)'
assert t.count(anchor)==1
new=("- **Covis по типам событий истории — НОЛЬ post-hoc** (covis_probe7.py, дальний индекс, поверх far_cv_e6, группы: клик из ленты / просмотр не из ленты / et 2–3 / et 4 / et 5+ / последние 10): каждая группа −0.0010…+0.0001, условный логит по всем −0.0005 ± 0.0004; CTR при cv>0 почти одинаков по типам (0.027–0.030). Тип события в covis не добавляет."+nl+
"- Чат соревнования (слова пользователя 09.11): особых подсказок нет. Новый тест функции потерь: `--loss excl` (каждый позитив против негативов, другие позитивы не конкурируют; в val в среднем 1.5 клика на ленту), задача 036e far_hn_excl, база far_hn_e3 0.38153."+nl+nl)
i=t.index(anchor)
t=t[:i]+new+t[i:]
open(c+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(c+'.tmp',c)
