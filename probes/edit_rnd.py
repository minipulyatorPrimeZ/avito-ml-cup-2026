import os
p='nn_rank.py'
t=open(p,encoding='utf-8',newline='').read()
nl='\r\n' if 'def load_dw():\r\n' in t else '\n'
def rep(a,b,cnt=1):
    global t
    a=a.replace('\n',nl); b=b.replace('\n',nl)
    assert t.count(a)==cnt,(a,t.count(a))
    t=t.replace(a,b)
rep('def load_dw():\n', '''RND = None        # 18_rand_weights.py: вероятность, что лента train показана в случайном порядке (как val/test)
RND_PATH = Path(r"D:\avitoTech\feats\rnd.npz")


def load_rnd():
    global RND
    if RND is not None:
        return
    z = np.load(RND_PATH)
    RND = (z["feed_id"], z["q"].astype(np.float32))
    log(f"rnd: загружено {RND_PATH}, средняя вероятность случайной ленты {float(RND[1].mean()):.3f}")


def load_dw():
''')
rep('''        self.dw = None
        if DW is not None and split == "train":
''','''        self.rq = None
        if RND is not None and split == "train":
            ii = np.searchsorted(RND[0], self.feed_id)
            assert (RND[0][np.minimum(ii, len(RND[0]) - 1)] == self.feed_id).all(), path
            self.rq = RND[1][ii]
        self.dw = None
        if DW is not None and split == "train":
''')
rep('''        if self.dw is not None:
            b["dw"] = self.dw[feeds]
''','''        if self.dw is not None:
            b["dw"] = self.dw[feeds]
        if self.rq is not None:
            b["rq"] = self.rq[feeds]
''')
rep('''    if cfg.get("dw", False):
        load_dw()
''','''    if cfg.get("dw", False):
        load_dw()
    if cfg.get("rnd_w", 1.0) != 1.0:
        load_rnd()
''',cnt=t.count('    if cfg.get("dw", False):'.replace('\n',nl)+nl+'        load_dw()'+nl))
rep('''                fw = tb["dw"] if fw is None else fw * tb["dw"]
''','''                fw = tb["dw"] if fw is None else fw * tb["dw"]
            pw = fw
            if "rq" in tb:                    # случайные ленты (как val/test) важнее; в них порядок не несёт сигнала ранкера
                rw = 1.0 + (args.rnd_w - 1.0) * tb["rq"]
                pw = (1.0 - tb["rq"]) if fw is None else fw * (1.0 - tb["rq"])
                fw = rw if fw is None else fw * rw
''')
rep('prod_loss(prod, tb["pos"], tb["c_mask"], args.aux_tau, fw)','prod_loss(prod, tb["pos"], tb["c_mask"], args.aux_tau, pw)')
rep('"dw", "covis", "act", "hist_norm"]}','"dw", "covis", "act", "hist_norm", "rnd_w"]}')
rep('    ap.add_argument("--hist-norm", action="store_true",','    ap.add_argument("--rnd-w", type=float, default=1.0, help="вес случайных лент train (feats/rnd.npz); 1 = выключено")\n    ap.add_argument("--hist-norm", action="store_true",')
open(p+'.tmp','w',encoding='utf-8',newline='').write(t)
os.replace(p+'.tmp',p)
