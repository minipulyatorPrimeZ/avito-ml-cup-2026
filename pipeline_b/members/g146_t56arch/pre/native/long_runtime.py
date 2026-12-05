"""LONG16-only training loop. Architecture/loss/batching come from native T3."""
import math,os
from pathlib import Path
import torch

def atomic_save(path,state):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as out:
        torch.save(state,out);out.flush();os.fsync(out.fileno())
    temp.replace(path)
    fd=os.open(path.parent,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def lr_at(step, total, peak=5e-4, warmup=3000):
    # step is zero-based; the final actual update uses exactly zero LR.
    if step < warmup:
        return peak * ((step + 1) / warmup)
    return peak * .5 * (1 + math.cos(math.pi * min(1., (step-warmup)/max(1,total-warmup-1))))

class EMA:
    def __init__(self, model, decay=.9999):
        self.shadow = {k:v.detach().clone() for k,v in model.state_dict().items()}
        self.updates = 0
        self.decay = decay
    @torch.no_grad()
    def update(self, model, completed_steps):
        if completed_steps <= 3000:
            return
        current = model.state_dict()
        if self.updates == 0:
            for k,v in current.items(): self.shadow[k].copy_(v)
        else:
            for k,v in current.items():
                if v.is_floating_point(): self.shadow[k].mul_(self.decay).add_(v, alpha=1.0 - self.decay)
                else: self.shadow[k].copy_(v)
        self.updates += 1

def train_file(e, model, ds, order, mean, std, opt, ema, scaler, first):
    model.train(); losses=[]
    for _,args in e.nh.batches(ds,order,mean,std,128,e.torch.device('cuda')):
        step=opt.t_step
        for group in opt.param_groups: group['lr']=lr_at(step,opt.t_total)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=True):
            loss=e.rt.loss_fn(model(*args[:11]),args)
        assert torch.isfinite(loss)
        if not first: first.update(loss=float(loss.detach()),step=step,lr=opt.param_groups[0]['lr'])
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(norm)
        scaler.step(opt);scaler.update();opt.t_step+=1
        ema.update(model,opt.t_step)
        losses.append(float(loss.detach()))
    return float(e.np.mean(losses))
