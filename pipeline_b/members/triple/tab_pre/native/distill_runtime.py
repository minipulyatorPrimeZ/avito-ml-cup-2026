"""Preregistered loss only; inherited LONG16 optimizer, schedule and EMA."""
from long_runtime import EMA,lr_at,atomic_save
import torch,numpy as np,json,time
from pathlib import Path

def soft_kl(scores,teacher,mask,tau=2.):
    logp=torch.log_softmax((scores.float()/tau).masked_fill(~mask,-1e9),dim=1)
    logq=torch.log_softmax((teacher.float()/tau).masked_fill(~mask,-1e9),dim=1)
    return (logq.exp()*(logq-logp)).masked_fill(~mask,0).sum(1).mean()

def train_file(e,model,ds,order,mean,std,opt,ema,scaler,first,arm,source,root):
    model.train();losses=[];hard_losses=[];soft_losses=[];stds=[]
    teacher=None
    if arm=='D':
        with np.load(root/'teacher/train'/Path(source).with_suffix('.npz').name) as f:
            assert np.array_equal(f['feed_id'],ds.raw['feed_id'].to_numpy())
            assert np.array_equal(f['lens'],ds.lens)
            teacher=f['score'].astype(np.float32)
            from inference import candidate_hash
            assert str(f['candidate_hash'])==candidate_hash(ds.raw)
        assert len(teacher)==ds.offset[-1] and np.isfinite(teacher).all()
    for ii,args in e.nh.batches(ds,order,mean,std,128,e.torch.device('cuda')):
        step=opt.t_step
        for group in opt.param_groups:group['lr']=lr_at(step,opt.t_total)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=True):
            scores=model(*args[:11]);hard=e.rt.loss_fn(scores,args)
            if teacher is None:loss=hard
            else:
                q=np.zeros(tuple(scores.shape),np.float32)
                for j,k in enumerate(ii):q[j,:ds.lens[k]]=teacher[ds.offset[k]:ds.offset[k+1]]
                kl=soft_kl(scores,torch.as_tensor(q,device=scores.device),args[3])
                loss=.5*hard+.5*4*kl
        assert torch.isfinite(loss)
        if not first:first.update(loss=float(loss.detach()),step=step,lr=opt.param_groups[0]['lr'])
        scaler.scale(loss).backward();scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        assert torch.isfinite(norm)
        scaler.step(opt);scaler.update();opt.t_step+=1;ema.update(model,opt.t_step)
        losses.append(float(loss.detach()));hard_losses.append(hard.detach())
        if teacher is not None:soft_losses.append(kl.detach())
        with torch.no_grad():
            mask=args[3];n=mask.sum(1);center=(scores.float()*mask).sum(1)/n
            var=((scores.float()-center[:,None]).square()*mask).sum(1)/(n-1).clamp(min=1)
            stds.append(var.sqrt().mean().detach())
    e.rt.atomic_json(root/arm/'loss_latest.json',dict(who='gleb',updated=time.time(),source=str(source),step=opt.t_step,loss=float(np.mean(losses)),hard=float(torch.stack(hard_losses).mean()),KL=float(torch.stack(soft_losses).mean()) if soft_losses else None,student_std=float(torch.stack(stds).mean()),student_normalization=False))
    return float(np.mean(losses))
