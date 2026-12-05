"""Hub entry point. No credentials, job submission or quality-based selection."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','POLARS_MAX_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
import argparse,json,signal,time
from pathlib import Path
import runtime as rt

def arithmetic(allow_v100=False):
    major,_=rt.torch.cuda.get_device_capability()
    if major>=8 and rt.torch.cuda.is_bf16_supported():return 'bf16'
    if major==7 and 'V100' in rt.torch.cuda.get_device_name().upper() and allow_v100:return 'fp32'
    raise RuntimeError('Exact BF16 requires Ampere+; V100 substitute requires explicit --v100-fp32')

def parser():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=29)
    p.add_argument('--limit-hours',type=float,default=96);p.add_argument('--reserve-hours',type=float,default=3)
    p.add_argument('--v100-fp32',action='store_true',help='Explicit arithmetic substitute for V100; not BF16-identical D')
    p.add_argument('--width',type=int,choices=(128,192),default=None,help='Transformer width; 192 selects depth6/heads6 by default')
    p.add_argument('--layers',type=int,default=None,help='Transformer depth: 4 (d128) or 6 (d192)')
    p.add_argument('--heads',type=int,default=None,help='Attention heads: 4 (d128) or 6 (d192)')
    p.add_argument('--epochs',type=int,choices=(12,24),default=None,help='One cosine, including proportional warmup and EMA start')
    p.add_argument('--teacher',choices=('v1','v2','v3'),default=None,help='Soft-label dataset; overrides legacy T3_TEACHER_DATASET')
    p.add_argument('--teacher-dataset',default=None,help='Custom soft-label dataset name (gleb-distill-teacher-*)')
    p.add_argument('--teacher-manifest-sha256',default=None,help='64-hex SHA256 of teacher MANIFEST.json')
    p.add_argument('--arch',choices=('t3','postset'),default='t3',help='Model architecture (default: t3)')
    p.add_argument('--cat-rel',type=int,choices=(0,1),default=0,help='Category-relative feed features (default: 0)')
    p.add_argument('--dual-hm',type=int,choices=(0,1),default=0,help='Dual embedding/event history masks (default: 0)')
    kd=rt.KDConfig()
    p.add_argument('--shard-order',choices=('legacy','seed'),help='Shard permutation (new runs: seed; resume: saved order)')
    p.add_argument('--kd-tau',type=float,default=kd.tau,help='Softmax temperature (default: 2.0)')
    p.add_argument('--kd-student-znorm',type=int,choices=(0,1),default=kd.student_znorm,help='Sample z-score for student logits in the soft term (default: 0)')
    p.add_argument('--kd-alpha',type=float,default=kd.alpha,help='Weight on the tau-squared soft term (default: 0.5)')
    p.add_argument('--kd-mode',choices=('kl','dkd'),default=kd.mode,help='Full KL or head/tail + within-head KL (default: kl)')
    p.add_argument('--kd-topk',type=int,default=kd.topk,help='Teacher head size for dkd, at least 2 (default: 30)')
    p.add_argument('--preflight-only',action='store_true')
    return p


def main():
    a=parser().parse_args()
    if not 0<=a.seed<2**32:raise ValueError('Seed outside numpy seed range')
    if not 0<=a.reserve_hours<a.limit_hours:raise ValueError('Require 0 <= reserve < limit')
    os.environ['T3_LIMIT_HOURS']=str(a.limit_hours);os.environ['T3_RESERVE_HOURS']=str(a.reserve_hours)
    kd=rt.KDConfig(tau=a.kd_tau,student_znorm=a.kd_student_znorm,alpha=a.kd_alpha,mode=a.kd_mode,topk=a.kd_topk)
    r=rt.runtime_recipe(width=a.width,layers=a.layers,heads=a.heads,epochs=a.epochs,teacher=a.teacher,
                        teacher_dataset=a.teacher_dataset,teacher_manifest_sha256=a.teacher_manifest_sha256,
                        shard_order=a.shard_order,kd=kd,arch=a.arch,cat_rel=a.cat_rel,dual_hm=a.dual_hm);r['seed']=a.seed
    out=Path(os.environ['GPUHUB_OUT']);ck=Path(os.environ['GPUHUB_CKPT']);out.mkdir(parents=True,exist_ok=True);ck.mkdir(parents=True,exist_ok=True)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,rt.stop_handler)
    if not rt.torch.cuda.is_available():raise RuntimeError('Production requires CUDA; CPU is for test_cpu.py only')
    rt.torch.backends.cuda.matmul.allow_tf32=True
    rt.torch.backends.cudnn.benchmark=False;rt.torch.use_deterministic_algorithms(True)
    amp=arithmetic(a.v100_fp32);started=time.monotonic()
    with rt.checkpoint_lock(ck/'owner.lock'):
        inputs=rt.prepare_inputs(r)
        choice=dict(selected=amp,original_D='bf16',fallback=amp!='bf16',reason='V100 lacks native BF16' if amp!='bf16' else None)
        rt.atomic(out/'preflight.json',dict(passed=True,release_mask_equal=True,teacher_manifest_sha256=inputs['teacher_manifest_sha256'],arithmetic=choice,seed=a.seed,total_steps=r['cycles'][0]['epochs']*sum((n+r['batch']-1)//r['batch'] for n in inputs['counts']),transformer=rt.transformer_options(r),snapshots=r['snapshots'],warmup=r['cycles'][0]['warmup'],seconds=time.monotonic()-started))
        if a.preflight_only:return 0
        t=rt.Trainer(inputs,out,ck,recipe=r,device='cuda',arithmetic=amp,choice=choice)
        if t.arithmetic!=amp:raise RuntimeError('Resume GPU arithmetic differs; use same GPU family')
        t.base_elapsed+=time.monotonic()-started
        if not t.progress.exists():t.log('start',seed=a.seed,arithmetic=choice);t.save()
        t.manifest('running')
        if t.state['done']:t.manifest('complete');return 0
        return t.run()

if __name__=='__main__':
    try:raise SystemExit(main())
    except (RuntimeError,ValueError,KeyError,OSError) as e:
        print('DISTILL_ERROR:',str(e),flush=True);raise SystemExit(2)
