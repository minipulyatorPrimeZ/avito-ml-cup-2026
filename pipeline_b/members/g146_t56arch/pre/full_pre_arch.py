"""g146 T56+v3 ARCH: the control full_pre_t56v3.py run (seed 53, teacher v3, 512x12, TAB53z, same argv to run_distill)
with zero-start architectural additions switched on by flags (DEFAULT OFF; no flag = the control, nothing patched):
  --x01  diff-retrieval of the 16 most similar history events (added to the candidate token)
  --x02  attention output gate 2*sigmoid(Wx+b) (W=b=0) + s*cos(candidate, key) on candidate->[user, history] logits (s=0)
  --x03  10 near-duplicate features among the feed's candidates + e*u in the candidate item branch + linear bypass
         [x, rel, nd] -> score (all zero Linears)
Main arm = all three. arch_g146.py has the modules; ARCH.json their settings. Control configure() first, then
arch_g146.install(rt, arms): rt.build_model (control T3Model, then upgrade), rt.runtime_recipe (+ field g146_arch: enters
the resume hard signature and the manifest), rt.prepare_inputs (fingerprint + SHA of ARCH.json, arch_g146.py, this file).
Optimizer, schedule, EMA, data, teacher, loss, snapshots e4/e8/e12 and zero-shot = control.
Composes with g144 (fastload_entry.py --entry <this file> ...: hooks full_pre_t56v3.configure) and later with g143
(call arch_g146.install(rt, arms) BEFORE full_pre_muon.install(rt)).
Usage: like full_pre_t56v3.py plus the flags; without --train = CPU probe of the control inputs + model layout.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import full_pre_t56v3 as control

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import arch_g146 as arch  # noqa: E402

TEACHER_SHA = '5c752e183e5df136c3a2b703d1c0bf5807308c280faa491e9324332eb1092e1f'


def configure(args, arms):
    rt, tab, profile, live = control.configure(args)
    cfg = arch.install(rt, arms, extra_sha=[Path(__file__)])
    return rt, tab, profile, live, cfg


def layout_probe(rt, arms):
    """CPU: model layout (parameter counts) of the arm, no data."""
    r = rt.runtime_recipe(teacher='v3', teacher_manifest_sha256=TEACHER_SHA, epochs=12, shard_order='seed',
                          kd=rt.KDConfig(tau=2.0, alpha=0.5))
    rt.seed_all(53)
    model = rt.build_model(r, 104)
    names = arch.new_param_names(model)
    by = {}
    for n, p in model.named_parameters():
        if 'g146_' in n:
            key = n.split('.g146_')[-1].split('.')[0] if '.g146_' in n else n.split('.')[0]
            by[key] = by.get(key, 0) + p.numel()
    res = dict(cpu_only=True, arms=list(arch.parse_arms(arms)), model=type(model).__name__,
               params=sum(p.numel() for p in model.parameters()), new_params=sum(by.values()), new_tensors=len(names),
               new_by_module=by, recipe_g146=r.get('g146_arch'))
    print(json.dumps(res, indent=1))
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('data-root', 'cache-root', 'share-root', 'teacher-root', 'v1-cache-root', 'a2norm-root'):
        parser.add_argument('--' + name, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoints', type=Path)
    parser.add_argument('--limit-hours', type=float, default=36.0)
    parser.add_argument('--reserve-hours', type=float, default=2.0)
    for a in arch.ARMS:
        parser.add_argument('--' + a, action='store_true', help=f'switch on {a} (default off)')
    args = parser.parse_args()
    arms = tuple(a for a in arch.ARMS if getattr(args, a))
    if not arms:
        print('G146: no arm flag given -> nothing is patched, this is the control run', flush=True)
    rt, tab, profile, live, cfg = configure(args, arms)
    if not args.train:
        control.probe(rt, tab, profile, live)
        return layout_probe(rt, arms)
    if args.output is None or args.checkpoints is None:
        parser.error('--train requires --output and --checkpoints')
    for target in (args.output, args.checkpoints):
        parent = next(p for p in (target.resolve(), *target.resolve().parents) if p.is_dir())
        if shutil.disk_usage(parent).free < 31 * 2**30:
            raise OSError(f'{target}: need 30 GiB free after reserving 1 GiB for run files')
    os.environ.update(GPUHUB_OUT=str(args.output.resolve()), GPUHUB_CKPT=str(args.checkpoints.resolve()))
    import run_distill
    # Identical argv to the control (full_pre_t56v3.py): seed 53, teacher v3, KL tau 2 alpha 0.5, 12 epochs.
    sys.argv = ['run_distill.py', '--seed', '53', '--teacher', 'v3', '--shard-order', 'seed',
                '--epochs', '12', '--teacher-manifest-sha256', TEACHER_SHA,
                '--kd-tau', '2', '--kd-alpha', '0.5', '--kd-student-znorm', '0',
                '--kd-mode', 'kl', '--limit-hours', str(args.limit_hours), '--reserve-hours', str(args.reserve_hours)]
    raise SystemExit(run_distill.main())


if __name__ == '__main__':
    main()
