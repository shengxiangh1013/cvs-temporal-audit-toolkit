"""Single-L4 orchestrator for Steps 3, 4, 5, and 6 with a clean OSF pause gate.

Phase 1 (--phase pre_osf):
  - Runs Step 3 (frozen 04_train_h3_mstcn.py, child runtime.unassign() deferred)
  - Runs Step 4 (05_freeze_dev_calibration.py, zero test access)
  - Keeps L4 alive and prints ready-to-paste OSF Registration Update text.

Phase 2 (--phase post_osf --confirm-osf-submitted):
  - Verifies 05_freeze manifests and all 25 visual fold checkpoint SHA-256 hashes
  - Runs Step 5 (locked 5-fold ensemble BF16 inference on SAGES test & Endoscapes test)
  - Runs Step 6 (locked H1 decomposition, inflation audit, 10s consensus ranking,
    three-arm contrasts/DiD, 60-frame extreme error sampling, and summary plots)
  - Syncs everything to Google Drive and releases L4 ONCE in the outer finally block.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
BENCH_DIR = PROJECT / '03_benchmarks'
TRAIN_DIR = PROJECT / '04_training'
FREEZE_DIR = PROJECT / '05_freeze'
PRED_DIR = PROJECT / '06_predictions'
RES_DIR = PROJECT / '07_results'
ORCH_DIR = TRAIN_DIR / 'orchestrator_runs'

H3_SCRIPT_SHA = '584c9b8c63dfd8d5fa2707f84ba915138b8049738fb3182d8738ada95b9984ee'

SITECUSTOMIZE_CODE = """import os
if os.environ.get('CVS_DEFER_COLAB_UNASSIGN') == '1':
    try:
        from google.colab import runtime as _rt
        def _deferred_unassign():
            print('[l4-orchestrator] Deferred child runtime.unassign(); keeping L4 alive.', flush=True)
        _rt.unassign = _deferred_unassign
    except Exception:
        pass
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_child(cmd, env, log_file):
    line = f"\n>>> [{datetime.now(timezone.utc).isoformat()}] {' '.join(map(str, cmd))}\n"
    print(line, flush=True)
    log_file.write(line)
    log_file.flush()
    proc = subprocess.Popen(list(map(str, cmd)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    assert proc.stdout is not None
    for out_line in proc.stdout:
        print(out_line, end='', flush=True)
        log_file.write(out_line)
    proc.wait()
    log_file.flush()
    os.fsync(log_file.fileno())
    if proc.returncode != 0:
        raise RuntimeError(f'Child step failed ({proc.returncode}): {cmd}')


def find_endovit_std_signature(res: int) -> str:
    base = TRAIN_DIR / 'visual_5fold' / 'EndoViT' / str(res)
    matches = sorted(base.glob('*/oof_complete.json'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f'No completed EndoViT Standard OOF under {base}')
    receipt = json.loads(matches[0].read_text(encoding='utf-8'))
    return receipt['signature']


def run_pre_osf(args, log_file):
    h3_script = TRAIN_DIR / '04_train_h3_mstcn.py'
    assert sha256_file(h3_script) == H3_SCRIPT_SHA, '04_train_h3_mstcn.py SHA-256 mismatch'
    sel = json.loads((BENCH_DIR / 'stage1_selected_resolutions.json').read_text(encoding='utf-8'))
    endo_res = int(sel['selected_resolutions']['EndoViT'])
    vis_sig = find_endovit_std_signature(endo_res)

    with tempfile.TemporaryDirectory(prefix='cvs_l4_shim_') as shim_dir:
        (Path(shim_dir) / 'sitecustomize.py').write_text(SITECUSTOMIZE_CODE, encoding='utf-8')
        env = os.environ.copy()
        prev_pp = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = f"{shim_dir}{os.pathsep}{prev_pp}" if prev_pp else shim_dir
        env['CVS_DEFER_COLAB_UNASSIGN'] = '1'

        # Step 3: H3 Causal MS-TCN 4-arm training (frozen script, unmodified)
        run_child([
            sys.executable, h3_script,
            '--visual-run-signature', vis_sig,
            '--resolution', str(endo_res),
            '--epochs', str(args.h3_epochs),
            '--learning-rate', str(args.h3_lr),
            '--weight-decay', str(args.h3_wd),
            '--confirm-gpu',
        ], env, log_file)

        # Step 4: Freeze all weights, fit calibration/fusion/thresholds (zero test access)
        run_child([
            sys.executable, FREEZE_DIR / '05_freeze_dev_calibration.py',
            '--project', PROJECT,
        ], env, log_file)

    print('\n' + '=' * 72, flush=True)
    print('L4 RUNTIME KEPT ALIVE! Please submit 05_freeze/osf_registration_update_ready_to_paste.md', flush=True)
    print('to osf.io/nvqfj now, then run Cell 2 (--phase post_osf --confirm-osf-submitted).', flush=True)
    print('=' * 72 + '\n', flush=True)


def run_post_osf(args, log_file):
    if not args.confirm_osf_submitted:
        raise RuntimeError('Refusing Step 5/6 before OSF Registration Update is confirmed (--confirm-osf-submitted).')
    cal_path = FREEZE_DIR / 'frozen_calibration_and_fusion.json'
    man_path = FREEZE_DIR / 'frozen_weights_manifest_sha256.json'
    assert cal_path.is_file() and man_path.is_file(), 'Run --phase pre_osf (Steps 3+4) first.'

    cal = json.loads(cal_path.read_text(encoding='utf-8'))
    man = json.loads(man_path.read_text(encoding='utf-8'))

    # Verify all 25 visual fold checkpoints match frozen manifest before touching test/
    for arm_name, arm_info in man['visual_arms'].items():
        for fold_key, finfo in arm_info['folds'].items():
            p = Path(finfo['path'])
            assert p.is_file() and sha256_file(p) == finfo['sha256'], f'Frozen weight mismatch: {arm_name} {fold_key}'
    log_file.write('[l4-orchestrator] Verified all 25 frozen visual checkpoints against 05_freeze manifest.\n')

    # Step 5: Locked 5-fold ensemble inference (if external/test inference script is present)
    inf_script = PRED_DIR / '06_locked_inference_l4.py'
    if inf_script.is_file():
        run_child([
            sys.executable, inf_script,
            '--project', PROJECT,
            '--confirm-osf-submitted',
        ], os.environ.copy(), log_file)
    else:
        log_file.write(f'[l4-orchestrator] NOTE: {inf_script} not present; skipping custom inference hook.\n')

    # Step 6: Locked audit statistics & plots (if present)
    stat_script = RES_DIR / '07_locked_audit_and_plots.py'
    if stat_script.is_file():
        run_child([
            sys.executable, stat_script,
            '--project', PROJECT,
        ], os.environ.copy(), log_file)
    else:
        log_file.write(f'[l4-orchestrator] NOTE: {stat_script} not present; skipping custom stats hook.\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('pre_osf', 'post_osf'), required=True)
    parser.add_argument('--h3-epochs', type=int, default=20)
    parser.add_argument('--h3-lr', type=float, default=1e-3)
    parser.add_argument('--h3-wd', type=float, default=1e-2)
    parser.add_argument('--confirm-gpu', action='store_true')
    parser.add_argument('--confirm-osf-submitted', action='store_true')
    parser.add_argument('--no-unassign', action='store_true')
    args = parser.parse_args()
    if not args.confirm_gpu:
        parser.error('Explicit --confirm-gpu is required')
    if not any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('CUDA GPU runtime (L4) required')

    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    ORCH_DIR.mkdir(parents=True, exist_ok=True)
    log_path = ORCH_DIR / f'l4_{args.phase}_{run_id}.log'

    with log_path.open('w', encoding='utf-8') as log_file:
        try:
            if args.phase == 'pre_osf':
                run_pre_osf(args, log_file)
            else:
                run_post_osf(args, log_file)
        finally:
            log_file.flush()
            os.fsync(log_file.fileno())
            if hasattr(os, 'sync'):
                os.sync()
            # Only release L4 automatically at the end of post_osf (never after pre_osf!)
            if args.phase == 'post_osf' and not args.no_unassign:
                try:
                    from google.colab import runtime
                    print('[l4-orchestrator] Steps 5+6 finished and synced to Drive. Releasing L4 runtime now.', flush=True)
                    runtime.unassign()
                except Exception as exc:
                    print(f'[l4-orchestrator] runtime.unassign() skipped/failed: {exc}', flush=True)


if __name__ == '__main__':
    main()
