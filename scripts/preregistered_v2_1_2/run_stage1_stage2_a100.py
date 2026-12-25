"""End-to-end A100 orchestrator for Stage 1 (Fold 0 pilot) + Stage 2 (all 5 five-fold runs).

Preserves 100% of frozen script SHA-256 hashes (02_benchmark.py, 03_train_5fold.py,
03b_train_5fold_debias.py, 03c_train_5fold_global_weight.py) without editing a single
byte. Suppresses intermediate child-process runtime.unassign() via a temporary
sitecustomize.py shim, syncs all logs/JSONs/weights to Google Drive, and invokes the
real google.colab.runtime.unassign() ONCE in the outer finally block after everything
completes (or fails).
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd


PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
BENCH_DIR = PROJECT / '03_benchmarks'
TRAIN_DIR = PROJECT / '04_training'
ORCH_DIR = TRAIN_DIR / 'orchestrator_runs'

ALL_BENCH_CONFIGS = [
    ('EndoViT', 224),
    ('EndoViT', 336),
    ('EndoViT', 512),
    ('DINOv2-Large', 224),
    ('DINOv2-Large', 336),
    ('DINOv2-Large', 518),
    ('ConvNeXt-Base', 224),
    ('ConvNeXt-Base', 384),
]

ARCH_ORDER = ('EndoViT', 'ConvNeXt-Base', 'DINOv2-Large')

FROZEN_SHAS = {
    '03_benchmarks/02_benchmark.py': 'd0fca84864dd20a213c9b291057ff22836e0b9e886faa7f474a2dd55acd8838d',
    '04_training/03_train_5fold.py': 'b5bbabe024b53bc41328e1c7e8689f6abc9650f9860c9775a80c658f6ee76238',
    '04_training/03b_train_5fold_debias.py': '3efb1c37775ab2066fa2f4869a81eb23ad1c5b3b48b366e8324095172065f424',
    '04_training/03c_train_5fold_global_weight.py': '83a71d429d6267421d162639a4ca4cacdc3724f490db19e204af6ba640052de7',
}

SITECUSTOMIZE_CODE = """import os
if os.environ.get('CVS_DEFER_COLAB_UNASSIGN') == '1':
    try:
        from google.colab import runtime as _rt
        def _deferred_unassign():
            print('[orchestrator] Deferred child runtime.unassign(); keeping A100 active for next stage.', flush=True)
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


def verify_frozen_scripts(project: Path) -> dict:
    verified = {}
    for rel, expected in FROZEN_SHAS.items():
        p = project / rel
        if not p.is_file():
            raise FileNotFoundError(f'Missing required script: {p}')
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f'Frozen SHA-256 mismatch for {rel}: got {got}, expected {expected}')
        verified[rel] = got
    return verified


def _valid_float(val):
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def select_resolutions_from_summary(
    summary_csv: Path,
    bench_dir: Path,
    gpu_name: str,
    total_memory_gib: float,
    *,
    vram_frac: float = 0.90,
    max_epoch_total_seconds: float = 720.0,
) -> dict:
    """Strictly engineering-only resolution selection (v2.1.2).

    NEVER reads validation AUROC or prediction distributions.
    Picks the largest candidate resolution per architecture passing:
      - status == 'OK' on matching gpu_name
      - peak_reserved_gib <= vram_frac * total_memory_gib
      - max(epoch1_seconds + epoch1_val_seconds, epoch2_seconds + epoch2_val_seconds) <= max_epoch_total_seconds
      - logits_file exists and matches logits_sha256
    """
    if not summary_csv.is_file():
        raise FileNotFoundError(f'Missing benchmark summary: {summary_csv}')
    df = pd.read_csv(summary_csv, dtype=str, keep_default_na=False)
    # Match rows from this GPU model; keep the earliest valid complete record per (model, resolution)
    gpu_df = df.loc[df['gpu_name'].eq(gpu_name)].copy()
    vram_limit = vram_frac * total_memory_gib

    evaluations = []
    passing_by_model = {m: [] for m in ARCH_ORDER}

    for model, side in ALL_BENCH_CONFIGS:
        sub = gpu_df.loc[gpu_df['model'].eq(model) & gpu_df['resolution'].eq(str(side))]
        if sub.empty:
            evaluations.append({'model': model, 'resolution': side, 'eligible': False, 'reason': 'not_benchmarked_on_gpu'})
            continue
        row = sub.iloc[0]  # First complete benchmark record on this device per previsual decision
        status = row.get('status', '')
        peak = _valid_float(row.get('peak_reserved_gib'))
        e1 = _valid_float(row.get('epoch1_seconds'))
        e2 = _valid_float(row.get('epoch2_seconds'))
        v1 = _valid_float(row.get('epoch1_val_seconds'))
        v2 = _valid_float(row.get('epoch2_val_seconds'))
        logits_file = row.get('logits_file', '')
        logits_sha = row.get('logits_sha256', '')

        reasons = []
        if status != 'OK':
            reasons.append(f'status={status}')
        if peak is None or peak > vram_limit:
            reasons.append(f'peak_reserved_gib={peak} > limit={vram_limit:.3f}')
        slower_epoch = None
        if None in (e1, e2, v1, v2):
            reasons.append('missing_epoch_timing')
        else:
            slower_epoch = max(e1 + v1, e2 + v2)
            if slower_epoch > max_epoch_total_seconds:
                reasons.append(f'slower_epoch_total={slower_epoch:.2f}s > {max_epoch_total_seconds:.1f}s')
        if not logits_file or not logits_sha:
            reasons.append('missing_logits_metadata')
        else:
            lp = bench_dir / logits_file
            if not lp.is_file() or sha256_file(lp) != logits_sha:
                reasons.append('logits_file_missing_or_hash_mismatch')

        eligible = len(reasons) == 0
        if eligible:
            passing_by_model[model].append(side)
        evaluations.append({
            'model': model,
            'resolution': side,
            'run_id': row.get('run_id', ''),
            'status': status,
            'peak_reserved_gib': peak,
            'vram_limit_gib': round(vram_limit, 4),
            'slower_epoch_total_seconds': round(slower_epoch, 4) if slower_epoch is not None else None,
            'max_epoch_total_seconds': max_epoch_total_seconds,
            'eligible': eligible,
            'reasons': reasons,
        })

    selected = {}
    for model in ARCH_ORDER:
        if not passing_by_model[model]:
            raise RuntimeError(f'No qualifying resolution passed engineering gates for {model}: {evaluations}')
        selected[model] = max(passing_by_model[model])

    return {
        'selected_utc': datetime.now(timezone.utc).isoformat(),
        'gpu_name': gpu_name,
        'total_memory_gib': round(total_memory_gib, 4),
        'vram_fraction_cap': vram_frac,
        'max_epoch_total_seconds': max_epoch_total_seconds,
        'selection_rule': 'v2.1.2 engineering-only: largest resolution passing 90% VRAM and <=720s slower epoch; zero validation AUROC use',
        'selected_resolutions': selected,
        'evaluations': evaluations,
    }


def pending_bench_configs(summary_csv: Path, bench_dir: Path, gpu_name: str) -> list:
    if not summary_csv.is_file():
        return list(ALL_BENCH_CONFIGS)
    df = pd.read_csv(summary_csv, dtype=str, keep_default_na=False)
    done = set()
    for _, row in df.loc[df['gpu_name'].eq(gpu_name)].iterrows():
        if row.get('status') in ('OK', 'OOM_EXHAUSTED'):
            pair = (row['model'], int(row['resolution']))
            if row.get('status') == 'OK':
                lp = bench_dir / row.get('logits_file', '')
                if lp.is_file() and sha256_file(lp) == row.get('logits_sha256', ''):
                    done.add(pair)
            else:
                done.add(pair)
    return [pair for pair in ALL_BENCH_CONFIGS if pair not in done]


def build_stage2_queue(selected: dict, args) -> list:
    """Priority order: EndoViT Std -> IPW -> GlobalWeight -> ConvNeXt -> DINOv2."""
    endo_res = selected['EndoViT']
    common = [
        '--epochs', str(args.epochs),
        '--learning-rate', str(args.learning_rate),
        '--weight-decay', str(args.weight_decay),
        '--confirm-gpu',
    ]
    if args.patience is not None:
        common += ['--patience', str(args.patience)]

    queue = [
        ('EndoViT_Standard', [
            sys.executable, str(TRAIN_DIR / '03_train_5fold.py'),
            '--model', 'EndoViT', '--resolution', str(endo_res), *common,
        ]),
        ('EndoViT_IPW', [
            sys.executable, str(TRAIN_DIR / '03b_train_5fold_debias.py'),
            '--model', 'EndoViT', '--resolution', str(endo_res),
            '--debias-mode', 'time_ipw', '--ipw-max-weight', str(args.ipw_max_weight), *common,
        ]),
        ('EndoViT_GlobalWeight', [
            sys.executable, str(TRAIN_DIR / '03c_train_5fold_global_weight.py'),
            '--model', 'EndoViT', '--resolution', str(endo_res),
            '--weight-mode', 'global_match_ipw', '--ipw-max-weight', str(args.ipw_max_weight), *common,
        ]),
        ('ConvNeXt_Base', [
            sys.executable, str(TRAIN_DIR / '03_train_5fold.py'),
            '--model', 'ConvNeXt-Base', '--resolution', str(selected['ConvNeXt-Base']), *common,
        ]),
        ('DINOv2_Large', [
            sys.executable, str(TRAIN_DIR / '03_train_5fold.py'),
            '--model', 'DINOv2-Large', '--resolution', str(selected['DINOv2-Large']), *common,
        ]),
    ]
    return queue


def run_child(cmd, env, log_file):
    line = f"\n>>> [{datetime.now(timezone.utc).isoformat()}] {' '.join(cmd)}\n"
    print(line, flush=True)
    log_file.write(line)
    log_file.flush()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    assert proc.stdout is not None
    for out_line in proc.stdout:
        print(out_line, end='', flush=True)
        log_file.write(out_line)
    proc.wait()
    log_file.flush()
    os.fsync(log_file.fileno())
    if proc.returncode != 0:
        raise RuntimeError(f'Child step failed with exit code {proc.returncode}: {" ".join(cmd)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--weight-decay', type=float, default=0.01)
    parser.add_argument('--ipw-max-weight', type=float, default=10.0)
    parser.add_argument('--max-epoch-seconds', type=float, default=720.0)
    parser.add_argument('--vram-frac', type=float, default=0.90)
    parser.add_argument('--confirm-gpu', action='store_true')
    parser.add_argument('--no-unassign', action='store_true', help='Skip final runtime.unassign() (for debugging only)')
    args = parser.parse_args()
    if not args.confirm_gpu:
        parser.error('Explicit --confirm-gpu is required')
    if not any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('CUDA GPU runtime required')

    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    status = {
        'run_id': run_id,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'args': vars(args).copy(),
        'status': 'STARTING',
        'steps': [],
    }
    ORCH_DIR.mkdir(parents=True, exist_ok=True)
    master_log_path = ORCH_DIR / f'stage1_stage2_{run_id}.log'
    master_json_path = ORCH_DIR / f'stage1_stage2_{run_id}.json'

    def save_status():
        master_json_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if hasattr(os, 'sync'):
            os.sync()

    with master_log_path.open('w', encoding='utf-8') as log_file, tempfile.TemporaryDirectory(prefix='cvs_shim_') as shim_dir:
        try:
            import torch
            assert torch.cuda.is_available() and torch.cuda.device_count() == 1
            assert torch.cuda.is_bf16_supported(including_emulation=False)
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            total_bytes = int(props.total_memory)
            total_gib = total_bytes / (2 ** 30)
            status['gpu'] = {'name': gpu_name, 'total_memory_bytes': total_bytes, 'total_memory_gib': total_gib}
            status['frozen_scripts_sha256'] = verify_frozen_scripts(PROJECT)
            status['status'] = 'RUNNING'
            save_status()

            # Persist exact CUDA device memory bytes for v2.1.2 audit
            mem_record = BENCH_DIR / f'device_memory_bytes_{run_id}.json'
            mem_record.write_text(json.dumps(status['gpu'], indent=2) + '\n', encoding='utf-8')

            # Prepare child-process environment that defers runtime.unassign()
            (Path(shim_dir) / 'sitecustomize.py').write_text(SITECUSTOMIZE_CODE, encoding='utf-8')
            child_env = os.environ.copy()
            prev_pp = child_env.get('PYTHONPATH', '')
            child_env['PYTHONPATH'] = f"{shim_dir}{os.pathsep}{prev_pp}" if prev_pp else shim_dir
            child_env['CVS_DEFER_COLAB_UNASSIGN'] = '1'

            # STAGE 1: Run any pending Fold 0 benchmark configs on this GPU
            summary_csv = BENCH_DIR / 'benchmark_summary.csv'
            todo_bench = pending_bench_configs(summary_csv, BENCH_DIR, gpu_name)
            if todo_bench:
                cfg_str = ','.join(f'{m}:{r}' for m, r in todo_bench)
                cmd = [
                    sys.executable, str(BENCH_DIR / '02_benchmark.py'),
                    '--confirm-gpu', '--configs', cfg_str,
                ]
                run_child(cmd, child_env, log_file)
                status['steps'].append({'step': 'Stage1_Benchmark', 'configs': cfg_str, 'status': 'COMPLETE'})
            else:
                status['steps'].append({'step': 'Stage1_Benchmark', 'configs': 'all_already_complete', 'status': 'SKIPPED'})
            save_status()

            # Select resolutions strictly by v2.1.2 engineering gates
            selection = select_resolutions_from_summary(
                summary_csv, BENCH_DIR, gpu_name, total_gib,
                vram_frac=args.vram_frac, max_epoch_total_seconds=args.max_epoch_seconds,
            )
            sel_path = BENCH_DIR / 'stage1_selected_resolutions.json'
            sel_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            status['stage1_selection'] = selection['selected_resolutions']
            save_status()
            print('\n[orchestrator] Locked Stage 1 resolutions:', json.dumps(selection['selected_resolutions']), flush=True)

            # STAGE 2: Sequentially execute all 5 five-fold training arms
            for label, cmd in build_stage2_queue(selection['selected_resolutions'], args):
                run_child(cmd, child_env, log_file)
                status['steps'].append({'step': f'Stage2_{label}', 'status': 'COMPLETE'})
                save_status()

            status['status'] = 'COMPLETE'
        except BaseException as exc:
            status['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED'
            status['error'] = f'{type(exc).__name__}: {exc}'
            log_file.write(f"\n[orchestrator] ERROR: {status['error']}\n")
            raise
        finally:
            status['ended_utc'] = datetime.now(timezone.utc).isoformat()
            save_status()
            log_file.flush()
            os.fsync(log_file.fileno())
            print(f"\n=== ORCHESTRATOR FINISHED ({status['status']}) ===", flush=True)
            if not args.no_unassign:
                try:
                    from google.colab import runtime
                    print('[orchestrator] All Drive logs/results synced. Releasing GPU runtime now.', flush=True)
                    runtime.unassign()
                except Exception as exc:
                    print(f'[orchestrator] runtime.unassign() skipped/failed: {exc}', flush=True)


if __name__ == '__main__':
    main()
