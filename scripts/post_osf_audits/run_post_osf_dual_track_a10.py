"""One-command dual-track Post-OSF Step 5 + Step 6 runner for ModelScope 24G A10.

Runs in strict isolated directories:
  Track 1: primary_osf_locked   (A10 frozen 05_freeze_a10_336: EndoViT 512, ConvNeXt 384, DINOv2-Large 336 + H3)
  Track 2: sensitivity_amd_518  (AMD 05_freeze_final: DINOv2-Large 518 + shared frozen arms, reusing identical SHA-256 logits)
  Cross-Track: track_comparison_336_vs_518.{json,md}

Environment variables:
  MS_OUT_TOKEN : ModelScope token for houshengxiang/cvs-audit-v2-out
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


OUT_REPO = 'houshengxiang/cvs-audit-v2-out'
PERSIST_ROOT = Path('/mnt/workspace/cvs_persist')
DRIVE_PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
DRIVE_MODELS = Path('/content/drive/MyDrive/CVS_Research/models')
WORK_DIR = Path('/tmp/post_osf_work')


def run_cmd(cmd: list[str]):
    print('\n>>> ' + ' '.join(map(str, cmd)), flush=True)
    proc = subprocess.run(list(map(str, cmd)), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed ({proc.returncode}): {cmd}')


def ensure_drive_layout():
    """Ensure /content/drive/MyDrive points to persisted A10 assets (without using symlinks inside project)."""
    p_proj = PERSIST_ROOT / 'CVS_Audit_v2'
    p_mod = PERSIST_ROOT / 'CVS_Research' / 'models'
    assert p_proj.is_dir(), f'Missing persisted project dir: {p_proj}'
    assert p_mod.is_dir(), f'Missing persisted models dir: {p_mod}'
    if not DRIVE_PROJECT.exists():
        DRIVE_PROJECT.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p_proj, DRIVE_PROJECT)
    if not DRIVE_MODELS.exists():
        DRIVE_MODELS.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(p_mod, DRIVE_MODELS)


def download_from_out_repo(api, remote_patterns: list[str], local_dir: Path):
    from modelscope.hub.snapshot_download import snapshot_download
    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=OUT_REPO,
        repo_type='dataset',
        allow_patterns=remote_patterns,
        local_dir=str(local_dir),
    )
    return Path(path)


def extract_tar(tar_path: Path, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, 'r:*') as tf:
        tf.extractall(dest_dir)


def pack_dir_to_tar(src_dir: Path, tar_path: Path):
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, 'w') as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return tar_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scripts-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--primary-only', action='store_true')
    parser.add_argument('--skip-upload', action='store_true')
    parser.add_argument('--confirm-osf-submitted', action='store_true')
    args = parser.parse_args()

    if not args.confirm_osf_submitted:
        raise RuntimeError('Refusing Post-OSF execution without --confirm-osf-submitted')

    token = os.environ.get('MS_OUT_TOKEN', '').strip()
    if not token:
        raise RuntimeError('Please export MS_OUT_TOKEN=<houshengxiang token> before running')

    t_start = time.perf_counter()
    ensure_drive_layout()
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    from modelscope.hub.api import HubApi
    api = HubApi()
    api.login(token)

    # 1. Download post-OSF test sets from houshengxiang/cvs-audit-v2-out
    dl_root = WORK_DIR / 'ms_downloads'
    print('=== [1/5] Downloading Post-OSF test sets from houshengxiang/cvs-audit-v2-out ===', flush=True)
    download_from_out_repo(api, ['inputs/post_osf/*'], dl_root)

    sages_frames_tar = dl_root / 'inputs/post_osf/sages_test_frames_0p2fps.tar'
    sages_labels_tar = dl_root / 'inputs/post_osf/sages_test_labels_and_manifest.tar'
    endoscapes_zip = dl_root / 'inputs/post_osf/endoscapes.zip'
    assert sages_frames_tar.is_file() and sages_labels_tar.is_file() and endoscapes_zip.is_file()

    sages_frames_dir = WORK_DIR / 'sages_test_frames'
    if not (sages_frames_dir.is_dir() and any(sages_frames_dir.iterdir())):
        print('Extracting sages_test_frames_0p2fps.tar...', flush=True)
        extract_tar(sages_frames_tar, sages_frames_dir)

    sages_labels_dir = WORK_DIR / 'sages_test_labels'
    if not (sages_labels_dir / 'sages_test_manifest.csv').is_file():
        print('Extracting sages_test_labels_and_manifest.tar...', flush=True)
        extract_tar(sages_labels_tar, sages_labels_dir)
    sages_manifest = next(sages_labels_dir.rglob('sages_test_manifest.csv'))
    endo_extract_dir = WORK_DIR / 'endoscapes_test_frames'

    # 2. Track 1: primary_osf_locked (A10 336)
    pred_root = PERSIST_ROOT / 'CVS_Audit_v2' / '06_predictions'
    res_root = PERSIST_ROOT / 'CVS_Audit_v2' / '07_results'
    primary_freeze = PERSIST_ROOT / 'CVS_Audit_v2' / '05_freeze'
    primary_pred = pred_root / 'primary_osf_locked'
    primary_res = res_root / 'primary_osf_locked'

    inf_script = args.scripts_dir / '06_locked_inference_l4.py'
    stat_script = args.scripts_dir / '07_locked_audit_and_plots.py'
    frozen_mods = PERSIST_ROOT / 'CVS_Audit_v2' / '02_preprocessing' / 'pre_gpu_audit'

    print('=== [2/5] Running Track 1: primary_osf_locked (A10 336) ===', flush=True)
    if (primary_pred / 'inference_complete.json').is_file():
        print('Track 1 Step 5 already complete (inference_complete.json found); jumping to Step 6.', flush=True)
    else:
        run_cmd([
            sys.executable, inf_script,
            '--track-name', 'primary_osf_locked',
            '--freeze-dir', primary_freeze,
            '--out-dir', primary_pred,
            '--sages-test-manifest', sages_manifest,
            '--sages-test-frames-dir', sages_frames_dir,
            '--endoscapes-zip', endoscapes_zip,
            '--endoscapes-extract-dir', endo_extract_dir,
            '--weight-cache', PERSIST_ROOT / 'CVS_Research' / 'models',
            '--extra-ckpt-search-dir', PERSIST_ROOT / 'CVS_Audit_v2' / '04_training',
            '--confirm-osf-submitted',
        ])
    run_cmd([
        sys.executable, stat_script,
        '--project', PERSIST_ROOT / 'CVS_Audit_v2',
        '--frozen-modules-dir', frozen_mods,
        '--pred-dir', primary_pred,
        '--out-dir', primary_res,
    ])

    # 3. Track 2: sensitivity_amd_518 (AMD DINOv2-Large 518 + 05_freeze_final)
    if not args.primary_only:
        print('=== [3/5] Downloading AMD DINOv2-Large (518) weights & 05_freeze_final ===', flush=True)
        download_from_out_repo(api, ['outputs/amd_192g_rocm/*', 'outputs/05_freeze_final/*'], dl_root)
        amd_freeze_root = dl_root / 'outputs/05_freeze_final'
        # Extract any tar inside 05_freeze_final if packed
        for t in amd_freeze_root.rglob('*.tar*'):
            extract_tar(t, amd_freeze_root)
        amd_cal_candidates = list(amd_freeze_root.rglob('frozen_calibration_and_fusion.json'))
        assert amd_cal_candidates, f'No frozen_calibration_and_fusion.json found under {amd_freeze_root}'
        amd_freeze_dir = amd_cal_candidates[0].parent

        amd_weights_root = dl_root / 'outputs/amd_192g_rocm'
        for t in amd_weights_root.rglob('*.tar*'):
            extract_tar(t, amd_weights_root)

        sens_pred = pred_root / 'sensitivity_amd_518'
        sens_res = res_root / 'sensitivity_amd_518'

        print('=== [4/5] Running Track 2: sensitivity_amd_518 (reusing identical SHA-256 arms) ===', flush=True)
        run_cmd([
            sys.executable, inf_script,
            '--track-name', 'sensitivity_amd_518',
            '--freeze-dir', amd_freeze_dir,
            '--out-dir', sens_pred,
            '--sages-test-manifest', sages_manifest,
            '--sages-test-frames-dir', sages_frames_dir,
            '--endoscapes-zip', endoscapes_zip,
            '--endoscapes-extract-dir', endo_extract_dir,
            '--weight-cache', PERSIST_ROOT / 'CVS_Research' / 'models',
            '--reuse-from-dir', primary_pred,
            '--extra-ckpt-search-dir', amd_weights_root,
            '--extra-ckpt-search-dir', PERSIST_ROOT / 'CVS_Audit_v2' / '04_training',
            '--confirm-osf-submitted',
        ])
        run_cmd([
            sys.executable, stat_script,
            '--project', PERSIST_ROOT / 'CVS_Audit_v2',
            '--frozen-modules-dir', frozen_mods,
            '--pred-dir', sens_pred,
            '--out-dir', sens_res,
        ])
        run_cmd([
            sys.executable, stat_script,
            '--project', PERSIST_ROOT / 'CVS_Audit_v2',
            '--frozen-modules-dir', frozen_mods,
            '--compare-primary-pred-dir', primary_pred,
            '--compare-sensitivity-pred-dir', sens_pred,
            '--out-dir', res_root,
        ])

    # 5. Pack & upload predictions + results to houshengxiang/cvs-audit-v2-out
    if not args.skip_upload:
        print('=== [5/5] Packing & uploading dual-track 06_predictions and 07_results ===', flush=True)
        pred_tar = pack_dir_to_tar(pred_root, WORK_DIR / '06_predictions_dual_track.tar')
        res_tar = pack_dir_to_tar(res_root, WORK_DIR / '07_results_dual_track.tar')
        for local_tar, remote_path in (
            (pred_tar, 'outputs/post_osf/06_predictions_dual_track.tar'),
            (res_tar, 'outputs/post_osf/07_results_dual_track.tar'),
        ):
            api.upload_file(
                path_or_fileobj=str(local_tar),
                path_in_repo=remote_path,
                repo_id=OUT_REPO,
                repo_type='dataset',
                commit_message=f'Upload {remote_path}',
            )
            print(f'  Uploaded {remote_path} ({local_tar.stat().st_size / 1e6:.2f} MB)', flush=True)

    print(f'\n=== ALL DONE IN {(time.perf_counter() - t_start) / 60.0:.1f} MIN ===', flush=True)


if __name__ == '__main__':
    main()
