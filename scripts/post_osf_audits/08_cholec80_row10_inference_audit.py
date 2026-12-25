"""Step 5+6 External Row 10: Cholec80-CVS deduplicated external audit (71 cases / 71,181 frames).

Strictly enforces Protocol v2.1.2 Section 5.2(C):
  - ONLY zero-surgical-pretraining architectures: ConvNeXt_Base (384) and DINOv2_Large (336 or 518).
  - Strictly EXCLUDES EndoViT and all its variants (endovit_SPR.pth has 0 cleared cases on Cholec80).
  - Evaluates BOTH:
      1) Primary:     C1 ordinal 2 vs {0, 1} (all 71,181 eligible seconds across 71 cases)
      2) Sensitivity: C1 ordinal 2 vs 0      (62,294 seconds excluding ordinal 1)
  - Whole-case non-parametric Percentile Bootstrap (B = 2000, seed = 20261205).
"""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import tarfile
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score
import torch


BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261205
TARGETS = ('c1', 'c2', 'c3', 'complete_cvs')
LOGITS = tuple(f'{t}_logit' for t in TARGETS)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ALLOWED_ARMS = ('ConvNeXt_Base', 'DINOv2_Large')
ARM_TO_ARCH = {'ConvNeXt_Base': 'ConvNeXt-Base', 'DINOv2_Large': 'DINOv2-Large'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def build_hf_four_head(arch: str, weight_cache: Path):
    from transformers import ConvNextForImageClassification, Dinov2Model
    cache = weight_cache / arch
    cls = Dinov2Model if arch == 'DINOv2-Large' else ConvNextForImageClassification
    model = cls.from_pretrained(str(cache), local_files_only=True, use_safetensors=(arch == 'DINOv2-Large'))
    backbone = model if arch == 'DINOv2-Large' else model.convnext

    class FourHeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.heads = torch.nn.ModuleDict({t: torch.nn.Linear(1024, 1) for t in TARGETS})
            self.dino_position_mode = 'native' if arch == 'DINOv2-Large' else ''

        def forward(self, image):
            if self.dino_position_mode == 'explicit':
                features = self.backbone(pixel_values=image, interpolate_pos_encoding=True).pooler_output
            else:
                try:
                    features = self.backbone(pixel_values=image).pooler_output
                except (RuntimeError, ValueError) as exc:
                    msg = str(exc).lower()
                    if (arch != 'DINOv2-Large' or 'out of memory' in msg
                            or not any(k in msg for k in ('position', 'shape', 'size of tensor'))
                            or 'interpolate_pos_encoding' not in inspect.signature(self.backbone.forward).parameters):
                        raise
                    self.dino_position_mode = 'explicit'
                    features = self.backbone(pixel_values=image, interpolate_pos_encoding=True).pooler_output
            return torch.cat([self.heads[t](features) for t in TARGETS], dim=1)

    return FourHeadModel()


class Cholec80Dataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, frames_root: Path, side: int):
        self.records = list(df[['case_id', 'second', 'frame_id', 'image']].itertuples(index=False, name=None))
        self.root = frames_root
        self.side = side
        self.mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[:, None, None]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        case, sec, fid, rel = self.records[idx]
        with Image.open(self.root / rel) as img:
            resized = img.convert('RGB').resize((self.side, self.side), resample=Image.Resampling.BICUBIC)
            pixels = np.array(resized, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
        return (tensor - self.mean) / self.std, str(case), int(sec), int(fid)


def resolve_ckpt(raw_path: str, expected_sha: str, search_dirs: list[Path], fold_idx: int) -> Path:
    p = Path(raw_path)
    if p.is_file() and sha256_file(p) == expected_sha:
        return p
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for cand in sdir.rglob(f'fold_{fold_idx}/best_weights.pt'):
            if sha256_file(cand) == expected_sha:
                return cand
    raise FileNotFoundError(f'Cannot locate verified checkpoint for fold_{fold_idx}: {raw_path}')


def whole_case_bootstrap_auroc(cases: np.ndarray, y: np.ndarray, score: np.ndarray) -> dict:
    uniq, inv = np.unique(cases.astype(str), return_inverse=True)
    n_cases = len(uniq)
    order = np.argsort(score, kind='stable')
    ranked = score[order]
    tie_starts = np.r_[0, np.flatnonzero(ranked[1:] != ranked[:-1]) + 1]
    y_ord = y[order].astype(np.int64)
    c_ord = inv[order]

    def calc(mult):
        w = mult[c_ord]
        pos = np.add.reduceat(w * y_ord, tie_starts).astype(float)
        neg = np.add.reduceat(w * (1 - y_ord), tie_starts).astype(float)
        den = float(pos.sum() * neg.sum())
        if den == 0.0:
            return None
        return float(pos @ (np.cumsum(neg) - 0.5 * neg)) / den

    point = calc(np.ones(n_cases, dtype=int))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    vals = []
    for _ in range(BOOTSTRAP_DRAWS):
        m = np.bincount(rng.integers(n_cases, size=n_cases), minlength=n_cases)
        v = calc(m)
        if v is not None:
            vals.append(v)
    return {
        'cases': n_cases,
        'frames': len(y),
        'pos_frames': int((y == 1).sum()),
        'neg_frames': int((y == 0).sum()),
        'point': point,
        'ci95': np.quantile(vals, (0.025, 0.975)).tolist() if vals else None,
        'ap': float(average_precision_score(y, score)),
        'n_valid': len(vals),
    }


def run_arm_inference(arm_name: str, side: int, ckpts: list[Path], df: pd.DataFrame, frames_root: Path, weight_cache: Path, batch_size: int, num_workers: int) -> pd.DataFrame:
    arch = ARM_TO_ARCH[arm_name]
    bs = batch_size
    if arch == 'DINOv2-Large' and side >= 518:
        bs = min(bs, 32)
    elif arch == 'DINOv2-Large' and side >= 336:
        bs = min(bs, 64)

    ds = Cholec80Dataset(df, frames_root, side)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=bs, shuffle=False, num_workers=num_workers,
        pin_memory=True, prefetch_factor=4, persistent_workers=(num_workers > 0),
    )

    fold_preds = []
    for f_idx, ckpt in enumerate(ckpts):
        t0 = time.perf_counter()
        model = build_hf_four_head(arch, weight_cache)
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval().requires_grad_(False).to('cuda')

        chunks, cases_out, secs_out, fids_out = [], [], [], []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for imgs, cs, ss, fids in loader:
                out = model(imgs.to('cuda', non_blocking=True)).float().cpu().numpy()
                assert out.shape == (len(cs), 4) and np.isfinite(out).all()
                chunks.append(out)
                cases_out.extend(cs)
                secs_out.extend(ss.tolist())
                fids_out.extend(fids.tolist())
        del model
        gc.collect()
        torch.cuda.empty_cache()

        arr = np.concatenate(chunks, axis=0)
        assert len(arr) == len(df)
        fold_preds.append(arr)
        print(f'  [{arm_name} ({side})] fold {f_idx}: {len(arr)} frames in {time.perf_counter() - t0:.1f}s (bs={bs})', flush=True)

    mean_logits = np.mean(np.stack(fold_preds, axis=0), axis=0)
    return pd.DataFrame({
        'case_id': cases_out,
        'second': secs_out,
        'frame_id': fids_out,
        'c1_logit': mean_logits[:, 0],
        'c2_logit': mean_logits[:, 1],
        'c3_logit': mean_logits[:, 2],
        'complete_cvs_logit': mean_logits[:, 3],
    })


def fmt_ci(d: dict) -> str:
    return f"{d['point']:.4f} ({d['ci95'][0]:.4f}, {d['ci95'][1]:.4f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track-name', default='primary_osf_locked')
    parser.add_argument('--arms', nargs='+', default=['ConvNeXt_Base', 'DINOv2_Large'])
    parser.add_argument('--freeze-dir', type=Path, required=True)
    parser.add_argument('--cholec80-tar', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('/tmp/cholec80_work'))
    parser.add_argument('--weight-cache', type=Path, required=True)
    parser.add_argument('--extra-ckpt-search-dir', type=Path, action='append', default=[])
    parser.add_argument('--pred-out-dir', type=Path, required=True)
    parser.add_argument('--res-out-dir', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--confirm-osf-submitted', action='store_true')
    args = parser.parse_args()

    if not args.confirm_osf_submitted:
        raise RuntimeError('Refusing Row 10 external inference without --confirm-osf-submitted')
    for a in args.arms:
        if a not in ALLOWED_ARMS:
            raise ValueError(f'Protocol Section 5.2(C) forbids {a} on Cholec80-CVS! Allowed: {ALLOWED_ARMS}')

    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    # Extract tar if needed
    extract_dir = args.work_dir / 'cholec80_extracted'
    if not (extract_dir / 'cholec80_cvs_manifest.csv').is_file():
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f'Extracting {args.cholec80_tar}...', flush=True)
        with tarfile.open(args.cholec80_tar, 'r:*') as tf:
            tf.extractall(extract_dir)

    manifest = pd.read_csv(extract_dir / 'cholec80_cvs_manifest.csv', dtype={'case_id': str, 'video_name': str, 'image': str})
    frames_root = extract_dir / 'frames'
    assert len(manifest) == 71181 and manifest['case_id'].nunique() == 71

    cal = json.loads((args.freeze_dir / 'frozen_calibration_and_fusion.json').read_text(encoding='utf-8'))
    man = json.loads((args.freeze_dir / 'frozen_weights_manifest_sha256.json').read_text(encoding='utf-8'))

    args.pred_out_dir.mkdir(parents=True, exist_ok=True)
    args.res_out_dir.mkdir(parents=True, exist_ok=True)

    audit = {
        'track_name': args.track_name,
        'completed_utc': None,
        'cohort': 'Cholec80-CVS deduplicated (71 cases / 71,181 1Hz seconds)',
        'excluded_models_note': 'EndoViT and variants strictly excluded per Protocol Section 5.2(C) (0 cleared cases).',
        'models': {},
    }

    for arm_name in args.arms:
        arch = ARM_TO_ARCH[arm_name]
        side = int(cal['selected_resolutions'][arch])
        out_csv = args.pred_out_dir / f'cholec80_{arm_name}_{side}_logits.csv'

        ckpts = [
            resolve_ckpt(
                man['visual_arms'][arm_name]['folds'][f'fold_{f}']['path'],
                man['visual_arms'][arm_name]['folds'][f'fold_{f}']['sha256'],
                args.extra_ckpt_search_dir, f,
            )
            for f in range(5)
        ]
        print(f'[{arm_name} ({side})] Verified 5 frozen checkpoints (SHA-256 OK).', flush=True)

        if out_csv.is_file():
            pred_df = pd.read_csv(out_csv, dtype={'case_id': str}, float_precision='round_trip')
            if len(pred_df) == len(manifest):
                print(f'[{arm_name} ({side})] Resuming from existing {out_csv.name}', flush=True)
            else:
                pred_df = None
        else:
            pred_df = None

        if pred_df is None:
            raw_df = run_arm_inference(arm_name, side, ckpts, manifest, frames_root, args.weight_cache, args.batch_size, args.num_workers)
            t_c1 = float(cal['models'][arm_name]['c1_temperature'])
            raw_df['c1_prob_cal'] = sigmoid(raw_df['c1_logit'].to_numpy() / t_c1)
            raw_df.to_csv(out_csv, index=False)
            pred_df = raw_df

        m = manifest.merge(pred_df, on=['case_id', 'second', 'frame_id'], how='inner', validate='one_to_one')
        assert len(m) == len(manifest)

        # Primary: 2 vs {0, 1}
        res_primary = whole_case_bootstrap_auroc(
            m['case_id'].to_numpy(), m['c1_primary_2_vs_01'].to_numpy(dtype=np.int64), m['c1_logit'].to_numpy(dtype=float),
        )
        # Sensitivity: 2 vs 0 (excluding ordinal 1)
        m_sens = m.loc[m['c1_sens_2_vs_0'] >= 0]
        res_sens = whole_case_bootstrap_auroc(
            m_sens['case_id'].to_numpy(), m_sens['c1_sens_2_vs_0'].to_numpy(dtype=np.int64), m_sens['c1_logit'].to_numpy(dtype=float),
        )
        # Explicit scored intervals only (diagnostic)
        m_exp = m.loc[m['annotation_origin'] == 'explicit_interval']
        res_exp = whole_case_bootstrap_auroc(
            m_exp['case_id'].to_numpy(), m_exp['c1_primary_2_vs_01'].to_numpy(dtype=np.int64), m_exp['c1_logit'].to_numpy(dtype=float),
        )

        audit['models'][f'{arm_name}_{side}'] = {
            'arch': arch,
            'resolution': side,
            'pred_file': out_csv.name,
            'pred_sha256': sha256_file(out_csv),
            'primary_2_vs_01': res_primary,
            'sensitivity_2_vs_0': res_sens,
            'explicit_intervals_only_2_vs_01': res_exp,
        }

    audit['completed_utc'] = datetime.now(timezone.utc).isoformat()
    out_json = args.res_out_dir / f'row10_cholec80_{args.track_name}.json'
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    md_lines = [
        f"# Row 10 Cholec80-CVS Deduplicated External Audit — `{args.track_name}`",
        f"- Cohort: `71` cases (`71,181` 1 Hz seconds; excluded 6 CAMMA overlaps, 3 inverted cases, 84 C1 conflict seconds)",
        f"- Strictly zero-surgical-pretraining architectures only (EndoViT excluded per Protocol Section 5.2(C))",
        '',
        '| Model | Primary `2 vs {0,1}` Global C1 AUROC (95% CI) | Primary AP | Sensitivity `2 vs 0` Global C1 AUROC (95% CI) | Explicit-Only `2 vs {0,1}` AUROC |',
        '| :--- | :---: | :---: | :---: | :---: |',
    ]
    for mkey, md in audit['models'].items():
        md_lines.append(
            f"| `{mkey}` | {fmt_ci(md['primary_2_vs_01'])} | {md['primary_2_vs_01']['ap']:.4f} | "
            f"{fmt_ci(md['sensitivity_2_vs_0'])} | {fmt_ci(md['explicit_intervals_only_2_vs_01'])} |"
        )
    out_md = args.res_out_dir / f'row10_cholec80_{args.track_name}.md'
    out_md.write_text('\n'.join(md_lines) + '\n', encoding='utf-8')
    print('\n'.join(md_lines), flush=True)
    print(f'=== ROW 10 COMPLETE: {out_json} ===', flush=True)


if __name__ == '__main__':
    main()
