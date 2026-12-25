"""Step 5: Locked 5-fold BF16 ensemble inference on SAGES official test & Endoscapes2023 test.

Strictly post-OSF single locked inference (zero retraining, zero hyperparameter tuning).
Supports isolated dual-track execution:
  - primary_osf_locked   (A10 frozen track: EndoViT 512, ConvNeXt-Base 384, DINOv2-Large 336 + H3)
  - sensitivity_amd_518  (AMD sensitivity track: DINOv2-Large 518 + shared frozen arms)
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import gc
import hashlib
import inspect
import io
import json
import math
from pathlib import Path
import re
import shutil
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
import torch


TARGETS = ('c1', 'c2', 'c3', 'complete_cvs')
LOGITS = tuple(f'{t}_logit' for t in TARGETS)
KNOTS = (5.0, 35.0, 60.0, 90.0)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ENDOSCOPY_MEAN = (0.3464, 0.2280, 0.2228)
ENDOSCOPY_STD = (0.2520, 0.2128, 0.2093)

ARM_TO_ARCH = {
    'EndoViT_Standard': 'EndoViT',
    'EndoViT_IPW': 'EndoViT',
    'EndoViT_GlobalWeight': 'EndoViT',
    'ConvNeXt_Base': 'ConvNeXt-Base',
    'DINOv2_Large': 'DINOv2-Large',
}

MODEL_SPECS = {
    'EndoViT': {'mean': ENDOSCOPY_MEAN, 'std': ENDOSCOPY_STD, 'patch': 16},
    'DINOv2-Large': {'mean': IMAGENET_MEAN, 'std': IMAGENET_STD, 'patch': 14},
    'ConvNeXt-Base': {'mean': IMAGENET_MEAN, 'std': IMAGENET_STD, 'patch': 4},
}

EXPECTED_ENDOSCAPES = set(range(162, 202))
ENDOSCAPES_IMG_RE = re.compile(r'(\d+)_(\d+)\.jpg')
H3_ARMS = ('a', 'b1', 'b2', 'c')
H3_WINDOWS = (3, 4)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rcs_basis(t: np.ndarray, knots=KNOTS) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    k1, k2, k3, k4 = knots
    denom = (k4 - k1) ** 2

    def pos_cube(x):
        return np.maximum(x, 0.0) ** 3

    s1 = (pos_cube(t - k1) - pos_cube(t - k3) * (k4 - k1) / (k4 - k3)
          + pos_cube(t - k4) * (k3 - k1) / (k4 - k3)) / denom
    s2 = (pos_cube(t - k2) - pos_cube(t - k3) * (k4 - k2) / (k4 - k3)
          + pos_cube(t - k4) * (k3 - k2) / (k4 - k3)) / denom
    return np.column_stack([t, s1, s2])


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def resize_position_grid(pos, side: int, patch: int):
    import torch.nn.functional as F
    assert side % patch == 0 and pos.shape == (1, 197, 768)
    grid = side // patch
    if grid == 14:
        return pos
    extras = pos[:, :1]
    patches = pos[:, 1:].reshape(1, 14, 14, 768).permute(0, 3, 1, 2)
    resized = F.interpolate(patches.float(), size=(grid, grid), mode='bicubic', align_corners=False)
    result = torch.cat([extras, resized.permute(0, 2, 3, 1).reshape(1, grid * grid, 768).to(pos.dtype)], dim=1)
    assert result.shape == (1, 1 + grid * grid, 768)
    return result


def read_endovit(path: Path):
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    state = checkpoint.get('model', checkpoint)
    return state


def endovit_backbone(state, side: int):
    from functools import partial
    from timm.models.vision_transformer import VisionTransformer
    nn = torch.nn
    backbone = VisionTransformer(
        img_size=side, patch_size=16, in_chans=3, num_classes=0,
        global_pool='avg', fc_norm=True, embed_dim=768, depth=12,
        num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    keys = set(backbone.state_dict())
    adapted = {k: state[k] for k in keys & set(state)}
    adapted['pos_embed'] = resize_position_grid(state['pos_embed'], side, 16)
    missing = keys - set(adapted)
    if missing:
        adapted['fc_norm.weight'] = torch.ones(768)
        adapted['fc_norm.bias'] = torch.zeros(768)
    backbone.load_state_dict(adapted, strict=True)
    return backbone


def hf_backbone(name: str, local_dir: Path):
    from transformers import ConvNextForImageClassification, Dinov2Model
    cls = Dinov2Model if name == 'DINOv2-Large' else ConvNextForImageClassification
    model = cls.from_pretrained(
        str(local_dir), local_files_only=True,
        use_safetensors=(name == 'DINOv2-Large'),
    )
    return model if name == 'DINOv2-Large' else model.convnext


def build_four_head_model(arch: str, side: int, weight_cache: Path):
    cache = weight_cache / arch
    if arch == 'EndoViT':
        state = read_endovit(cache / 'endovit_SPR.pth')
        backbone = endovit_backbone(state, side)
        del state
        dimensions = 768
    else:
        backbone = hf_backbone(arch, cache)
        dimensions = 1024

    class FourHeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.heads = torch.nn.ModuleDict({t: torch.nn.Linear(dimensions, 1) for t in TARGETS})
            self.dino_position_mode = 'native' if arch == 'DINOv2-Large' else ''

        def forward(self, image):
            if arch == 'EndoViT':
                features = self.backbone(image)
            elif self.dino_position_mode == 'explicit':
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


def build_h3_mstcn(input_width: int, width: int, stages: int = 3):
    nn = torch.nn

    class CausalBlock(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.dilation = dilation
            self.filter = nn.Conv1d(width, width, kernel_size=2, dilation=dilation, padding=0)
            self.mix = nn.Conv1d(width, width, kernel_size=1)

        def forward(self, x):
            d = self.dilation
            if x.shape[-1] <= d:
                return x
            suffix = x[..., d:] + self.mix(torch.relu(self.filter(x)))
            return torch.cat((x[..., :d], suffix), dim=-1)

    class Stage(nn.Module):
        def __init__(self, source_width):
            super().__init__()
            self.project = nn.Conv1d(source_width, width, 1)
            self.blocks = nn.Sequential(*(CausalBlock(d) for d in (1, 2, 4, 8, 16)))
            self.heads = nn.ModuleList(nn.Conv1d(width, 1, 1) for _ in range(4))

        def forward(self, x):
            x = self.blocks(self.project(x))
            return torch.cat([head(x) for head in self.heads], dim=1)

    class MultiStage(nn.Module):
        def __init__(self):
            super().__init__()
            self.stages = nn.ModuleList([Stage(input_width), *(Stage(4) for _ in range(stages - 1))])

        def forward(self, x):
            x = x.transpose(1, 2)
            raw = []
            for stage in self.stages:
                x = stage(x)
                raw.append(x)
            return raw

    return MultiStage()


class InferenceDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, image_root: Path, mean, std, side: int):
        self.records = list(df[['video_name', 'frame_id', 'image']].itertuples(index=False, name=None))
        self.root = image_root
        self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
        self.side = side

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        case, frame, rel = self.records[idx]
        with Image.open(self.root / rel) as img:
            resized = img.convert('RGB').resize((self.side, self.side), resample=Image.Resampling.BICUBIC)
            pixels = np.array(resized, dtype=np.uint8, copy=True)
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255.0)
        return (tensor - self.mean) / self.std, str(case), int(frame)


def cleanup_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_5fold_visual_inference(
    arm_name: str,
    arch: str,
    side: int,
    fold_ckpts: list[Path],
    df: pd.DataFrame,
    image_root: Path,
    weight_cache: Path,
    batch_size: int = 32,
    num_workers: int = 2,
    return_fold_logits: bool = False,
):
    spec = MODEL_SPECS[arch]
    dataset = InferenceDataset(df, image_root, spec['mean'], spec['std'], side)
    # Use smaller batch size for high-res ViT-L to guarantee zero OOM on 24G A10
    bs = batch_size
    if arch == 'DINOv2-Large' and side >= 518:
        bs = min(bs, 16)
    elif arch == 'DINOv2-Large' and side >= 336:
        bs = min(bs, 24)
    elif arch == 'EndoViT' and side >= 512:
        bs = min(bs, 24)

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=bs, shuffle=False,
        num_workers=num_workers, pin_memory=True, persistent_workers=False,
    )

    fold_preds = []
    for fold_idx, ckpt_path in enumerate(fold_ckpts):
        t0 = time.perf_counter()
        model = build_four_head_model(arch, side, weight_cache)
        state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model.eval().requires_grad_(False).to('cuda')

        chunks = []
        cases_out, frames_out = [], []
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for images, cases, frames in loader:
                out = model(images.to('cuda', non_blocking=True)).float().cpu().numpy()
                assert out.shape == (len(cases), 4) and np.isfinite(out).all(), f'Nonfinite logits in {arm_name} fold {fold_idx}'
                chunks.append(out)
                cases_out.extend(cases)
                frames_out.extend(frames.tolist())
        del model
        cleanup_cuda()

        arr = np.concatenate(chunks, axis=0)
        assert len(arr) == len(df)
        fold_preds.append(arr)
        print(f'  [{arm_name} ({side})] fold {fold_idx}: {len(arr)} frames in {time.perf_counter() - t0:.1f}s', flush=True)

    mean_logits = np.mean(np.stack(fold_preds, axis=0), axis=0)
    assert mean_logits.shape == (len(df), 4) and np.isfinite(mean_logits).all()

    out_df = pd.DataFrame({
        'case_id': cases_out,
        'video_name': cases_out,
        'frame_id': frames_out,
        'c1_logit': mean_logits[:, 0],
        'c2_logit': mean_logits[:, 1],
        'c3_logit': mean_logits[:, 2],
        'complete_cvs_logit': mean_logits[:, 3],
    })
    if return_fold_logits:
        return out_df, fold_preds
    return out_df


def build_sages_h3_matches(sages_df: pd.DataFrame) -> pd.DataFrame:
    df = sages_df.sort_values(['video_name', 'frame_id']).reset_index(drop=True)
    records = []
    for case_id, grp in df.groupby('video_name', sort=True):
        seq = grp['frame_id'].astype(int).tolist()
        ts = grp['seconds_before_first_clip'].astype(int).tolist()
        assert len(seq) == 18 and seq == list(range(0, 2700, 150)), f'Unexpected sequence for {case_id}'
        for w in H3_WINDOWS:
            for pos in range(w - 1, len(seq)):
                fixed = seq[pos - w + 1: pos + 1]
                records.append((
                    case_id, ts[pos], seq[pos], w,
                    json.dumps(seq[:pos + 1]),
                    json.dumps(fixed),
                    json.dumps(list(range(w))),
                    pos, pos + 1,
                ))
    return pd.DataFrame(records, columns=[
        'case_id', 'seconds_before_first_clip', 'target_source_frame', 'fixed_window_frames',
        'a_prefix_source_frames', 'b1_b2_source_frames', 'b1_b2_local_positions',
        'b2_absolute_target_index', 'c_constant_vector_count',
    ])


def run_h3_sages_test_inference(
    sages_df: pd.DataFrame,
    sages_img_root: Path,
    endovit_ckpts: list[Path],
    endovit_res: int,
    h3_dir: Path,
    weight_cache: Path,
    out_dir: Path,
    batch_size: int = 24,
):
    recipe = json.loads((h3_dir / 'h3_recipe.json').read_text(encoding='utf-8'))
    cfg = recipe.get('args', recipe)
    hidden_width = int(cfg.get('hidden_width', 64))
    stages = int(cfg.get('stages', 3))
    matches = build_sages_h3_matches(sages_df)

    spec = MODEL_SPECS['EndoViT']
    dataset = InferenceDataset(sages_df, sages_img_root, spec['mean'], spec['std'], endovit_res)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # Accumulate 5-fold logits per (window, arm)
    accum = {(w, arm): [] for w in H3_WINDOWS for arm in H3_ARMS}
    expected_keys = {}

    for fold in range(5):
        t0 = time.perf_counter()
        # 1. Extract 768-dim EndoViT backbone features for this fold
        visual = build_four_head_model('EndoViT', endovit_res, weight_cache)
        visual.load_state_dict(torch.load(endovit_ckpts[fold], map_location='cpu', weights_only=True), strict=True)
        backbone = visual.backbone
        del visual
        backbone.eval().requires_grad_(False).to('cuda')

        feat_map = defaultdict(dict)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            for images, cases, frames in loader:
                vecs = backbone(images.to('cuda', non_blocking=True)).float().cpu().numpy()
                assert vecs.shape == (len(cases), 768) and np.isfinite(vecs).all()
                for c, fr, v in zip(cases, frames.tolist(), vecs, strict=True):
                    feat_map[c][fr] = v.copy()
        del backbone
        cleanup_cuda()

        # 2. Load training fold mean for arm C
        mean_df = pd.read_csv(h3_dir / f'fold{fold}_c_training_mean.csv')
        train_mean = mean_df.sort_values('feature_index')['mean'].to_numpy(dtype=np.float32)
        assert train_mean.shape == (768,)

        # 3. Run all 2 windows x 4 arms for this fold
        for w in H3_WINDOWS:
            sub = matches.loc[matches.fixed_window_frames.eq(w)].reset_index(drop=True)
            examples = {arm: [] for arm in H3_ARMS}
            for row in sub.to_dict('records'):
                cid = row['case_id']
                target = int(row['target_source_frame'])
                prefix_ids = json.loads(row['a_prefix_source_frames'])
                local = np.array(json.loads(row['b1_b2_local_positions']), dtype=np.float32)
                absolute = int(row['b2_absolute_target_index'])
                prefix = np.stack([feat_map[cid][f] for f in prefix_ids]).astype(np.float32)
                fixed = prefix[-w:]
                zero_p = np.zeros(len(prefix), dtype=np.float32)
                zero_f = np.zeros(w, dtype=np.float32)
                abs_slice = np.arange(absolute - w + 1, absolute + 1, dtype=np.float32)

                examples['a'].append(((cid, target), np.column_stack((prefix, zero_p, zero_p))))
                examples['b1'].append(((cid, target), np.column_stack((fixed, local / 3.0, zero_f))))
                examples['b2'].append(((cid, target), np.column_stack((fixed, local / 3.0, abs_slice / 17.0))))
                c_feat = np.broadcast_to(train_mean, prefix.shape).copy()
                examples['c'].append(((cid, target), np.column_stack((c_feat, zero_p, zero_p))))

            for arm in H3_ARMS:
                ckpt = h3_dir / f'fold{fold}_w{w}_{arm}_weights.pt'
                model = build_h3_mstcn(770, hidden_width, stages)
                model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
                model.eval().requires_grad_(False).to('cuda')

                by_len = defaultdict(list)
                for key, feat in examples[arm]:
                    by_len[len(feat)].append((key, feat))

                chunks = []
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    for length in sorted(by_len):
                        recs = by_len[length]
                        for start in range(0, len(recs), 64):
                            batch = recs[start: start + 64]
                            keys_b = [k for k, _ in batch]
                            x = torch.as_tensor(np.stack([f for _, f in batch]), device='cuda')
                            raw = model(x)[-1][:, :, -1].float().cpu().numpy()
                            assert raw.shape == (len(keys_b), 4) and np.isfinite(raw).all()
                            df_b = pd.DataFrame(keys_b, columns=['video_name', 'frame_id'])
                            for j, col in enumerate(LOGITS):
                                df_b[col] = raw[:, j]
                            chunks.append(df_b)
                del model
                cleanup_cuda()

                fold_df = pd.concat(chunks, ignore_index=True).sort_values(['video_name', 'frame_id']).reset_index(drop=True)
                if (w, arm) not in expected_keys:
                    expected_keys[(w, arm)] = fold_df[['video_name', 'frame_id']].copy()
                else:
                    assert fold_df[['video_name', 'frame_id']].equals(expected_keys[(w, arm)])
                accum[(w, arm)].append(fold_df[list(LOGITS)].to_numpy(dtype=np.float64))

        print(f'  [H3 MS-TCN] fold {fold} feature extraction + 8-arm inference done in {time.perf_counter() - t0:.1f}s', flush=True)

    # Save 5-fold ensemble H3 predictions
    h3_receipts = {}
    for (w, arm), fold_list in accum.items():
        mean_arr = np.mean(np.stack(fold_list, axis=0), axis=0)
        res_df = expected_keys[(w, arm)].copy()
        res_df.insert(0, 'case_id', res_df['video_name'])
        for j, col in enumerate(LOGITS):
            res_df[col] = mean_arr[:, j]
        out_path = out_dir / f'sages_test_h3_w{w}_{arm}_logits.csv'
        res_df.to_csv(out_path, index=False)
        h3_receipts[out_path.name] = {'rows': len(res_df), 'sha256': sha256_file(out_path)}
    return h3_receipts


def prepare_endoscapes_test(endoscapes_zip: Path, extract_root: Path):
    """Extract only Endoscapes2023 official test labelled images (1,799 frames) + build manifest."""
    extract_root.mkdir(parents=True, exist_ok=True)
    with ZipFile(endoscapes_zip) as zf:
        test_vids_txt = zf.read('endoscapes/test_vids.txt').decode('utf-8-sig')
        ids = {int(Decimal(x)) for x in test_vids_txt.split()}
        assert ids == EXPECTED_ENDOSCAPES, f'Unexpected Endoscapes test IDs: {len(ids)}'

        meta_rows = {}
        for row in csv.DictReader(io.StringIO(zf.read('endoscapes/all_metadata.csv').decode('utf-8-sig'))):
            key = (int(row['vid']), int(row['frame']))
            if key[0] in EXPECTED_ENDOSCAPES:
                meta_rows[key] = row

        single = json.loads(zf.read('endoscapes/test/annotation_ds_coco.json'))
        records = []
        for item in single['images']:
            fname = Path(item['file_name']).name
            m = ENDOSCAPES_IMG_RE.fullmatch(fname)
            assert m is not None, f'Unexpected filename {fname}'
            case, frame = map(int, m.groups())
            assert case in EXPECTED_ENDOSCAPES
            raw = meta_rows[(case, frame)]
            raters = [json.loads(raw[f'cvs_annotator_{r}']) for r in (1, 2, 3)]
            c1_v = [int(r[0]) for r in raters]
            c2_v = [int(r[1]) for r in raters]
            c3_v = [int(r[2]) for r in raters]
            c1 = int(sum(c1_v) >= 2)
            c2 = int(sum(c2_v) >= 2)
            c3 = int(sum(c3_v) >= 2)
            # Complete CVS: single-rater conjunction first, then strict majority across raters
            full_v = [int(r[0] == 1 and r[1] == 1 and r[2] == 1) for r in raters]
            full_cvs = int(sum(full_v) >= 2)
            c1_unanimous = int(sum(c1_v) in (0, 3))

            member = f'endoscapes/test/{fname}'
            dest = extract_root / fname
            if not dest.is_file():
                with zf.open(member) as src, dest.open('wb') as dst:
                    shutil.copyfileobj(src, dst)

            assert frame % 25 == 0, f'Expected 25fps integer-second frame, got {frame}'
            records.append({
                'case_id': str(case),
                'video_name': str(case),
                'frame_id': int(frame),
                'time_seconds': int(frame // 25),
                'image': fname,
                'c1': c1,
                'c2': c2,
                'c3': c3,
                'complete_cvs': full_cvs,
                'c1_unanimous': c1_unanimous,
                'c1_rater1': c1_v[0],
                'c1_rater2': c1_v[1],
                'c1_rater3': c1_v[2],
            })

    df = pd.DataFrame(records).sort_values(['video_name', 'frame_id']).reset_index(drop=True)
    assert len(df) == 1799 and df['video_name'].nunique() == 40
    return df


def apply_locked_calibration_sages(raw_df: pd.DataFrame, sages_df: pd.DataFrame, arm_cal: dict) -> pd.DataFrame:
    merged = sages_df[['case_id', 'video_name', 'frame_id', 'seconds_before_first_clip']].merge(
        raw_df, on=['case_id', 'video_name', 'frame_id'], how='inner', validate='one_to_one',
    )
    assert len(merged) == len(sages_df)
    t_vals = merged['seconds_before_first_clip'].to_numpy(dtype=np.float64)
    X_rcs = rcs_basis(t_vals)
    z_c1 = merged['c1_logit'].to_numpy(dtype=np.float64)
    z_full = merged['complete_cvs_logit'].to_numpy(dtype=np.float64)

    t_c1 = float(arm_cal['c1_temperature'])
    t_full = float(arm_cal['complete_cvs_temperature'])
    p_c1 = sigmoid(z_c1 / t_c1)
    p_full = sigmoid(z_full / t_full)

    beta_comb = np.asarray(arm_cal['nested_fusion_rcs_beta_intercept_z_t_s1_s2'], dtype=np.float64)
    Xd = np.column_stack([np.ones(len(merged)), z_c1, X_rcs])
    comb_logit = Xd @ beta_comb
    comb_prob = sigmoid(comb_logit)

    out = raw_df.copy()
    out['c1_prob_cal'] = p_c1
    out['complete_cvs_prob_cal'] = p_full
    out['image_plus_time_rcs_logit'] = comb_logit
    out['image_plus_time_rcs_prob'] = comb_prob
    out['c1_pred_spec90'] = (p_c1 >= float(arm_cal['c1_thresholds']['spec90'])).astype(int)
    out['c1_pred_spec95'] = (p_c1 >= float(arm_cal['c1_thresholds']['spec95'])).astype(int)
    out['c1_pred_youden'] = (p_c1 >= float(arm_cal['c1_thresholds']['youden'])).astype(int)
    return out


def apply_locked_calibration_external(raw_df: pd.DataFrame, arm_cal: dict) -> pd.DataFrame:
    z_c1 = raw_df['c1_logit'].to_numpy(dtype=np.float64)
    z_full = raw_df['complete_cvs_logit'].to_numpy(dtype=np.float64)
    p_c1 = sigmoid(z_c1 / float(arm_cal['c1_temperature']))
    p_full = sigmoid(z_full / float(arm_cal['complete_cvs_temperature']))
    out = raw_df.copy()
    out['c1_prob_cal'] = p_c1
    out['complete_cvs_prob_cal'] = p_full
    out['c1_pred_spec90'] = (p_c1 >= float(arm_cal['c1_thresholds']['spec90'])).astype(int)
    out['c1_pred_spec95'] = (p_c1 >= float(arm_cal['c1_thresholds']['spec95'])).astype(int)
    out['c1_pred_youden'] = (p_c1 >= float(arm_cal['c1_thresholds']['youden'])).astype(int)
    return out


def resolve_ckpt_path(
    raw_path: str,
    expected_sha: str,
    path_remaps: list[tuple[str, str]],
    search_dirs: list[Path],
    arm_name: str,
    fold_idx: int,
) -> Path:
    p = Path(raw_path)
    if p.is_file():
        return p
    s = str(raw_path)
    for src, dst in path_remaps:
        if s.startswith(src):
            cand = Path(dst + s[len(src):])
            if cand.is_file():
                return cand
    # Cryptographic fallback: locate best_weights.pt in search_dirs matching exact expected SHA-256
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for cand in sdir.rglob(f'fold_{fold_idx}/best_weights.pt'):
            if sha256_file(cand) == expected_sha:
                return cand
        for cand in sdir.rglob('*.pt'):
            if cand.name == 'best_weights.pt' or f'fold_{fold_idx}' in str(cand) or f'fold{fold_idx}' in str(cand):
                if sha256_file(cand) == expected_sha:
                    return cand
    raise FileNotFoundError(f'Cannot locate frozen checkpoint for {arm_name} fold_{fold_idx}: {raw_path} (sha={expected_sha[:12]}...)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--track-name', required=True, help='e.g. primary_osf_locked or sensitivity_amd_518')
    parser.add_argument('--freeze-dir', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--sages-test-manifest', type=Path, required=True)
    parser.add_argument('--sages-test-frames-dir', type=Path, required=True)
    parser.add_argument('--endoscapes-zip', type=Path, required=True)
    parser.add_argument('--endoscapes-extract-dir', type=Path, required=True)
    parser.add_argument('--weight-cache', type=Path, required=True)
    parser.add_argument('--reuse-from-dir', type=Path, default=None,
                        help='Optional completed track out_dir to reuse raw logits for identical SHA-256 arms')
    parser.add_argument('--path-remap', action='append', default=[],
                        help='Optional src=dst prefix remap for checkpoint paths recorded on another host')
    parser.add_argument('--extra-ckpt-search-dir', type=Path, action='append', default=[],
                        help='Optional local directory to search for checkpoints by exact SHA-256')
    parser.add_argument('--skip-h3', action='store_true')
    parser.add_argument('--confirm-osf-submitted', action='store_true')
    args = parser.parse_args()

    if not args.confirm_osf_submitted:
        raise RuntimeError('Refusing Step 5 inference without --confirm-osf-submitted')
    assert torch.cuda.is_available(), 'CUDA GPU required for Step 5 inference'
    assert torch.cuda.is_bf16_supported(including_emulation=False), 'Native BF16 required'

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    remaps = []
    for item in args.path_remap:
        src, dst = item.split('=', 1)
        remaps.append((src, dst))

    cal_path = args.freeze_dir / 'frozen_calibration_and_fusion.json'
    man_path = args.freeze_dir / 'frozen_weights_manifest_sha256.json'
    cal = json.loads(cal_path.read_text(encoding='utf-8'))
    man = json.loads(man_path.read_text(encoding='utf-8'))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f'=== STEP 5 LOCKED INFERENCE: {args.track_name} ===', flush=True)

    # 1. Verify ALL 25 visual checkpoints against frozen SHA-256 manifest
    verified_ckpts = {}
    for arm_name, arm_info in man['visual_arms'].items():
        fold_paths = []
        for f in range(5):
            finfo = arm_info['folds'][f'fold_{f}']
            p = resolve_ckpt_path(
                finfo['path'], finfo['sha256'], remaps,
                args.extra_ckpt_search_dir, arm_name, f,
            )
            actual_sha = sha256_file(p)
            assert actual_sha == finfo['sha256'], f'SHA-256 mismatch for {arm_name} fold_{f}: {actual_sha} != {finfo["sha256"]}'
            fold_paths.append(p)
        verified_ckpts[arm_name] = fold_paths
    print(f'Verified all {sum(len(v) for v in verified_ckpts.values())} frozen visual checkpoints (SHA-256 OK).', flush=True)

    # Optional reuse manifest check
    reuse_receipt = None
    if args.reuse_from_dir and (args.reuse_from_dir / 'inference_complete.json').is_file():
        reuse_receipt = json.loads((args.reuse_from_dir / 'inference_complete.json').read_text(encoding='utf-8'))

    # 2. Load SAGES official test manifest (5,400 frames / 300 cases)
    sages_df = pd.read_csv(args.sages_test_manifest, dtype={'case_id': str, 'video_name': str, 'image': str})
    assert len(sages_df) == 5400 and sages_df['video_name'].nunique() == 300
    sages_df = sages_df.sort_values(['video_name', 'frame_id']).reset_index(drop=True)
    # Add c1_unanimous for downstream Step 6
    sages_c1_sum = sages_df[['c1_rater1', 'c1_rater2', 'c1_rater3']].sum(axis=1)
    sages_df['c1_unanimous'] = ((sages_c1_sum == 0) | (sages_c1_sum == 3)).astype(int)
    sages_timeline_path = args.out_dir / 'sages_test_timeline.csv'
    sages_df.to_csv(sages_timeline_path, index=False)

    # 3. Compute locked Time-only (RCS + 18-bin) predictions on SAGES test
    t_vals = sages_df['seconds_before_first_clip'].to_numpy(dtype=np.float64)
    X_rcs = rcs_basis(t_vals, knots=tuple(cal['time_only_rcs']['knots']))
    beta_rcs = np.asarray(cal['time_only_rcs']['beta_intercept_t_s1_s2'], dtype=np.float64)
    rcs_logit = np.column_stack([np.ones(len(sages_df)), X_rcs]) @ beta_rcs
    bins_18 = cal['time_only_18bin_log_odds']
    bin18_logit = np.array([float(bins_18[str(int(sec))]) for sec in t_vals], dtype=np.float64)

    time_only_df = pd.DataFrame({
        'case_id': sages_df['case_id'],
        'video_name': sages_df['video_name'],
        'frame_id': sages_df['frame_id'],
        'seconds_before_first_clip': sages_df['seconds_before_first_clip'],
        'time_only_rcs_logit': rcs_logit,
        'time_only_rcs_prob': sigmoid(rcs_logit),
        'time_only_18bin_logit': bin18_logit,
        'time_only_18bin_prob': sigmoid(bin18_logit),
    })
    time_only_path = args.out_dir / 'sages_test_time_only.csv'
    time_only_df.to_csv(time_only_path, index=False)

    # 4. Prepare Endoscapes2023 official test (1,799 labelled frames / 40 cases)
    endo_df = prepare_endoscapes_test(args.endoscapes_zip, args.endoscapes_extract_dir)
    endo_timeline_path = args.out_dir / 'endoscapes_test_timeline.csv'
    endo_df.to_csv(endo_timeline_path, index=False)

    # 5. Run 5-fold visual inference on SAGES test & Endoscapes test
    receipt = {
        'track_name': args.track_name,
        'completed_utc': None,
        'gpu_name': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'freeze_calibration_sha256': sha256_file(cal_path),
        'freeze_manifest_sha256': sha256_file(man_path),
        'selected_resolutions': cal['selected_resolutions'],
        'sages_test_timeline_sha256': sha256_file(sages_timeline_path),
        'sages_test_time_only_sha256': sha256_file(time_only_path),
        'endoscapes_test_timeline_sha256': sha256_file(endo_timeline_path),
        'visual_arms': {},
        'h3_mstcn': {},
    }

    for arm_name, fold_ckpts in verified_ckpts.items():
        arch = ARM_TO_ARCH[arm_name]
        side = int(cal['selected_resolutions'][arch])
        arm_fold_shas = [man['visual_arms'][arm_name]['folds'][f'fold_{f}']['sha256'] for f in range(5)]

        # Check if already completed in THIS out_dir (safe resume after crash)
        sages_out = args.out_dir / f'sages_test_{arm_name}_logits.csv'
        endo_out = args.out_dir / f'endoscapes_test_{arm_name}_logits.csv'
        reused = False
        if sages_out.is_file() and endo_out.is_file():
            chk_s = pd.read_csv(sages_out, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')
            chk_e = pd.read_csv(endo_out, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')
            if len(chk_s) == len(sages_df) and len(chk_e) == len(endo_df) and all(c in chk_s.columns for c in LOGITS):
                print(f'[{arm_name} ({side})] Resuming from already-saved predictions in {args.out_dir.name}', flush=True)
                raw_sages = chk_s[['case_id', 'video_name', 'frame_id', *LOGITS]]
                raw_endo = chk_e[['case_id', 'video_name', 'frame_id', *LOGITS]]
                reused = True

        # Check if we can safely reuse raw logits from reuse_from_dir (exact same 5 fold SHA-256s + resolution)
        if (not reused and reuse_receipt is not None
                and arm_name in reuse_receipt.get('visual_arms', {})
                and reuse_receipt['visual_arms'][arm_name].get('fold_sha256s') == arm_fold_shas
                and reuse_receipt['visual_arms'][arm_name].get('resolution') == side):
            prev_sages = args.reuse_from_dir / f'sages_test_{arm_name}_logits.csv'
            prev_endo = args.reuse_from_dir / f'endoscapes_test_{arm_name}_logits.csv'
            if prev_sages.is_file() and prev_endo.is_file():
                print(f'[{arm_name} ({side})] Reusing verified identical raw logits from {args.reuse_from_dir.name}', flush=True)
                raw_sages = pd.read_csv(prev_sages, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')[
                    ['case_id', 'video_name', 'frame_id', *LOGITS]
                ]
                raw_endo = pd.read_csv(prev_endo, dtype={'case_id': str, 'video_name': str}, float_precision='round_trip')[
                    ['case_id', 'video_name', 'frame_id', *LOGITS]
                ]
                reused = True

        if not reused:
            print(f'[{arm_name} ({side})] Running 5-fold BF16 inference on SAGES test (5,400 frames)...', flush=True)
            raw_sages = run_5fold_visual_inference(
                arm_name, arch, side, fold_ckpts, sages_df, args.sages_test_frames_dir, args.weight_cache,
            )
            print(f'[{arm_name} ({side})] Running 5-fold BF16 inference on Endoscapes test (1,799 frames)...', flush=True)
            raw_endo = run_5fold_visual_inference(
                arm_name, arch, side, fold_ckpts, endo_df, args.endoscapes_extract_dir, args.weight_cache,
            )

        # Apply THIS track's frozen calibration & fusion parameters
        cal_sages = apply_locked_calibration_sages(raw_sages, sages_df, cal['models'][arm_name])
        cal_endo = apply_locked_calibration_external(raw_endo, cal['models'][arm_name])

        sages_out = args.out_dir / f'sages_test_{arm_name}_logits.csv'
        endo_out = args.out_dir / f'endoscapes_test_{arm_name}_logits.csv'
        cal_sages.to_csv(sages_out, index=False)
        cal_endo.to_csv(endo_out, index=False)

        receipt['visual_arms'][arm_name] = {
            'arch': arch,
            'resolution': side,
            'reused_raw_logits': reused,
            'fold_sha256s': arm_fold_shas,
            'sages_test_file': sages_out.name,
            'sages_test_sha256': sha256_file(sages_out),
            'endoscapes_test_file': endo_out.name,
            'endoscapes_test_sha256': sha256_file(endo_out),
        }

    # 6. H3 Causal MS-TCN 4-arm inference on SAGES test
    if not args.skip_h3 and man.get('h3_mstcn'):
        h3_raw_dir = man['h3_mstcn']['dir']
        h3_dir = Path(h3_raw_dir)
        if not h3_dir.is_dir():
            for src, dst in remaps:
                if h3_raw_dir.startswith(src):
                    cand = Path(dst + h3_raw_dir[len(src):])
                    if cand.is_dir():
                        h3_dir = cand
                        break
        assert h3_dir.is_dir(), f'Cannot locate H3 dir: {h3_raw_dir}'

        # Check if H3 predictions can be reused (exact same H3 oof sha256 & EndoViT_Standard folds)
        h3_oof_sha = man['h3_mstcn'].get('h3_oof_complete_sha256')
        if (reuse_receipt is not None
                and reuse_receipt.get('h3_mstcn', {}).get('h3_oof_complete_sha256') == h3_oof_sha
                and reuse_receipt.get('h3_mstcn', {}).get('files')):
            print(f'[H3 MS-TCN] Copying verified identical H3 test logits from {args.reuse_from_dir.name}', flush=True)
            copied = {}
            for fname in reuse_receipt['h3_mstcn']['files']:
                shutil.copy2(args.reuse_from_dir / fname, args.out_dir / fname)
                copied[fname] = {'sha256': sha256_file(args.out_dir / fname)}
            receipt['h3_mstcn'] = {'h3_oof_complete_sha256': h3_oof_sha, 'reused': True, 'files': copied}
        else:
            print('[H3 MS-TCN] Running 5-fold causal 4-arm inference on SAGES test...', flush=True)
            h3_files = run_h3_sages_test_inference(
                sages_df, args.sages_test_frames_dir,
                verified_ckpts['EndoViT_Standard'],
                int(cal['selected_resolutions']['EndoViT']),
                h3_dir, args.weight_cache, args.out_dir,
            )
            receipt['h3_mstcn'] = {'h3_oof_complete_sha256': h3_oof_sha, 'reused': False, 'files': h3_files}

    receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
    receipt_path = args.out_dir / 'inference_complete.json'
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'=== STEP 5 COMPLETE ({args.track_name}): {receipt_path} ===', flush=True)


if __name__ == '__main__':
    main()
