"""Exploratory EndoViT Image-only arm with fit-only global C1 class weighting.

Matches the exact post-clipping positive and negative total C1 weights of
03b_train_5fold_debias.py within each fitting subset (448 inner / 560 outer),
while holding class weights constant across all 18 time points.
"""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib.util
import io
import json
import logging
import math
import os
from pathlib import Path
import random
import shutil
import stat
import tempfile
import time


PROJECT = Path('/content/drive/MyDrive/CVS_Audit_v2')
TRAINING = PROJECT / '04_training'
BENCHMARK_SHA256 = 'd0fca84864dd20a213c9b291057ff22836e0b9e886faa7f474a2dd55acd8838d'
BASELINE_SHA256 = 'b5bbabe024b53bc41328e1c7e8689f6abc9650f9860c9775a80c658f6ee76238'
DEBIAS_SHA256 = '3efb1c37775ab2066fa2f4869a81eb23ad1c5b3b48b366e8324095172065f424'
MODELS = ('EndoViT',)
TIME = 'seconds_before_first_clip'
TIME_GRID = tuple(range(5, 91, 5))
BUNDLE = ('best_weights.pt', 'epoch_history.csv', 'val_logits.csv', 'run_config.json', 'train.log')
VAL_AUROCS = ('val_c1_auroc', 'val_c2_auroc', 'val_c3_auroc', 'val_full_cvs_auroc')


def parse_folds(value):
    parts = value.split(',')
    if not parts or any(part not in ('0', '1', '2', '3', '4') for part in parts) or len(set(parts)) != len(parts):
        raise argparse.ArgumentTypeError('Use unique fold numbers 0 to 4, e.g. 0,1')
    return tuple(map(int, parts))


def load_source(path, name, expected=None):
    assert path.is_relative_to(PROJECT) and 'test' not in {p.lower() for p in path.parts}
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        assert not stat.S_ISLNK(current.lstat().st_mode), f'Unexpected symlink: {current.name}'
    assert path.is_file()
    payload = path.read_bytes()
    fingerprint = hashlib.sha256(payload).hexdigest()
    if expected is not None and fingerprint != expected:
        raise ValueError(f'Unreviewed dependency: {path.name}')
    module = importlib.util.module_from_spec(importlib.util.spec_from_file_location(name, path))
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module, fingerprint


def prepare_dev(b, work, pd, np):
    inputs = b.load_dev_inputs()
    train, validation, names = b.load_fold_rows(inputs, pd, np)
    rows = pd.concat([train, validation], ignore_index=True).sort_values(b.KEYS).reset_index(drop=True)
    root = b.stage_images(inputs['train_tar'], work, names)
    return inputs, rows, root


def split_fold(rows, fold, b):
    train = rows.loc[rows.fold.ne(fold)].reset_index(drop=True)
    val = rows.loc[rows.fold.eq(fold)].reset_index(drop=True)
    assert len(train) == 10080 and train.video_name.nunique() == 560
    assert len(val) == 2520 and val.video_name.nunique() == 140
    assert set(train.video_name).isdisjoint(val.video_name)
    assert all(val[column].nunique() == 2 for column in ('c1', 'complete_cvs'))
    return train, val


def signature(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def export_file(source, dest, b):
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f'.{dest.name}.', delete=False) as stream:
        partial = Path(stream.name)
    try:
        with source.open('rb') as incoming, partial.open('wb') as outgoing:
            shutil.copyfileobj(incoming, outgoing, length=8 * 1024 * 1024)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        expected = b.digest(source)
        assert b.digest(partial) == expected
        os.replace(partial, dest)
        assert b.digest(dest) == expected
    finally:
        partial.unlink(missing_ok=True)


def read_logits(path, keys, b, pd, np):
    data = pd.read_csv(path, dtype={'video_name': str}, float_precision='round_trip')
    assert list(data) == b.KEYS + b.LOGITS
    assert data[b.KEYS].equals(keys.reset_index(drop=True))
    assert np.isfinite(data[b.LOGITS].to_numpy(dtype=float)).all()
    return data


def fold_bundle(fold):
    return BUNDLE + (f'fold{fold}_global_weights.csv',)


def valid_fold(directory, validation, expected_signature, b, pd, np):
    receipt = json.loads(b.safe_file(directory / 'fold_complete.json', TRAINING).read_text(encoding='utf-8'))
    assert receipt['signature'] == expected_signature and receipt['fold'] == int(validation.fold.iloc[0])
    assert set(receipt['files']) == set(fold_bundle(receipt['fold']))
    for name, expected in receipt['files'].items():
        assert b.digest(b.safe_file(directory / name, TRAINING)) == expected
    return read_logits(directory / 'val_logits.csv', validation[b.KEYS], b, pd, np)


@contextmanager
def exclusive_run(path, run_id):
    path.mkdir(parents=True, exist_ok=True)
    lock = path / '.active_run'
    lock.mkdir()
    try:
        (lock / 'owner.txt').write_text(run_id + '\n', encoding='utf-8')
        yield
    finally:
        (lock / 'owner.txt').unlink(missing_ok=True)
        lock.rmdir()


@contextmanager
def gpu_session(kind, args):
    if not args.confirm_gpu:
        raise RuntimeError('Explicit --confirm-gpu is required after review')
    if not any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('GPU session required. Existing CPU session is left active.')
    from google.colab import runtime
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    log_stream = io.StringIO()
    log = logging.getLogger(f'cvs_{kind}_{run_id}')
    log.setLevel(logging.INFO)
    for stream in (None, log_stream):
        handler = logging.StreamHandler(stream)
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        log.addHandler(handler)
    config = {'id': run_id, 'kind': kind, 'args': vars(args).copy(), 'status': 'STARTING'}
    out = TRAINING / kind / 'runs'
    try:
        from google.colab import drive
        if not PROJECT.is_dir():
            drive.mount('/content/drive')
        assert PROJECT.is_dir()
        out.mkdir(parents=True, exist_ok=True)
        dependency = PROJECT / '03_benchmarks/02_benchmark.py'
        b, benchmark_sha = load_source(dependency, 'cvs_benchmark_reviewed', BENCHMARK_SHA256)
        _, baseline_sha = load_source(TRAINING / '03_train_5fold.py', 'cvs_frozen_visual', BASELINE_SHA256)
        _, debias_sha = load_source(TRAINING / '03b_train_5fold_debias.py', 'cvs_frozen_debias', DEBIAS_SHA256)
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        import importlib.metadata
        for name, version in b.VERSIONS.items():
            assert importlib.metadata.version(name) == version, f'Requires {name}=={version}'
        import numpy as np
        import pandas as pd
        from sklearn.metrics import roc_auc_score
        import torch
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        assert torch.cuda.is_bf16_supported(including_emulation=False)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
        config.update(status='RUNNING', gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      benchmark_sha256=benchmark_sha, baseline_sha256=baseline_sha,
                      debias_sha256=debias_sha, cuda=torch.version.cuda,
                      deterministic_algorithms_warn_only=True)
        b.json_publish(out / f'run_config_{run_id}.json', config)
        yield b, torch, np, pd, roc_auc_score, config, log, log_stream
        config['status'] = 'COMPLETE'
    except BaseException as exc:
        config.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                      error=f'{type(exc).__name__}: {exc}')
        log.exception('Run did not finish')
        raise
    finally:
        log.info('Synchronizing the run record before requesting runtime release')
        config['ended_utc'] = datetime.now(timezone.utc).isoformat()
        try:
            if PROJECT.is_dir():
                try:
                    write_record(out / f'train_{run_id}.log', log_stream.getvalue())
                finally:
                    write_record(out / f'run_config_{run_id}.json', json.dumps(config, ensure_ascii=False, indent=2) + '\n')
            else:
                log.error('Drive is unavailable. The notebook output retains the error.')
        finally:
            runtime.unassign()


def write_record(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        scratch = Path(stream.name)
        stream.write(contents)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.replace(scratch, path)
        assert path.read_text(encoding='utf-8') == contents
    finally:
        scratch.unlink(missing_ok=True)


def inner_split(train, seed, np):
    cases = train.groupby('video_name', sort=True).c1.agg(['mean', 'size'])
    assert len(cases) == 560 and cases['size'].eq(18).all()
    assert cases['mean'].between(0, 1).all()
    strata = list(cases.groupby(np.ceil(4 * cases['mean']), sort=True))
    quotas = [len(group) // 5 for _, group in strata]
    remainders = sorted(range(len(strata)), key=lambda i: (-(len(strata[i][1]) % 5), i))
    for index in remainders[:112 - sum(quotas)]:
        quotas[index] += 1
    rng = np.random.default_rng(seed)
    selected = {case for (_, group), quota in zip(strata, quotas, strict=True)
                for case in rng.choice(group.index.to_numpy(), quota, replace=False)}
    mask = train.video_name.isin(selected)
    fit = train.loc[~mask].reset_index(drop=True)
    hold = train.loc[mask].reset_index(drop=True)
    assert len(selected) == hold.video_name.nunique() == 112 and fit.video_name.nunique() == 448
    assert len(fit) == 8064 and len(hold) == 2016
    assert set(fit.video_name).isdisjoint(hold.video_name)
    assert hold.c1.nunique() == 2, 'Inner C1 AUROC requires both classes'
    return fit, hold


def fit_time_ipw_reference(rows, maximum, stage):
    """Exact replica of 03b_train_5fold_debias.fit_time_ipw for total-mass matching."""
    keys = ['video_name', 'frame_id']
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError('IPW cap must be finite and positive')
    if (rows[keys + [TIME, 'c1']].isna().any().any()
            or rows.duplicated(keys).any()
            or not rows.c1.isin((0, 1)).all()
            or set(rows[TIME]) != set(TIME_GRID)
            or not rows.groupby(keys[:1])[TIME].agg(['size', 'nunique']).eq(len(TIME_GRID)).all().all()):
        raise ValueError('Fit rows must contain one binary C1 label per case and locked time point')

    table = rows.groupby(TIME, sort=True).c1.agg(n_positive='sum', n='size').reset_index()
    table['n_negative'] = table['n'] - table.n_positive
    table['p_positive'] = table.n_positive / table['n']
    table['overlap'] = table.n_positive.gt(0) & table.n_negative.gt(0)
    total = 0.0
    for label, count in (('positive', 'n_positive'), ('negative', 'n_negative')):
        raw = 0.5 * table['n'] / table[count].where(table[count].gt(0))
        table[f'{label}_weight_raw'] = raw
        table[f'{label}_weight_clipped'] = raw.clip(upper=maximum)
        table[f'{label}_clipped'] = raw.gt(maximum)
        total += (table[count] * table[f'{label}_weight_clipped'].fillna(0)).sum()
    mean = total / len(rows)
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError('IPW normalization must be finite and positive')
    table['normalization_mean'] = mean
    table['ipw_cap_before_normalization'] = maximum
    for label in ('positive', 'negative'):
        table[f'{label}_weight'] = table[f'{label}_weight_clipped'] / mean
    positive_mass = table.n_positive * table.positive_weight.fillna(0)
    negative_mass = table.n_negative * table.negative_weight.fillna(0)
    table['weighted_positive_rate'] = positive_mass / (positive_mass + negative_mass)
    table.insert(0, 'stage', stage)
    lookup = table.set_index(TIME)
    weights = {
        (case, frame): float(lookup.at[t, 'positive_weight' if outcome else 'negative_weight'])
        for case, frame, t, outcome in rows[keys + [TIME, 'c1']].itertuples(index=False, name=None)
    }
    if not math.isclose(math.fsum(weights.values()) / len(weights), 1.0, rel_tol=1e-12):
        raise ValueError('IPW row weights do not have mean 1')
    return weights, table


def fit_global_class_weights(rows, maximum, stage):
    """Fit time-invariant C1 class weights matching post-clip IPW total class masses."""
    keys = ['video_name', 'frame_id']
    ipw_weights, ipw_table = fit_time_ipw_reference(rows, maximum, stage)
    n_pos = int(rows.c1.eq(1).sum())
    n_neg = int(rows.c1.eq(0).sum())
    if n_pos <= 0 or n_neg <= 0:
        raise ValueError('Global class weighting requires both positive and negative C1 frames')
    w_pos_total = math.fsum(
        ipw_weights[(case, frame)]
        for case, frame, outcome in rows[keys + ['c1']].itertuples(index=False, name=None)
        if outcome == 1
    )
    w_neg_total = math.fsum(
        ipw_weights[(case, frame)]
        for case, frame, outcome in rows[keys + ['c1']].itertuples(index=False, name=None)
        if outcome == 0
    )
    w_pos_global = w_pos_total / n_pos
    w_neg_global = w_neg_total / n_neg
    assert math.isclose(n_pos * w_pos_global, w_pos_total, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(n_neg * w_neg_global, w_neg_total, rel_tol=0.0, abs_tol=1e-12)
    weights = {
        (case, frame): float(w_pos_global if outcome else w_neg_global)
        for case, frame, outcome in rows[keys + ['c1']].itertuples(index=False, name=None)
    }
    mean_weight = math.fsum(weights.values()) / len(weights)
    assert math.isclose(mean_weight, 1.0, rel_tol=1e-12, abs_tol=1e-12), 'Global row weights do not have mean 1'
    table = ipw_table[[
        'stage', TIME, 'n', 'n_positive', 'n_negative', 'p_positive', 'overlap',
        'ipw_cap_before_normalization', 'positive_weight', 'negative_weight',
    ]].rename(columns={
        'positive_weight': 'ipw_positive_weight',
        'negative_weight': 'ipw_negative_weight',
    }).copy()
    table['fit_n_positive_total'] = n_pos
    table['fit_n_negative_total'] = n_neg
    table['ipw_total_positive_weight'] = w_pos_total
    table['ipw_total_negative_weight'] = w_neg_total
    table['global_positive_weight'] = w_pos_global
    table['global_negative_weight'] = w_neg_global
    pos_mass_t = table.n_positive * w_pos_global
    neg_mass_t = table.n_negative * w_neg_global
    table['global_weighted_positive_rate_at_t'] = pos_mass_t / (pos_mass_t + neg_mass_t)
    table['global_weighted_positive_rate_overall'] = w_pos_total / (w_pos_total + w_neg_total)
    return weights, table


def weighted_head_loss(raw, labels, row_weights, torch):
    losses = torch.nn.functional.binary_cross_entropy_with_logits(raw, labels, reduction='none')
    weight = torch.as_tensor(row_weights, device=losses.device, dtype=losses.dtype)
    return (losses[:, 0].mul(weight).mean() + losses[:, 1:].mean(dim=0).sum()) / 4


def train_epoch(model, loader, optimizer, accumulation, frames, effective_batch, torch, weights, device='cuda'):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    on_cuda = torch.device(device).type == 'cuda'
    if on_cuda:
        torch.cuda.synchronize()
    start = previous = time.perf_counter()
    waiting = loss_sum = 0.0
    count = updates = 0
    micro = effective_batch // accumulation
    assert micro * accumulation == effective_batch
    for index, (images, labels, cases, frame_ids) in enumerate(loader, 1):
        waiting += time.perf_counter() - previous
        assert len(labels) == micro
        images = images.to(device, non_blocking=on_cuda)
        labels = labels.to(device, non_blocking=on_cuda)
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=on_cuda):
            raw = model(images).float()
            assert raw.shape == labels.shape == (micro, 4)
            c1_weights = [weights[(case, frame)] for case, frame in zip(cases, frame_ids.tolist(), strict=True)]
            loss = weighted_head_loss(raw, labels, c1_weights, torch)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError('Training loss is NaN or Inf')
        (loss / accumulation).backward()
        loss_sum += value * len(labels)
        count += len(labels)
        if index % accumulation == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
        previous = time.perf_counter()
    if on_cuda:
        torch.cuda.synchronize()
    assert count == updates * effective_batch == frames and frames > 0
    return {'train_loss': loss_sum / count, 'train_seconds': round(time.perf_counter() - start, 4),
            'loader_wait_seconds': round(waiting, 4)}


def evaluate_epoch(model, loader, valid, b, torch, np, pd, auc, device='cuda'):
    model.eval()
    on_cuda = torch.device(device).type == 'cuda'
    if on_cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    records, scores, outcomes = [], [], []
    loss_sum = 0.0
    with torch.inference_mode(), torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=on_cuda):
        for images, labels, names, frames in loader:
            raw = model(images.to(device, non_blocking=on_cuda)).float()
            assert raw.shape == labels.shape == (len(names), 4)
            loss_sum += torch.nn.functional.binary_cross_entropy_with_logits(
                raw, labels.to(device, non_blocking=on_cuda), reduction='sum').item()
            records.extend(zip(names, frames.tolist(), strict=True))
            scores.append(raw.cpu().numpy())
            outcomes.append(labels.numpy())
    if on_cuda:
        torch.cuda.synchronize()
    keys = pd.DataFrame(records, columns=b.KEYS)
    raw = np.concatenate(scores)
    actual = np.concatenate(outcomes)
    assert len(keys) == len(valid) and not keys.duplicated(b.KEYS).any() and keys.equals(valid[b.KEYS])
    assert np.array_equal(actual, valid[b.TARGETS].to_numpy())
    assert math.isfinite(loss_sum) and np.isfinite(raw).all()
    metrics = {'val_loss': loss_sum / actual.size, 'val_seconds': round(time.perf_counter() - start, 4)}
    for column, target, score in zip(VAL_AUROCS, actual.T, raw.T, strict=True):
        metrics[column] = float(auc(target, score)) if np.unique(target).size == 2 else None
    return pd.concat([keys, pd.DataFrame(raw, columns=b.LOGITS)], axis=1), metrics


def patience_reached(epoch, best_epoch, patience):
    return patience is not None and epoch - best_epoch >= patience


def fit_attempt(args, b, torch, np, pd, auc, train, val, image_root, work, micro, log, weight_root, fit_bundle):
    from torchvision import transforms

    torch.cuda.reset_peak_memory_stats()
    spec = b.MODEL_SPECS[args.model]
    fold = int(val.fold.iloc[0])
    inner_fit, inner_val, inner_weights, refit_weights = fit_bundle
    assert set(inner_val.video_name).isdisjoint(val.video_name)
    accum = b.EFFECTIVE_BATCH // micro
    assert micro * accum == b.EFFECTIVE_BATCH
    augmentation = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
    ])

    def fresh_model():
        random.seed(b.SEED)
        np.random.seed(b.SEED)
        torch.manual_seed(b.SEED)
        torch.cuda.manual_seed_all(b.SEED)
        model = b.make_model(args.model, args.resolution, torch, weight_root).to('cuda')
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                      weight_decay=args.weight_decay, foreach=False)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        return model, optimizer, schedule

    def loader(rows, shuffle):
        return b.make_loader(rows, image_root, spec, args.resolution, micro, torch, shuffle=shuffle,
                             transform=augmentation if shuffle else None, seed=b.SEED + fold)

    history = []
    best_auc = -math.inf
    checkpoint = work / 'best_weights.pt'
    model, optimizer, schedule = fresh_model()
    tr, va = loader(inner_fit, True), loader(inner_val, False)
    for epoch in range(1, args.epochs + 1):
        lr = optimizer.param_groups[0]['lr']
        trained = train_epoch(model, tr, optimizer, accum, len(inner_fit), b.EFFECTIVE_BATCH, torch, inner_weights)
        schedule.step()
        _, validated = evaluate_epoch(model, va, inner_val, b, torch, np, pd, auc)
        c1 = validated['val_c1_auroc']
        assert c1 is not None and math.isfinite(c1)
        best = c1 > best_auc
        if best:
            best_auc, best_epoch = c1, epoch
        stop = patience_reached(epoch, best_epoch, args.patience)
        row = {'stage': 'inner_selection', 'epoch': epoch, 'lr': lr, **trained, **validated,
               'best_so_far': best, 'early_stop': stop,
               'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
               'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        history.append(row)
        log.info('inner epoch=%s %s', epoch, row)
        if stop:
            break
    del model, optimizer, schedule, tr, va
    b.cleanup_cuda(torch)
    model, optimizer, schedule = fresh_model()
    tr, va = loader(train, True), loader(val, False)
    for epoch in range(1, best_epoch + 1):
        lr = optimizer.param_groups[0]['lr']
        trained = train_epoch(model, tr, optimizer, accum, len(train), b.EFFECTIVE_BATCH, torch, refit_weights)
        schedule.step()
        row = {'stage': 'outer_refit', 'epoch': epoch, 'lr': lr, **trained,
               'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
               'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30}
        history.append(row)
        log.info('refit epoch=%s %s', epoch, row)
    torch.save({k: t.detach().cpu() for k, t in model.state_dict().items()}, checkpoint)
    best_logits, validated = evaluate_epoch(model, va, val, b, torch, np, pd, auc)
    history.append({'stage': 'outer_validation_once', 'epoch': best_epoch, **validated})
    log.info('outer validation epoch=%s %s', best_epoch, validated)
    return checkpoint, best_logits, pd.DataFrame(history), best_epoch


def train_fold(args, directory, train, val, image_root, b, torch, np, pd, auc, run, log, stream, recipe, weight_root):
    start = stream.tell()
    fold = int(val.fold.iloc[0])
    recipe_sha = signature(recipe)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / 'fold_complete.json').exists():
        valid_fold(directory, val, recipe_sha, b, pd, np)
        log.info('Fold %d already complete and verified', fold)
        return
    fold_cfg = {'run_id': run['id'], 'fold': fold, 'recipe': recipe, 'signature': recipe_sha,
                'gpu': run['gpu'], 'status': 'RUNNING', 'oom_attempts': [],
                'train_cases': 560, 'train_frames': 10080, 'val_cases': 140, 'val_frames': 2520}
    try:
        inner_fit, inner_val = inner_split(train, b.SEED + fold, np)
        inner_weights, inner_table = fit_global_class_weights(inner_fit, args.ipw_max_weight, 'inner_selection')
        refit_weights, refit_table = fit_global_class_weights(train, args.ipw_max_weight, 'outer_refit')
        fit_bundle = inner_fit, inner_val, inner_weights, refit_weights
        weight_table = pd.concat([inner_table, refit_table], ignore_index=True)
        weight_table.insert(0, 'fold', fold)
        b.publish(directory / f'fold{fold}_global_weights.csv', weight_table.to_csv(index=False).encode())
        for micro in b.MICRO_BATCHES:
            with tempfile.TemporaryDirectory(dir='/content', prefix='cvs_fold_') as scratch:
                try:
                    result = fit_attempt(args, b, torch, np, pd, auc, train, val, image_root, Path(scratch), micro, log, weight_root, fit_bundle)
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not b.is_oom(exc, torch):
                        raise
                    fold_cfg['oom_attempts'].append(micro)
                    log.warning('Fold %d CUDA OOM at microbatch %d. Restarting fold with same seed', fold, micro)
                    result = None
                b.cleanup_cuda(torch)
                if result is None:
                    continue
                checkpoint, logits, history, best_epoch = result
                export_file(checkpoint, directory / 'best_weights.pt', b)
                b.publish(directory / 'epoch_history.csv', history.to_csv(index=False).encode())
                b.publish(directory / 'val_logits.csv', logits.to_csv(index=False).encode())
                read_logits(directory / 'val_logits.csv', val[b.KEYS], b, pd, np)
                fold_cfg.update(status='COMPLETE', micro_bs=micro, grad_accum=32 // micro, best_epoch=best_epoch)
                log.info('Fold %d saved best epoch %d', fold, best_epoch)
                break
        else:
            raise RuntimeError(f'Fold {fold} exhausted all CUDA microbatches')
    except BaseException as exc:
        fold_cfg.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                        error=f'{type(exc).__name__}: {exc}')
        log.exception('Fold %d incomplete', fold)
        raise
    finally:
        b.json_publish(directory / f"run_config_{run['id']}.json", fold_cfg)
        b.publish(directory / f"train_{run['id']}.log", stream.getvalue()[start:].encode())
        if fold_cfg['status'] == 'COMPLETE':
            b.json_publish(directory / 'run_config.json', fold_cfg)
            b.publish(directory / 'train.log', stream.getvalue()[start:].encode())
    receipt = {'fold': fold, 'signature': recipe_sha,
               'files': {name: b.digest(directory / name) for name in fold_bundle(fold)}}
    b.json_publish(directory / 'fold_complete.json', receipt)
    valid_fold(directory, val, recipe_sha, b, pd, np)


def assemble_oof(directory, rows, recipe_sha, b, pd, np):
    ready = [(directory / f'fold_{i}' / 'fold_complete.json').is_file() for i in range(5)]
    if not all(ready):
        return None
    shards = []
    for fold in range(5):
        val = split_fold(rows, fold, b)[1]
        shards.append(valid_fold(directory / f'fold_{fold}', val, recipe_sha, b, pd, np))
    oof = pd.concat(shards, ignore_index=True).sort_values(b.KEYS).reset_index(drop=True)
    assert len(oof) == 12600 and not oof.duplicated(b.KEYS).any()
    assert oof[b.KEYS].equals(rows[b.KEYS])
    assert not oof.isna().any().any()
    b.publish(directory / 'oof_logits.csv', oof.to_csv(index=False).encode())
    read_logits(directory / 'oof_logits.csv', rows[b.KEYS], b, pd, np)
    result = {'rows': len(oof), 'signature': recipe_sha, 'sha256': b.digest(directory / 'oof_logits.csv'),
              'fold_receipts': {str(i): b.digest(directory / f'fold_{i}/fold_complete.json') for i in range(5)}}
    b.json_publish(directory / 'oof_complete.json', result)
    return result


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError('Use a positive integer')
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--resolution', type=int, required=True)
    parser.add_argument('--folds', type=parse_folds, default=(0, 1, 2, 3, 4))
    parser.add_argument('--epochs', type=int, required=True, help='Approved maximum inner selection epochs for all folds')
    parser.add_argument('--patience', type=positive_int, help='Stop the inner search after this many epochs without an improved C1 AUROC (default: disabled)')
    parser.add_argument('--learning-rate', type=float, required=True, help='Approved AdamW learning rate')
    parser.add_argument('--weight-decay', type=float, required=True, help='Approved AdamW weight decay')
    parser.add_argument('--weight-mode', choices=('global_match_ipw',), default='global_match_ipw')
    parser.add_argument('--ipw-max-weight', type=float, default=10.0)
    parser.add_argument('--confirm-gpu', action='store_true')
    args = parser.parse_args(argv)
    if not __debug__ or args.epochs < 1 or not (0 < args.learning_rate < math.inf and 0 <= args.weight_decay < math.inf):
        parser.error('Use assertions and positive finite hyperparameters (weight decay can be zero)')
    if not (0 < args.ipw_max_weight < math.inf):
        parser.error('--ipw-max-weight must be positive and finite')
    if not args.confirm_gpu:
        parser.error('GPU work requires explicit authorization')
    return args


def main():
    args = parse_args()
    with gpu_session('visual_5fold_global_weight', args) as (b, torch, np, pd, auc, run, log, stream):
        assert args.resolution in b.MODEL_SPECS[args.model]['sizes']
        with tempfile.TemporaryDirectory(dir='/content', prefix='cvs_visual_') as work:
            weight_root, cache = b.stage_weights(Path(work), [args.model])
            inputs, rows, root = prepare_dev(b, Path(work), pd, np)
            recipe = {'args': {k: v for k, v in vars(args).items() if k not in ('folds', 'confirm_gpu')},
                      'folds_sha256': b.digest(inputs['folds']), 'manifest_sha256': b.digest(inputs['manifest']),
                      'script_sha256': b.digest(Path(__file__)), 'benchmark_sha256': run['benchmark_sha256'],
                      'baseline_sha256': run['baseline_sha256'], 'debias_sha256': run['debias_sha256'],
                      'weights': cache[args.model], 'seed': b.SEED, 'batch_size': 32, 'precision': 'BF16',
                      'weight_policy': 'offline, one verified copy per file to /content',
                      'deterministic_algorithms': True, 'deterministic_algorithms_warn_only': True,
                      'augmentation_fit_only': {'horizontal_flip_p': 0.5, 'brightness': 0.1, 'contrast': 0.1, 'saturation': 0.05},
                      'schedule': {'class': 'CosineAnnealingLR', 'T_max': args.epochs, 'eta_min': 0.0,
                                   'step': 'after each epoch, same prefix in inner and refit'},
                      'gradient_checkpointing': True, 'optimizer': 'AdamW',
                      'loss': 'Equal head mean; fit-only time-invariant global C1 class weights matching post-clip IPW total class masses; unweighted validation BCE',
                      'checkpoint_selection': '112 inner validation cases stratified on C1 prevalence (zero and right-closed quartiles), seed 42 + outer fold; maximize inner C1 AUROC, earliest on ties; optional inner-only patience; refit all 560 fitting cases; score outer validation once'}
            fingerprint = signature(recipe)
            directory = TRAINING / 'visual_5fold_global_weight' / args.model / str(args.resolution) / fingerprint
            run.update(recipe=recipe, signature=fingerprint, output=str(directory))
            with exclusive_run(directory, run['id']):
                for fold in args.folds:
                    train, val = split_fold(rows, fold, b)
                    train_fold(args, directory / f'fold_{fold}', train, val, root, b, torch, np, pd, auc, run, log, stream, recipe, weight_root)
                    gc.collect()
                run['oof'] = assemble_oof(directory, rows, fingerprint, b, pd, np)


if __name__ == '__main__':
    main()
