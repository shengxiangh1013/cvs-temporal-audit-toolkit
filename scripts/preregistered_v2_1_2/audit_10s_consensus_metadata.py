"""Read-only metadata audit of 10-second C1 rater-consensus support on SAGES dev and Endoscapes test.

Zero pixel decoding, zero model inference, and strict isolation from SAGES test/.
Counts exact 10-second discordant-label pairs and contributing cases stratified by:
  - all_majority
  - both_unanimous (all valid raters agree on C1 at both early and late frames)
  - any_discordant (at least one frame has rater disagreement, e.g., 2:1)
"""
import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

import pandas as pd


SOURCE = 'https://s3.unistra.fr/camma_public/datasets/endoscapes/endoscapes.zip'
MEMBERS = (
    'endoscapes/test_vids.txt',
    'endoscapes/all_metadata.csv',
    'endoscapes/test/annotation_coco_vid.json',
    'endoscapes/test/annotation_ds_coco.json',
)
IMAGE = re.compile(r'(\d+)_(\d+)\.jpg')
EXPECTED_ENDOSCAPES = set(range(162, 202))
DIRECTIONS = ('early_positive_late_negative', 'early_negative_late_positive')
STRATA = ('all_majority', 'both_unanimous', 'any_discordant')


def _curl(arguments):
    exe = shutil.which('curl') or shutil.which('curl.exe') or 'curl'
    return subprocess.run(
        [exe, '--silent', '--show-error', '--fail', '--max-time', '90', *arguments],
        capture_output=True, check=True,
    ).stdout


class RangeArchive(io.RawIOBase):
    def __init__(self):
        headers = _curl(['--head', SOURCE]).decode('latin1')
        lengths = re.findall(r'^Content-Length:\s*(\d+)\s*$', headers, re.M | re.I)
        if len(lengths) != 1 or 'accept-ranges: bytes' not in headers.lower():
            raise ValueError('Official server must advertise byte ranges and length')
        self.size = int(lengths[0])
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if not 0 <= size <= 50 * 1024**2:
            raise ValueError('Read exceeds metadata-only request limit')
        if not size:
            return b''
        start = self.position
        end = start + size - 1
        data = _curl(['--max-filesize', str(size), '--range', f'{start}-{end}', SOURCE])
        if len(data) != size:
            raise ValueError('Byte-range response length mismatch')
        self.position += size
        return data


def _summarize_consensus_pairs(per_case_map, delta):
    """per_case_map: {case_id: {time_key: (c1_int, unanimous_bool)}}."""
    pair_counts = {s: {d: 0 for d in DIRECTIONS} for s in STRATA}
    case_sets = {s: {d: set() for d in DIRECTIONS} for s in STRATA}
    all_pairs = 0
    for case, frames in per_case_map.items():
        for t, (c1_e, u_e) in frames.items():
            later = frames.get(t + delta)
            if later is None:
                continue
            c1_l, u_l = later
            all_pairs += 1
            if c1_e == c1_l:
                continue
            direction = DIRECTIONS[0] if c1_e == 1 else DIRECTIONS[1]
            target_strata = ('all_majority', 'both_unanimous' if (u_e and u_l) else 'any_discordant')
            for s in target_strata:
                pair_counts[s][direction] += 1
                case_sets[s][direction].add(case)
    out = {'candidate_cases': len(per_case_map), 'all_exact_10s_pairs': all_pairs, 'strata': {}}
    for s in STRATA:
        union_cases = case_sets[s][DIRECTIONS[0]] | case_sets[s][DIRECTIONS[1]]
        out['strata'][s] = {
            d: {
                'eligible_pairs': pair_counts[s][d],
                'eligible_cases': len(case_sets[s][d]),
                'ci_status': (
                    'unestimable_no_cases' if len(case_sets[s][d]) == 0
                    else 'unestimable_single_case' if len(case_sets[s][d]) == 1
                    else 'estimable'
                ),
            }
            for d in DIRECTIONS
        }
        out['strata'][s]['unique_discordant_label_cases'] = len(union_cases)
        out['strata'][s]['total_discordant_label_pairs'] = (
            pair_counts[s][DIRECTIONS[0]] + pair_counts[s][DIRECTIONS[1]]
        )
    return out


def audit_endoscapes(archive_source):
    with ZipFile(archive_source) as archive:
        names = archive.namelist()
        payloads = {}
        for member in MEMBERS:
            if names.count(member) != 1 or archive.getinfo(member).file_size > 80 * 1024**2:
                raise ValueError(f'Unexpected official metadata member {member}')
            payloads[member] = archive.read(member)
    ids = {int(Decimal(x)) for x in payloads[MEMBERS[0]].decode('utf-8-sig').split()}
    if ids != EXPECTED_ENDOSCAPES:
        raise ValueError('Official Endoscapes test IDs changed')
    metadata = csv.DictReader(io.StringIO(payloads[MEMBERS[1]].decode('utf-8-sig')))
    all_rows = {}
    for row in metadata:
        key = (int(row['vid']), int(row['frame']))
        if key[0] in EXPECTED_ENDOSCAPES:
            all_rows[key] = row
    single = json.loads(payloads[MEMBERS[3]])
    per_case = defaultdict(dict)
    n_unanimous = 0
    for item in single['images']:
        match = IMAGE.fullmatch(Path(item['file_name']).name)
        case, frame = map(int, match.groups())
        raw = all_rows[(case, frame)]
        raters = [json.loads(raw[f'cvs_annotator_{r}']) for r in (1, 2, 3)]
        c1_votes = [int(r[0]) for r in raters]
        c1 = int(sum(c1_votes) >= 2)
        unanimous = sum(c1_votes) in (0, 3)
        n_unanimous += int(unanimous)
        per_case[case][frame] = (c1, unanimous)
    summary = _summarize_consensus_pairs(per_case, delta=250)
    summary.update({
        'cohort': 'Endoscapes2023_official_test',
        'labelled_frames': len(single['images']),
        'unanimous_c1_frames': n_unanimous,
        'discordant_c1_frames': len(single['images']) - n_unanimous,
        'metadata_member_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
    })
    return summary


def _extract_sages_c1_unanimous(df):
    """Detect raw C1 rater columns in locked SAGES dev manifest and verify unanimity."""
    # Pattern 1: explicit binary unanimity / agreement column
    for col in ('c1_unanimous', 'c1_all_agree'):
        if col in df.columns:
            return df[col].astype(int).astype(bool)
    # Pattern 2: per-rater C1 columns (e.g., c1_rater1/2/3 or C1_r1/r2/r3 or rater1_c1)
    rater_cols = [
        c for c in df.columns
        if re.fullmatch(r'(c1_?rater_?\d+|rater_?\d+_?c1|c1_r\d+|annotator_?\d+_?c1)', c, re.I)
    ]
    if len(rater_cols) >= 2:
        vals = df[rater_cols].apply(pd.to_numeric, errors='coerce')
        n_valid = vals.notna().sum(axis=1)
        s = vals.sum(axis=1)
        assert (n_valid >= 1).all(), 'Found SAGES frame with zero valid C1 raters'
        maj = (s > n_valid / 2.0).astype(int)
        if 'c1' in df.columns:
            assert maj.equals(df['c1'].astype(int)), 'Raw rater majority disagrees with locked c1'
        return (s == 0) | (s == n_valid)
    # Pattern 3: vote sum + valid rater count columns (e.g., c1_pos_votes / c1_valid_raters)
    vote_pairs = [
        ('c1_pos_votes', 'c1_valid_raters'),
        ('c1_votes', 'c1_n_raters'),
        ('c1_sum', 'c1_count'),
        ('c1_yes', 'c1_raters'),
    ]
    for pos_col, tot_col in vote_pairs:
        if pos_col in df.columns and tot_col in df.columns:
            s = pd.to_numeric(df[pos_col], errors='raise')
            n = pd.to_numeric(df[tot_col], errors='raise')
            return (s == 0) | (s == n)
    # Pattern 4: SAGES raw CSV with mean / fraction column (c1_mean or c1_rater_mean or C1_raw)
    for col in ('c1_mean', 'c1_rate', 'c1_fraction'):
        if col in df.columns:
            v = pd.to_numeric(df[col], errors='raise')
            return v.eq(0.0) | v.eq(1.0)
    raise ValueError(f'Could not locate raw C1 rater columns in SAGES table. Columns: {list(df.columns)}')


def audit_sages_dev(sages_csv: Path):
    if 'test' in {p.lower() for p in sages_csv.parts}:
        raise ValueError('Refusing to read any path containing test/')
    payload = sages_csv.read_bytes()
    df = pd.read_csv(io.BytesIO(payload), dtype={'video_name': str, 'case_id': str})
    case_col = 'video_name' if 'video_name' in df.columns else 'case_id'
    time_col = 'seconds_before_first_clip'
    assert len(df) == 12600 and df[case_col].nunique() == 700, f'Expected 700 cases / 12600 frames, got {df[case_col].nunique()} / {len(df)}'
    unanimous = _extract_sages_c1_unanimous(df)
    per_case = defaultdict(dict)
    for case, sec, c1, u in zip(df[case_col], df[time_col], df['c1'].astype(int), unanimous, strict=True):
        # Chronological time is -seconds_before_first_clip so early + 10s == late
        per_case[case][-int(sec)] = (int(c1), bool(u))
    summary = _summarize_consensus_pairs(per_case, delta=10)
    summary.update({
        'cohort': 'SAGES_2024_official_train_dev',
        'source_file': str(sages_csv),
        'source_sha256': hashlib.sha256(payload).hexdigest(),
        'labelled_frames': len(df),
        'unanimous_c1_frames': int(unanimous.sum()),
        'discordant_c1_frames': int((~unanimous).sum()),
    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sages-csv', type=Path, required=True)
    parser.add_argument('--endoscapes-archive', type=Path, default=None)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if any(Path('/dev').glob('nvidia[0-9]*')):
        raise RuntimeError('Run this metadata audit on a CPU-only host')
    sages_res = audit_sages_dev(args.sages_csv)
    endo_src = args.endoscapes_archive if args.endoscapes_archive and args.endoscapes_archive.is_file() else RangeArchive()
    endo_res = audit_endoscapes(endo_src)
    report = {
        'checked_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Read-only metadata audit of 10-second C1 rater-consensus support. Zero pixels, zero models, zero SAGES test/.',
        'sages_dev': sages_res,
        'endoscapes_test': endo_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
