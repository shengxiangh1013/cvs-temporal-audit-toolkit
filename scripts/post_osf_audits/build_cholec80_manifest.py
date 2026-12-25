"""Build the locked 71-case Cholec80-CVS 1 Hz manifest per Protocol v2.1.2 Section 5.2.

Rules (frozen in cholec80_cvs_boundary_prespecification_20261208.json & audit v3):
  - Exclude 6 CAMMA Endoscapes overlaps: {66, 67, 68, 70, 71, 72}
  - Exclude 3 inverted-interval cases:   {3, 6, 48}
  - Remaining candidate cases:           71
  - Anatomical mapping: Two Structures -> C1, Hepatocystic Triangle -> C2, Cystic Plate -> C3
  - Inclusive integer-second endpoints; no subsecond interpolation
  - Unlisted seconds get score 0 ONLY within Preparation or CalotTriangleDissection
  - Any second with conflicting C1 (two_structures) scores across overlapping intervals is excluded
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

import pandas as pd


WORKBOOK = Path(r'C:\Users\hsx\Downloads\Cholec80-CVS.xlsx')
WORKBOOK_SHA = 'db257831b3967e3b5da96f3a2eb4481cc8b64737c3b2aff6f00b8b93a7a92b7d'
CHOLEC80_ZIP = Path(r'D:\cholec80\cholec80.zip')
OUT_DIR = Path(r'D:\cholec80_cvs_prep')

CAMMA_OVERLAP = {66, 67, 68, 70, 71, 72}
INVERTED_CASES = {3, 6, 48}
EXCLUDED = CAMMA_OVERLAP | INVERTED_CASES
ASSESSED_PHASES = {'Preparation', 'CalotTriangleDissection'}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    assert sha256_file(WORKBOOK) == WORKBOOK_SHA, 'Cholec80-CVS.xlsx SHA-256 mismatch'
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wb = pd.read_excel(WORKBOOK)
    wb['video'] = wb['video'].astype(int)
    wb['start_s'] = wb['initial_minute'].astype(int) * 60 + wb['initial_second'].astype(int)
    wb['end_s'] = wb['final_minute'].astype(int) * 60 + wb['final_second'].astype(int)

    # Verify inverted rows are strictly inside INVERTED_CASES
    inv_vids = set(wb.loc[wb['start_s'] > wb['end_s'], 'video'].unique())
    assert inv_vids == INVERTED_CASES, f'Unexpected inverted cases: {inv_vids}'

    wb_elig = wb.loc[~wb['video'].isin(EXCLUDED)].copy()
    eligible_cases = sorted(set(range(1, 81)) - EXCLUDED)
    assert len(eligible_cases) == 71

    # Read phase annotations from cholec80.zip
    phase_by_case = {}
    max_sec_by_case = {}
    with zipfile.ZipFile(CHOLEC80_ZIP) as zf:
        for vid in eligible_cases:
            member = f'phase_annotations/video{vid:02d}-phase.txt'
            lines = zf.read(member).decode('utf-8', errors='ignore').splitlines()
            p_map = {}
            max_s = 0
            for line in lines[1:]:
                parts = line.split()
                if len(parts) >= 2:
                    fr = int(parts[0])
                    if fr % 25 == 0:
                        sec = fr // 25
                        p_map[sec] = parts[1]
                        if sec > max_s:
                            max_s = sec
            phase_by_case[vid] = p_map
            max_sec_by_case[vid] = max_s

    rows = []
    c1_conflict_seconds = 0
    explicit_outside_assessed = 0

    for vid in eligible_cases:
        p_map = phase_by_case[vid]
        sub = wb_elig.loc[wb_elig['video'] == vid]

        # Collect all explicit scores per second
        c1_scores = defaultdict(set)
        c2_scores = defaultdict(set)
        c3_scores = defaultdict(set)
        for r in sub.itertuples(index=False):
            for s in range(int(r.start_s), int(r.end_s) + 1):
                c1_scores[s].add(int(r.two_structures))
                c2_scores[s].add(int(r.hepatocystic_triangle))
                c3_scores[s].add(int(r.cystic_plate))

        assessed_secs = {s for s, ph in p_map.items() if ph in ASSESSED_PHASES}
        all_cand_secs = sorted(assessed_secs | set(c1_scores.keys()))

        for s in all_cand_secs:
            if s > max_sec_by_case[vid]:
                # Clamp check: skip if workbook interval extends past video duration
                continue
            ph = p_map.get(s, 'UNKNOWN')
            if s in c1_scores:
                if len(c1_scores[s]) > 1:
                    c1_conflict_seconds += 1
                    continue
                c1_ord = next(iter(c1_scores[s]))
                c2_ord = next(iter(c2_scores[s])) if len(c2_scores[s]) == 1 else -1
                c3_ord = next(iter(c3_scores[s])) if len(c3_scores[s]) == 1 else -1
                origin = 'explicit_interval'
                if ph not in ASSESSED_PHASES:
                    explicit_outside_assessed += 1
            else:
                # Implicit zero strictly within assessed domain
                c1_ord = 0
                c2_ord = 0
                c3_ord = 0
                origin = 'implicit_zero_assessed_domain'

            rows.append({
                'case_id': f'video{vid:02d}',
                'video_name': f'video{vid:02d}',
                'video_num': vid,
                'second': s,
                'frame_id': s * 25,
                'phase': ph,
                'annotation_origin': origin,
                'image': f'video{vid:02d}/sec_{s:06d}.jpg',
                'c1_ordinal': c1_ord,
                'c2_ordinal': c2_ord,
                'c3_ordinal': c3_ord,
                'c1_primary_2_vs_01': 1 if c1_ord == 2 else 0,
                'c1_sens_2_vs_0': 1 if c1_ord == 2 else (0 if c1_ord == 0 else -1),
            })

    df = pd.DataFrame(rows).sort_values(['video_num', 'second']).reset_index(drop=True)
    out_csv = OUT_DIR / 'cholec80_cvs_manifest.csv'
    df.to_csv(out_csv, index=False)

    summary = {
        'workbook_sha256': WORKBOOK_SHA,
        'excluded_camma_overlap': sorted(CAMMA_OVERLAP),
        'excluded_inverted_cases': sorted(INVERTED_CASES),
        'eligible_cases': int(df['video_num'].nunique()),
        'total_eligible_seconds': len(df),
        'c1_conflict_seconds_excluded': c1_conflict_seconds,
        'explicit_outside_assessed_seconds': explicit_outside_assessed,
        'c1_ordinal_counts': {str(k): int(v) for k, v in df['c1_ordinal'].value_counts().sort_index().items()},
        'primary_pos_cases': int(df.loc[df['c1_primary_2_vs_01'] == 1, 'video_num'].nunique()),
        'primary_neg_cases': int(df.loc[df['c1_primary_2_vs_01'] == 0, 'video_num'].nunique()),
        'sens_2_vs_0_rows': int((df['c1_sens_2_vs_0'] >= 0).sum()),
        'manifest_sha256': sha256_file(out_csv),
    }
    (OUT_DIR / 'cholec80_cvs_manifest_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
