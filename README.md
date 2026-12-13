# CVS Temporal Audit Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Lightweight, dependency-minimal (`numpy`, `pandas`) offline temporal evaluation toolkit accompanying our preregistered audit of Critical View of Safety (CVS) assessment in laparoscopic cholecystectomy (`osf.io/nvqfj`).

## What This Toolkit Computes

1. **Three-Tier Discrimination (`cvs_audit.metrics`)**:
   - **Tier 1**: Exact tie-aware pooled **Global AUROC**.
   - **Tier 2**: Exact pair-weighted **Same-Time AUROC** (and equal-stratum sensitivity) plus signed temporal gap `G = Global − Same-Time`.
   - **Tier 3**: **Within-Case Fixed-Interval Bidirectional Ranking** (e.g., exact 10 s `Early+/Late−` and `Early−/Late+`, case-equal-weighted).
2. **Exact Pair-Composition Decomposition (`decompose_global_delta`)**:
   - Exact additive identity `ΔGlobal = q · ΔSame + (1 − q) · ΔCross` (verified to machine precision `< 1e-12`).
3. **Whole-Case Cluster Bootstrap (`cvs_audit.bootstrap`)**:
   - Shared-resample case-level bootstrap percentile 95% CIs for paired model differences.
4. **Pre-Clip Window Sensitivity (`cvs_audit.windows`)**:
   - Strictly pre-clip (`t > 0`) window decay (`All`, `180s`, `120s`, `90s`, `60s`, `30s`) with 5-second right-closed buckets `(0,5], (5,10], ...` and Kendall's τ-b rank stability.
5. **Case-Level Locked-Threshold Alert & Persistence Audit (`cvs_audit.alerts`)**:
   - Late-window (e.g., final 15 s) alert rate among late-negative cases and full-window consecutive-`k` (`k = 1, 2, 3`) persistence trade-offs with 95% Wilson CIs.
6. **Public Endoscapes2023 Test-40 Adjudicated First-Clip Anchors (`data/`)**:
   - Dual-surgeon adjudicated first-clip timestamps (`37/40` verifiable cases, `71.4%` exact 0 s pre-adjudication agreement, median `|Δt| = 0.0 s`, `ICC(2,1) = 0.999997`) on public Endoscapes2023 test video IDs (`162`–`201`).

## Quick Start (5-Second Self-Test on Synthetic Data)

```bash
pip install -r requirements.txt
pip install -e .
python examples/run_synthetic_demo.py
```

The synthetic demo generates a 120-case × 18-timepoint retrospective surgical audit cohort, runs all 5 modules above, and verifies the exact pair-composition decomposition identity (`|error| < 1e-12`).

## Repository Structure

```text
cvs_temporal_audit_toolkit/
├── cvs_audit/
│   ├── metrics.py        # Global AUROC, Same-Time AUROC, exact decomposition, 10 s within-case ranking
│   ├── bootstrap.py      # Case-level cluster bootstrap with shared resamples
│   ├── windows.py        # Pre-clip window sensitivity & Kendall's tau-b
│   └── alerts.py         # Late-window & consecutive-k case-level persistence alerts + Wilson CI
├── data/
│   └── endoscapes2023_test40_adjudicated_first_clip_anchors.csv
├── examples/
│   └── run_synthetic_demo.py
├── CHECKLIST_8_ITEMS.md  # Proposed 8-item minimum reporting checklist
├── DATA_DICTIONARY.md    # Input/output schema specification
└── requirements.txt
```

## Scope & Data Hygiene Note

- This repository contains **zero** raw surgical images, videos, patient metadata, or model weights.
- All audit metrics (including `Time-only` and `Image+Time` baselines) are **offline statistical evaluation instruments** for retrospective fixed-anchor cohorts and do not represent deployable real-time intraoperative systems or clinical safety validation.

## Citation

If you use this toolkit or the adjudicated Endoscapes2023 first-clip anchor table, please cite our study (preprint/journal DOI to be added upon publication; OSF preregistration: `https://osf.io/nvqfj`).
