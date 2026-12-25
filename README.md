# CVS Temporal Audit Toolkit

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

Lightweight, dependency-minimal (`numpy`, `pandas`) offline temporal evaluation toolkit and full reproducibility codebase accompanying our preregistered methodological study on temporal pair decomposition and Critical View of Safety (CVS) assessment in laparoscopic cholecystectomy (`https://osf.io/nvqfj`).

## What This Toolkit Computes

1. **Three-Tier Discrimination (`cvs_audit.metrics`)**:
   - **Tier 1**: Exact tie-aware pooled **Global AUROC** ($A$).
   - **Tier 2**: Exact pair-weighted **Same-Time AUROC** ($S$) plus signed global–same-time gap $G = A - S$.
   - **Tier 3**: **Within-Case Fixed-Interval Bidirectional Ranking** (e.g., exact 10 s `Early−/Late+` and `Early+/Late−`, case-equal-weighted $R_d$).
2. **Exact Pair-Composition Decomposition (`decompose_global_delta`)**:
   - Exact additive identity $\Delta A = q \cdot \Delta S + (1 - q) \cdot \Delta X$ (verified to machine precision $< 10^{-12}$).
3. **Whole-Case Cluster Bootstrap (`cvs_audit.bootstrap`)**:
   - Shared-resample case-level bootstrap percentile 95% CIs for paired model differences.
4. **Pre-Clip Window Sensitivity (`cvs_audit.windows`)**:
   - Strictly pre-clip ($t > 0$) window sensitivity ($\le 180\text{ s}$ to $\le 30\text{ s}$) with 5-second right-closed bins and rank stability checks.
5. **Case-Level Locked-Threshold Alert & Persistence Audit (`cvs_audit.alerts`)**:
   - Offline late-window (final 15 s) high-score rate and consecutive-$k$ ($k = 1, 2, 3$) persistence trade-offs with 95% Wilson CIs.
6. **Public Endoscapes2023 Test-40 Adjudicated First-Clip Anchors (`data/`)**:
   - Dual-surgeon adjudicated first-clip timestamps (`37/40` verifiable cases) on public Endoscapes2023 test video IDs (`162`–`201`).

## Quick Start (5-Second Self-Test on Synthetic Data)

```bash
pip install -r requirements.txt
pip install -e .
python examples/run_synthetic_demo.py
```

The synthetic demo generates a 120-case × 18-timepoint retrospective surgical audit cohort, runs all 5 modules above, and verifies the exact pair-composition decomposition identity (`|error| < 1e-12`).

## Repository Structure

```text
cvs-temporal-audit-toolkit/
├── cvs_audit/                           # Core reusable Python package
│   ├── metrics.py                       # Global AUROC, Same-Time AUROC, exact decomposition, 10 s within-case ranking
│   ├── bootstrap.py                     # Case-level cluster bootstrap with shared resamples
│   ├── windows.py                       # Pre-clip window sensitivity & rank stability
│   └── alerts.py                        # Offline late-window & consecutive-k persistence trade-offs + Wilson CI
├── data/
│   └── endoscapes2023_test40_adjudicated_first_clip_anchors.csv
├── examples/
│   └── run_synthetic_demo.py
├── scripts/
│   ├── preregistered_v2_1_2/            # Preregistered training, calibration freeze, H1/H3 & unit tests
│   ├── post_osf_audits/                 # External cohort, third-party model, rater-agreement & Cataract-1K audits
│   └── independent_reaudit/             # End-to-end independent re-audit & reconciliation scripts (R1)
├── CHECKLIST_8_ITEMS.md                 # Proposed 8-item minimum reporting checklist
├── DATA_DICTIONARY.md                   # Input/output schema specification
├── LICENSE                              # MIT License
├── pyproject.toml
└── requirements.txt
```

## Scope & Data Hygiene Note

- This repository contains **zero** raw surgical images, videos, patient metadata, credentials, or model weights.
- All audit metrics (including `Time-only` and `Image+Time` baselines) and offline persistence alerts are **offline statistical evaluation instruments** for retrospective fixed-anchor cohorts and do not represent deployable real-time intraoperative systems or clinical safety validation.
- Note on path configuration: archival analysis scripts under `scripts/` reference local analysis CSV directories used during study execution; adjust input root paths to match your local environment when re-running against derived result tables.

## Citation

If you use this toolkit, the adjudicated Endoscapes2023 first-clip anchor table, or the reproducibility scripts, please cite our study (DOI to be added upon publication; OSF preregistration: `https://osf.io/nvqfj`).
