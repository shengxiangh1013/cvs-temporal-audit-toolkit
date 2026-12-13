# Data Dictionary

## 1. Frame-Level Prediction Table (Input to `cvs_audit`)

| Column | Type | Description |
| :--- | :--- | :--- |
| `case_id` | string / int | Unique surgery/video identifier (clustering unit for case-level bootstrap and alerts). |
| `seconds_before_clip` | float | Positive seconds remaining before the first-clip anchor (`larger = earlier`, `smaller = closer to clip`, strictly `> 0` for strictly pre-clip windows). |
| `c1` | int (`0`/`1`) | Binary reference label for Criterion 1 (two tubular structures entering the gallbladder). |
| `complete_cvs` | int (`0`/`1`) | Binary reference label for Complete CVS (per-rater conjunction `C1 ∧ C2 ∧ C3` prior to majority vote). |
| `score` (or model columns) | float | Frozen calibrated probability or raw logit from the evaluated model. |

## 2. Public Endoscapes2023 Test-40 Adjudicated First-Clip Anchor Table

File: `data/endoscapes2023_test40_adjudicated_first_clip_anchors.csv`

| Column | Type | Description |
| :--- | :--- | :--- |
| `case_id` | int | Official Endoscapes2023 test video ID (`162`–`201`). |
| `first_frame_id` | int | First released 25-fps frame index in the official Endoscapes2023 test release. |
| `last_frame_id` | int | Last released 25-fps frame index in the official Endoscapes2023 test release. |
| `adjudicated_verifiable` | string (`yes`/`no`) | Whether complete closure of the first clip on the cystic duct or cystic artery was verifiable within the released 1-Hz segment (`37/40` yes, `3/40` no). |
| `adjudicated_first_clip_timestamp_s` | float (nullable) | Adjudicated timestamp in seconds (`frame_id / 25.0`) of the first visible frame of complete clip closure. Blank if `adjudicated_verifiable == "no"`. |
| `adjudicated_evidence_reference` | string (nullable) | Official Endoscapes2023 1-Hz frame filename (`<case_id>_<frame_id>.jpg`) corresponding to the adjudicated anchor. |
