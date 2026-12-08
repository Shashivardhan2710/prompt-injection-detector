# Dataset Documentation

## Overview
This project trains and evaluates a binary prompt-injection classifier (`0 = Benign`, `1 = Injection`) on a pre-split Parquet dataset totaling **6,274** samples across **30+ attack categories** (plus benign and edge-case examples).

- **Original Dataset URL**: No external Hugging Face dataset URL was recorded in the local project files or Parquet schema metadata (`huggingface` feature schema metadata only), so no external URL is fabricated here.
- **Recorded `source` values**: `hackaprompt`, `harmbench`, `harmbench_benign`, `neuralchemy_v1`, `original`, `wildguard_judgecomp`.

## Split Distribution

| Split | Samples | Benign (`0`) | Injection (`1`) | Benign % | Injection % |
|---|---:|---:|---:|---:|---:|
| Train | 4,391 | 1,741 | 2,650 | 39.65% | 60.35% |
| Validation | 941 | 407 | 534 | 43.25% | 56.75% |
| Test (held-out) | 942 | 390 | 552 | 41.40% | 58.60% |
| **Total** | **6,274** | **2,538** | **3,736** | **40.45%** | **59.55%** |

## Integrity & Token Audit Summary
- **Within-split duplicates**: `0` in train, `0` in validation, `0` in test.
- **Cross-split exact-text duplicates**: `0` between Train/Validation, Train/Test, and Validation/Test.
- **Null values**: `0` across all 8 columns (`text`, `label`, `category`, `source`, `severity`, `group_id`, `augmented`, `tags`).
- **Token lengths (`microsoft/deberta-v3-base`, `use_fast=False`)**:
  - Train median `17.0` tokens, 95th percentile `126.5` tokens, only `2.98%` (`131 / 4,391`) exceed `256` tokens.
  - Validation median `17.0` tokens, 95th percentile `129.0` tokens, `2.76%` (`26 / 941`) exceed `256` tokens.
  - Test median `16.0` tokens, 95th percentile `128.8` tokens, `3.18%` (`30 / 942`) exceed `256` tokens.
  - Based on this audit, `max_length = 256` was selected.

## Expected Local Placement
Raw `.parquet` dataset files are excluded from Git via `.gitignore`. To train or evaluate locally, place the splits at:
- `data/train-00000-of-00001.parquet`
- `data/validation-00000-of-00001.parquet`
- `data/test-00000-of-00001.parquet`
