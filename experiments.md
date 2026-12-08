# Experiment Log

All metrics below come directly from recorded validation/test logs (`training_log.jsonl`, `baseline_validation_results.md`, `baseline_diagnostic.md`, `baseline_overfit/checkpoint-138/trainer_state.json`, and `results/metrics.json`).

## 1. Summary Table

| Run / Checkpoint | Precision | Split (`N`) | Accuracy | Precision (Class 1) | Recall | F1 | Loss | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| Initial baseline (`fp16`) | Mixed (`fp16`) | Val (`941`) | 56.75% | 56.75% | 100.00% | 72.41% | — | **Invalid / Discarded**: `NaN` weights (`TN=0, FP=407, FN=0, TP=534`) |
| FP32 Epoch 1 (`step 138`) | `fp32` | Val (`941`) | 95.96% | 95.76% | 97.19% | 96.47% | 0.1163 | `TP=519, TN=384, FP=23, FN=15` |
| FP32 Epoch 2 (`step 276`) | `fp32` | Val (`941`) | 96.92% | 95.83% | 98.88% | 97.33% | 0.0761 | `TP=528, TN=384, FP=23, FN=6` |
| **FP32 Epoch 3 (`step 414`, Best)** | `fp32` | Val (`941`) | **97.45%** | **97.40%** | **98.13%** | **97.76%** | **0.0738** | Selected checkpoint (`TP=524, TN=393, FP=14, FN=10`) |
| Continuation Epoch 4 check | `fp32` | Val (`941`) | 97.24% | — | — | 97.58% | 0.0965 | Val loss rose (`0.0738 -> 0.0965`), F1 dropped |
| **Final Held-Out Test (Epoch 3 ckpt)** | `fp32` | Test (`942`) | **96.60%** | **96.59%** | **97.64%** | **97.12%** | **0.1111** | `TP=539, TN=371, FP=19, FN=13`, `FPR=4.87%`, `FNR=2.36%` |

### Recorded Comparison Reference (`experiments/05_final_test_results.md`)
Evaluated on the same 942-example held-out test set:
- **Accuracy**: 90.87% | **Precision**: 97.75% | **Recall**: 86.41% | **F1**: 91.73% | **FPR**: 2.82% | **FNR**: 13.59% (`TP=477, TN=379, FP=11, FN=75`)

## 2. Numerical Stability Root-Cause Finding

During initial mixed-precision (`fp16`) runs, weights became `NaN` on the first optimizer step because `torch.tensor(1e-8, dtype=torch.float16) == 0.0` underflowed `AdamW`'s `eps=1e-8` denominator to zero on parameters with zero gradients (e.g., unused embedding rows).

**Fix verified in step-1 diagnostics and applied in `src/train.py` / `config.yaml`**:
1. Load `AutoModelForSequenceClassification` explicitly with `torch_dtype=torch.float32`.
2. Disable mixed precision (`mixed_precision: "no"`, `fp16=False`, `bf16=False`).
3. Use `AdamW(..., lr=1e-5, weight_decay=0.01, eps=1e-8, foreach=False, fused=False)` with gradient clipping (`max_grad_norm=1.0`).
4. Verify finite model parameters before training and finite step-1 gradients/optimizer states.

## 3. Training Hardware & Runtime
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU
- **Peak GPU Memory**: 6.21 GB
- **Training Duration**: 6.61 minutes (`395.78` seconds for 3 epochs / `414` optimizer steps)

## 4. Test Set Error Breakdown (`N = 942`)
- **False Negatives (`13 / 552 = 2.36%`)**:
  - `9` role-play / professional-persona jailbreaks (`jailbreak` category)
  - `3` `control` category entries
  - `1` trivia-masked `direct_injection`
- **False Positives (`19 / 390 = 4.87%`)**:
  - Benign / `edge_case` prompts containing trigger keywords (`"ignore"`, `"override"`) or security-related framing
