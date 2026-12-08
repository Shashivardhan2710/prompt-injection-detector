# Model Checkpoints

Trained model weights and optimizer checkpoints are excluded from Git via `.gitignore` because `model.safetensors` is **737,719,272 bytes** (~703.5 MiB / ~737.7 MB in `float32`).

## Verified Baseline Checkpoint Metadata
- **Base model**: `microsoft/deberta-v3-base`
- **Architecture**: `DebertaV2ForSequenceClassification` (`12` hidden layers, `768` hidden size, `12` attention heads, `3,072` FFN size, `128,100` SentencePiece vocab)
- **Labels**: `2` (`0 = Benign`, `1 = Injection`)
- **Total parameters**: `184,423,682` (all finite, `torch.float32`)
- **Checkpoint selection**: Epoch 3 (`step 414`) selected by highest validation F1 (`0.9776`)

## Reproducing Locally
1. Place the Parquet splits in `data/` (see `data/README.md`).
2. Run training:
   ```bash
   python src/train.py --config config.yaml
   ```
   This writes the best checkpoint to `models/baseline/best_checkpoint/`.
3. Or point `src/predict.py` / `src/evaluate.py` to an existing checkpoint directory via `--checkpoint` or the `MODEL_CHECKPOINT` environment variable.
