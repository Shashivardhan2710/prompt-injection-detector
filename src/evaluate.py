"""Run forward-pass-only evaluation on a saved DeBERTa-v3 checkpoint."""

import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def compute_metrics(pred):
    """Compute classification metrics and confusion counts from raw model logits."""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", pos_label=1
    )
    acc = accuracy_score(labels, preds)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": float(acc),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def load_config(config_path: str) -> dict:
    """Load YAML evaluation configuration."""
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate saved prompt-injection detector checkpoint.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.getenv("MODEL_CHECKPOINT", "models/baseline/best_checkpoint"),
        help="Path to saved model checkpoint.",
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Parquet dataset split path (defaults to data.test_path in config.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to write metrics.json, classification_report.txt, and confusion_matrix.png.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_path = args.data_path or config["data"]["test_path"]
    out_dir = args.output_dir or config.get("evaluation", {}).get("output_dir", "results")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found at '{args.checkpoint}'. See models/README.md for setup."
        )
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Evaluation parquet file not found at '{data_path}'. See data/README.md for setup."
        )

    os.makedirs(out_dir, exist_ok=True)
    text_col = config["data"]["text_column"]
    max_length = int(config["training"]["max_length"])
    eval_batch_size = int(config.get("evaluation", {}).get("batch_size", 16))

    df = pd.read_parquet(data_path)
    dataset = Dataset.from_pandas(df)

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.checkpoint, torch_dtype=torch.float32
    )

    tokenized = dataset.map(
        lambda batch: tokenizer(batch[text_col], truncation=True, max_length=max_length),
        batched=True,
    )

    training_args = TrainingArguments(
        output_dir=out_dir,
        per_device_eval_batch_size=eval_batch_size,
        do_train=False,
        do_eval=True,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=tokenized,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    preds_output = trainer.predict(tokenized)
    clean_metrics = {k.replace("test_", ""): v for k, v in preds_output.metrics.items()}
    labels = preds_output.label_ids
    preds = preds_output.predictions.argmax(-1)

    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(clean_metrics, handle, indent=4)

    report = classification_report(
        labels,
        preds,
        target_names=["Benign (0)", "Injection (1)"],
        digits=4,
    )
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    with open(os.path.join(out_dir, "classification_report.txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
        handle.write(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\n")

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
    )
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Test Set Confusion Matrix")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"))
    plt.close()

    print(f"Evaluation complete. Accuracy={clean_metrics['accuracy']:.4f}, F1={clean_metrics['f1']:.4f}")


if __name__ == "__main__":
    main()
