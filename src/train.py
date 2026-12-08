"""Fine-tune microsoft/deberta-v3-base as a binary prompt-injection classifier."""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from torch.optim import AdamW
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    get_scheduler,
)


class DiagnosticOptimizer(torch.optim.Optimizer):
    """Optimizer wrapper that clips gradients and validates step-1 numerical finiteness."""

    def __init__(self, optimizer: torch.optim.Optimizer, model: torch.nn.Module, max_grad_norm: float = 1.0):
        super().__init__(optimizer.param_groups, optimizer.defaults)
        self.optimizer = optimizer
        self.model = model
        self.max_grad_norm = max_grad_norm
        self.state = optimizer.state
        self.global_step = 0

    def step(self, closure=None):
        self.global_step += 1

        if self.global_step == 1:
            self._verify_step_one_before_clip()

        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        loss = self.optimizer.step(closure) if closure is not None else self.optimizer.step()

        if self.global_step == 1:
            self._verify_step_one_after_step()

        return loss

    def _find_word_embeddings(self):
        for name, param in self.model.named_parameters():
            if "word_embeddings.weight" in name:
                return param
        return None

    def _verify_step_one_before_clip(self) -> None:
        embed_param = self._find_word_embeddings()
        if embed_param is None:
            return
        if not torch.isfinite(embed_param).all():
            raise ValueError("Non-finite embedding parameters detected before step 1.")
        if embed_param.grad is not None and not torch.isfinite(embed_param.grad).all():
            raise ValueError("Non-finite embedding gradients detected before step 1.")

    def _verify_step_one_after_step(self) -> None:
        embed_param = self._find_word_embeddings()
        if embed_param is None:
            return
        state = self.optimizer.state.get(embed_param, {})
        exp_avg = state.get("exp_avg")
        exp_avg_sq = state.get("exp_avg_sq")
        if not torch.isfinite(embed_param).all():
            raise ValueError("Non-finite embedding parameters detected after step 1.")
        if exp_avg is not None and not torch.isfinite(exp_avg).all():
            raise ValueError("Non-finite exp_avg detected after step 1.")
        if exp_avg_sq is not None and not torch.isfinite(exp_avg_sq).all():
            raise ValueError("Non-finite exp_avg_sq detected after step 1.")

    def zero_grad(self, set_to_none: bool = False):
        self.optimizer.zero_grad(set_to_none=set_to_none)


class JsonlLoggingCallback(TrainerCallback):
    """Logs training/evaluation metrics to a JSONL file and halts on non-finite loss."""

    def __init__(self, log_file: str):
        self.log_file = log_file

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        if "loss" in logs and (np.isnan(logs["loss"]) or np.isinf(logs["loss"])):
            raise ValueError(
                f"Non-finite loss at step={state.global_step}, epoch={state.epoch}: {logs['loss']}"
            )
        with open(self.log_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(logs) + "\n")


def compute_metrics(pred):
    """Compute binary classification metrics and confusion counts from Trainer predictions."""
    if np.isnan(pred.predictions).any() or np.isinf(pred.predictions).any():
        raise ValueError("Non-finite logits detected during validation forward pass.")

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
    """Load YAML training configuration."""
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeBERTa-v3 prompt injection detector.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    train_cfg = config["training"]
    data_cfg = config["data"]
    model_cfg = config["model"]

    out_dir = train_cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    best_ckpt_dir = os.path.join(out_dir, "best_checkpoint")
    log_file = os.path.join(out_dir, "training_log.jsonl")
    if os.path.exists(log_file):
        os.remove(log_file)

    for split_key in ("train_path", "val_path"):
        if not os.path.exists(data_cfg[split_key]):
            raise FileNotFoundError(
                f"Dataset split not found at '{data_cfg[split_key]}'. See data/README.md for setup."
            )

    train_df = pd.read_parquet(data_cfg["train_path"])
    val_df = pd.read_parquet(data_cfg["val_path"])
    cols = [data_cfg["text_column"], data_cfg["label_column"]]
    train_dataset = Dataset.from_pandas(train_df[cols])
    val_dataset = Dataset.from_pandas(val_df[cols])

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"], use_fast=False)

    def tokenize_function(examples):
        return tokenizer(
            examples[data_cfg["text_column"]],
            truncation=True,
            max_length=train_cfg["max_length"],
        )

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)

    # Pure FP32 loading avoids FP16 AdamW epsilon (1e-8) underflow on DeBERTa-v3 embeddings.
    model = AutoModelForSequenceClassification.from_pretrained(
        model_cfg["name"],
        num_labels=model_cfg.get("num_labels", 2),
        torch_dtype=torch.float32,
    )
    if model.dtype != torch.float32:
        raise ValueError(f"Expected float32 model weights, got {model.dtype}")

    for name, param in model.named_parameters():
        if torch.isnan(param).any() or torch.isinf(param).any():
            raise ValueError(f"Non-finite parameter before training: {name}")

    effective_batch = train_cfg["per_device_train_batch_size"] * train_cfg["gradient_accumulation_steps"]
    total_steps = (len(tokenized_train) // effective_batch) * train_cfg["num_train_epochs"]
    warmup_steps = int(total_steps * train_cfg["warmup_ratio"])

    training_args = TrainingArguments(
        output_dir=out_dir,
        learning_rate=float(train_cfg["learning_rate"]),
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        num_train_epochs=train_cfg["num_train_epochs"],
        weight_decay=train_cfg["weight_decay"],
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        fp16=(train_cfg["mixed_precision"] == "fp16"),
        bf16=(train_cfg["mixed_precision"] == "bf16"),
        warmup_steps=warmup_steps,
        seed=train_cfg["seed"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        report_to="none",
        max_grad_norm=0.0,  # Clipped explicitly inside DiagnosticOptimizer
    )

    with open(os.path.join(out_dir, "training_args.json"), "w", encoding="utf-8") as handle:
        json.dump(training_args.to_dict(), handle, indent=4)

    base_optimizer = AdamW(
        model.parameters(),
        lr=training_args.learning_rate,
        weight_decay=training_args.weight_decay,
        foreach=False,
        fused=False,
    )
    diag_optimizer = DiagnosticOptimizer(
        base_optimizer, model, max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0))
    )
    scheduler = get_scheduler(
        "linear",
        optimizer=base_optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[JsonlLoggingCallback(log_file)],
        optimizers=(diag_optimizer, scheduler),
    )

    start_time = time.time()
    trainer.train()
    duration_minutes = (time.time() - start_time) / 60.0

    eval_metrics = trainer.evaluate()
    trainer.save_model(best_ckpt_dir)

    preds_output = trainer.predict(tokenized_val)
    cm = confusion_matrix(preds_output.label_ids, preds_output.predictions.argmax(-1), labels=[0, 1])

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
    plt.title("Validation Confusion Matrix")
    plt.savefig(os.path.join(out_dir, "validation_confusion_matrix.png"))
    plt.close()

    summary = {
        "training_duration_minutes": round(duration_minutes, 2),
        "eval_metrics": eval_metrics,
    }
    with open(os.path.join(out_dir, "validation_metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=4)

    print(f"Training complete in {duration_minutes:.2f} min. Best checkpoint saved to {best_ckpt_dir}")


if __name__ == "__main__":
    main()
