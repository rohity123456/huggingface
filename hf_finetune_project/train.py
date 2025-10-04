import argparse, os, numpy as np
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
from utils import compute_binary_metrics, save_confusion_matrix, dump_metrics
import pandas as pd

def load_csv_dataset(train_csv: str, val_csv: str):
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    # Ensure expected columns
    for df in (train_df, val_df):
        assert "text" in df.columns and "label" in df.columns, "CSV must have columns: text,label"
    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    val_ds = Dataset.from_pandas(val_df, preserve_index=False)
    return train_ds, val_ds

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="distilbert-base-uncased")
    ap.add_argument("--train_csv", type=str, required=True)
    ap.add_argument("--val_csv", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id, num_labels=2)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True)
    train_ds, val_ds = load_csv_dataset(args.train_csv, args.val_csv)
    train_tok = train_ds.map(tok_fn, batched=True, remove_columns=[c for c in train_ds.column_names if c not in ["text","label"]]+["text"])
    val_tok = val_ds.map(tok_fn, batched=True, remove_columns=[c for c in val_ds.column_names if c not in ["text","label"]]+["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        logging_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="eval_f1",
        greater_is_better=True,
        report_to="none",
    )

    # Custom compute_metrics that uses numpy arrays
    def hf_compute_metrics(eval_pred):
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]
        return compute_binary_metrics(np.array(logits), np.array(labels))

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=data_collator,
        compute_metrics=hf_compute_metrics
    )

    trainer.train()

    # Evaluate on validation set and persist
    eval_metrics = trainer.evaluate()
    # trainer.evaluate returns keys like eval_loss; we add ours consistently
    metrics_out = {
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "accuracy": float(eval_metrics.get("eval_accuracy", 0.0)),
        "precision": float(eval_metrics.get("eval_precision", 0.0)),
        "recall": float(eval_metrics.get("eval_recall", 0.0)),
        "f1": float(eval_metrics.get("eval_f1", 0.0)),
    }
    dump_metrics(metrics_out, os.path.join(args.output_dir, "metrics_eval.json"))

    # Save confusion matrix for val set
    # Run prediction to get logits
    preds = trainer.predict(val_tok) # type: ignore
    logits = preds.predictions
    labels = preds.label_ids
    save_confusion_matrix(logits, labels, os.path.join(args.output_dir, "confusion_matrix_val.png"), # type: ignore
                          title="Validation Confusion Matrix")

    # Save model & tokenizer
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()
