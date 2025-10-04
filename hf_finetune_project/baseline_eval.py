import argparse, os, numpy as np, pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
import torch
from utils import compute_binary_metrics, save_confusion_matrix, dump_metrics

def load_csv(csv_path: str):
    df = pd.read_csv(csv_path)
    assert "text" in df.columns and "label" in df.columns, "CSV must have columns: text,label"
    return Dataset.from_pandas(df, preserve_index=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", type=str, default="distilbert-base-uncased",
                    help="Pretrained model id or a local fine-tuned folder")
    ap.add_argument("--test_csv", type=str, default="hf_finetune_project/data/sample_test.csv")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--tag", type=str, default="baseline",
                    help="Used to name the output metrics file")
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_ds = load_csv(args.test_csv)

    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True)
    test_tok = test_ds.map(tok_fn, batched=True)
    columns = ["input_ids", "attention_mask", "label"]
    test_tok.set_format(type="torch", columns=columns)

    loader = DataLoader(test_tok, batch_size=args.batch_size) # type: ignore

    all_logits = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            for k in ["input_ids", "attention_mask", "label"]:
                batch[k] = batch[k].to(device)
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
            logits = out.logits.detach().cpu().numpy()
            labels = batch["label"].detach().cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels)

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    metrics = compute_binary_metrics(logits, labels)
    # also add loss-like proxy if needed: skip for simplicity
    out_file = f"metrics_{args.tag}.json"
    dump_metrics(metrics, out_file)
    print(f"Saved metrics to {out_file}")
    save_confusion_matrix(logits, labels, f"confusion_matrix_{args.tag}.png",
                          title=f"Confusion Matrix ({args.tag})")

if __name__ == "__main__":
    main()
