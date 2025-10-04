# HF Fine-tune & Improvement Analysis (DistilBERT on CSV)

This mini-project fine-tunes a pretrained Transformer model (DistilBERT) on your own CSV data
for **binary sentiment classification** and compares metrics **before vs after** fine-tuning.

## Folder layout
```
hf_finetune_project/
├── baseline_eval.py      # Evaluate the *pretrained* model (no training) on your data
├── compare.py            # Compare baseline vs fine-tuned metrics
├── train.py              # Fine-tune DistilBERT using Hugging Face Trainer
├── utils.py              # Shared helpers (tokenization, metrics, plotting)
├── requirements.txt
├── README.md
└── data/
    ├── sample_train.csv  # Tiny example CSV
    ├── sample_val.csv
    └── sample_test.csv
```

## Data format
Provide CSV files with **two columns**:
- `text` (string): the input text (e.g., a review)
- `label` (int): 0 or 1 (e.g., 0=negative, 1=positive)

Start by editing/overwriting the sample CSVs in `data/` with your data.

## Quickstart

> Python 3.10+ recommended. GPU optional but helpful.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1) Baseline (no fine-tuning)
Evaluate the raw pretrained model on your test set:
```bash
python baseline_eval.py --model_id distilbert-base-uncased --test_csv data/sample_test.csv
```

### 2) Fine-tune
```bash
python train.py   --model_id distilbert-base-uncased   --train_csv data/sample_train.csv   --val_csv data/sample_val.csv   --output_dir outputs/distilbert-sentiment   --epochs 2 --batch_size 8 --lr 2e-5
```

This saves the fine-tuned model + tokenizer to `outputs/...` and writes `metrics_eval.json`.

### 3) Evaluate the fine-tuned model on test set
```bash
python baseline_eval.py   --model_id outputs/distilbert-sentiment   --test_csv data/sample_test.csv   --tag finetuned
```

### 4) Compare improvements
```bash
python compare.py --baseline metrics_baseline.json --finetuned metrics_finetuned.json
```

### Notes
- You can swap `distilbert-base-uncased` for any classifier-ready checkpoint (2 labels).
- For multi-class tasks, adjust `num_labels` and label mapping in `train.py` and `utils.py`.

