import argparse, json

def load(path):
    with open(path, "r") as f:
        return json.load(f)

def pct(a, b):
    # percent change from a to b
    if a == 0:
        return "n/a"
    return f"{(b - a) / a * 100:.2f}%"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="metrics_baseline.json")
    ap.add_argument("--finetuned", required=True, help="metrics_finetuned.json")
    args = ap.parse_args()

    base = load(args.baseline)
    ft = load(args.finetuned)

    keys = sorted(set(base.keys()).intersection(set(ft.keys())))
    print("Metric\tBaseline\tFine-tuned\tChange")
    for k in keys:
        b = base[k]
        f = ft[k]
        if isinstance(b, (int, float)) and isinstance(f, (int, float)):
            change = pct(b, f)
            print(f"{k}\t{b:.4f}\t\t{f:.4f}\t\t{change}")
        else:
            print(f"{k}\t{b}\t{f}\t-")

if __name__ == "__main__":
    main()
