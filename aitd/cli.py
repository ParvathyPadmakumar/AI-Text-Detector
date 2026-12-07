import argparse
import json
from pathlib import Path

from aitd.data import load_dataset, split_dataset
from aitd.evaluate import evaluate
from aitd.train import train


def main():
    parser = argparse.ArgumentParser(prog="aitd")
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split", help="clean CSV and create grouped split manifests")
    split.add_argument("csv", type=Path); split.add_argument("--out", type=Path, default=Path("data/processed")); split.add_argument("--seed", type=int, default=42)
    fit = commands.add_parser("train", help="train and save an A1-A4 checkpoint")
    fit.add_argument("--model", choices=["A1", "A2", "A3", "A4"], required=True)
    fit.add_argument("--data", type=Path, default=Path("data/processed")); fit.add_argument("--out", type=Path)
    fit.add_argument("--epochs", type=int, default=3); fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--learning-rate", type=float, default=2e-5); fit.add_argument("--max-length", type=int, default=512)
    fit.add_argument("--seed", type=int, default=42); fit.add_argument("--device", default="auto")
    ev = commands.add_parser("evaluate", help="evaluate a saved checkpoint on test.csv")
    ev.add_argument("--model", choices=["A1", "A2", "A3", "A4"], required=True)
    ev.add_argument("--data", type=Path, default=Path("data/processed")); ev.add_argument("--checkpoint", type=Path)
    ev.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "split":
        frame = load_dataset(args.csv); print(json.dumps(split_dataset(frame, args.out, args.seed), indent=2))
    elif args.command == "train":
        out = args.out or Path("artifacts/models") / args.model
        score = train(args.model, args.data, out, epochs=args.epochs, batch_size=args.batch_size,
                      learning_rate=args.learning_rate, max_length=args.max_length, seed=args.seed, device=args.device)
        print(f"Best validation macro F1: {score:.4f}; checkpoint: {out.resolve()}")
    else:
        checkpoint = args.checkpoint or Path("artifacts/models") / args.model
        out = args.out or Path("artifacts/runs") / f"{args.model}-evaluation.json"
        result = evaluate(args.model, args.data, checkpoint, out)
        summary_path = out.parent / "summary.json"
        existing = json.loads(summary_path.read_text()) if summary_path.exists() else []
        existing = [row for row in existing if row.get("model_id") != args.model] + [result]
        summary_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
