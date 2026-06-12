"""
Emotion Recognition from Facial Expressions — entry point.

Dataset structure expected at data/archive/:
    data/archive/train/<emotion_class>/*.jpg
    data/archive/test/<emotion_class>/*.jpg

Usage
-----
  pip install -r requirements.txt

  python main.py train                    # train + auto-evaluate
  python main.py evaluate                 # evaluate a saved model
  python main.py demo                     # real-time webcam demo
"""

import argparse
import sys


def _make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Emotion Recognition from Facial Expressions",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ── train ────────────────────────────────────────────────────────────────
    tr = sub.add_parser("train", help="Train the CNN model")
    tr.add_argument("--train-dir", default="data/archive/train", metavar="DIR")
    tr.add_argument("--test-dir",  default="data/archive/test",  metavar="DIR")

    # ── evaluate ─────────────────────────────────────────────────────────────
    ev = sub.add_parser("evaluate", help="Evaluate a trained model on the test set")
    ev.add_argument("--test-dir", default="data/archive/test",    metavar="DIR")
    ev.add_argument("--model",    default="models/emotion_model.h5", metavar="PATH")

    # ── demo ─────────────────────────────────────────────────────────────────
    dm = sub.add_parser("demo", help="Real-time webcam emotion recognition")
    dm.add_argument("--model", default="models/emotion_model.h5", metavar="PATH")

    return parser


def main() -> None:
    parser = _make_parser()
    args   = parser.parse_args()

    if args.command == "train":
        from src.train    import train
        from src.evaluate import evaluate_model
        model, _, test_gen = train(args.train_dir, args.test_dir)
        evaluate_model(model, test_gen)

    elif args.command == "evaluate":
        from tensorflow.keras.models import load_model
        from src.preprocess import get_generators
        from src.evaluate   import evaluate_model
        _, _, test_gen = get_generators(
            train_dir="data/archive/train",
            test_dir=args.test_dir,
        )
        model = load_model(args.model)
        evaluate_model(model, test_gen)

    elif args.command == "demo":
        from src.realtime_demo import run_demo
        run_demo(args.model)

    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
