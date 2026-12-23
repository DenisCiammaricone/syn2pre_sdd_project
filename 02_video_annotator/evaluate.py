"""CLI to evaluate a generated SDD ``annotations.txt`` against ground truth (Moving vs Stationary)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJ_DIR = Path(__file__).resolve().parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from src.evaluation import evaluate_files  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate predicted SDD annotations.txt vs GT (Overall / Moving / Stationary).")
    p.add_argument("--gt", type=str, required=True, help="Ground-truth SDD annotations.txt.")
    p.add_argument("--pred", type=str, required=True, help="Predicted SDD annotations.txt.")
    p.add_argument("--iou", type=float, default=0.30, help="IoU threshold for TP matching.")
    p.add_argument("--start-frame", type=int, default=None)
    p.add_argument("--end-frame", type=int, default=None)
    p.add_argument("--output-json", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fr = None
    if args.start_frame is not None and args.end_frame is not None:
        fr = (args.start_frame, args.end_frame)
    ev = evaluate_files(args.gt, args.pred, iou_thresh=args.iou, frame_range=fr)
    print(json.dumps(ev, indent=2))
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(ev, f, indent=2)


if __name__ == "__main__":
    main()
