"""Paper tests 3 and 4, on the held-out test split (positions never used in training or tuning).

Test 3, calibration: the value head predicts the result for the player to move (-1 loss .. +1 win).
Turned into an expected score (0 .. 1), does it match how often that player actually scored?
Reports a reliability table, the Brier score, and the Brier score of always guessing the average.

Test 4, where it makes mistakes: top-1 / top-5 move accuracy by move number, by pieces left on
the board, and by game phase.

Positions are stored game by game from the starting position, so a position's ply (half-move
number) is its distance from the last starting position in the file.

    python src/analysis.py                    # full test split, writes runs/run02-20M/analysis.json
    python src/analysis.py --limit 5000       # quick check
"""

import argparse
import json
import time
from pathlib import Path

import chess
import numpy as np
import torch

from encoding import encode_board
from model import ChessNet
from train import load_split, to_tensors

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "run02-20M"
BINS = 10


def plies(planes: np.ndarray) -> np.ndarray:
    start = np.packbits(encode_board(chess.Board()))
    is_start = (planes == start).all(axis=1)
    assert is_start[0], "the split should begin with a starting position"
    game_start = np.maximum.accumulate(np.where(is_start, np.arange(len(planes)), 0))
    return np.arange(len(planes)) - game_start


def piece_counts(planes: np.ndarray) -> np.ndarray:
    """Pieces on the board including kings (planes 0-11 are the 12 piece planes, 64 bits each)."""
    return np.unpackbits(planes[:, : 12 * 8], axis=1).sum(axis=1)


def phase(ply: np.ndarray, pieces: np.ndarray) -> np.ndarray:
    """Opening: the first 10 moves each. Endgame: 10 or fewer pieces left, kings included. Else middlegame."""
    return np.where(ply < 20, "opening", np.where(pieces <= 10, "endgame", "middlegame"))


@torch.no_grad()
def predict(model, data, device, batch_size=4096):
    planes, moves, values = data
    v_out, top1, top5 = [], [], []
    for i in range(0, len(moves), batch_size):
        x, y_move, _ = to_tensors(planes[i:i + batch_size], moves[i:i + batch_size], values[i:i + batch_size], device)
        logits, v = model(x)
        best5 = logits.topk(5, dim=1).indices
        v_out.append(v.float().cpu())
        top1.append((best5[:, 0] == y_move).cpu())
        top5.append((best5 == y_move.unsqueeze(1)).any(dim=1).cpu())
    return torch.cat(v_out).numpy(), torch.cat(top1).numpy(), torch.cat(top5).numpy()


def calibration(pred_score, score):
    edges = np.linspace(0, 1, BINS + 1)
    idx = np.clip(np.digitize(pred_score, edges) - 1, 0, BINS - 1)
    rows = []
    for b in range(BINS):
        m = idx == b
        if m.any():
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()),
                         "predicted": float(pred_score[m].mean()), "actual": float(score[m].mean())})
    n = len(score)
    ece = sum(r["n"] / n * abs(r["predicted"] - r["actual"]) for r in rows)
    return {
        "brier": float(((pred_score - score) ** 2).mean()),
        "brier_always_average": float(((score.mean() - score) ** 2).mean()),
        "expected_calibration_error": float(ece),
        "table": rows,
    }


def accuracy_by(groups, top1, top5):
    out = []
    for g in groups:
        label, m = g
        if m.sum():
            out.append({"group": label, "n": int(m.sum()), "top1": float(top1[m].mean()), "top5": float(top5[m].mean())})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--model", default=str(RUN / "model.pt"))
    args = p.parse_args()

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = ChessNet()
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.to(device).eval()

    start = time.time()
    data = load_split(args.split, args.limit)
    planes, _, values = data
    ply, pieces = plies(planes), piece_counts(planes)
    ph = phase(ply, pieces)
    v, top1, top5 = predict(model, data, device)
    print(f"{len(values):,} positions from the {args.split} split in {time.time() - start:.0f}s on {device}")

    score = (values.astype(np.float64) + 1) / 2   # 1 win, 0.5 draw, 0 loss for the player to move
    pred = (v.astype(np.float64) + 1) / 2
    cal = calibration(pred, score)
    cal_by_phase = {name: calibration(pred[ph == name], score[ph == name]) for name in ("opening", "middlegame", "endgame")}

    ply_groups = [(f"moves {a // 2 + 1}-{b // 2}" if b < 10_000 else f"moves {a // 2 + 1}+", (ply >= a) & (ply < b)) for a, b in
                  [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100), (100, 140), (140, 10_000)]]
    piece_groups = [(f"{a}-{b} pieces", (pieces >= a) & (pieces <= b)) for a, b in
                    [(27, 32), (21, 26), (15, 20), (11, 14), (7, 10), (2, 6)]]
    phase_groups = [(name, ph == name) for name in ("opening", "middlegame", "endgame")]

    result = {
        "split": args.split,
        "positions": int(len(values)),
        "games": int((ply == 0).sum()),
        "overall": {"top1": float(top1.mean()), "top5": float(top5.mean())},
        "calibration": cal,
        "calibration_by_phase": {k: {kk: vv for kk, vv in c.items() if kk != "table"} for k, c in cal_by_phase.items()},
        "accuracy_by_phase": accuracy_by(phase_groups, top1, top5),
        "accuracy_by_move": accuracy_by(ply_groups, top1, top5),
        "accuracy_by_pieces": accuracy_by(piece_groups, top1, top5),
        "phase_rule": "opening = first 10 moves each; endgame = 10 or fewer pieces incl. kings; else middlegame",
    }

    print(f"\n{result['games']:,} games. top-1 {top1.mean():.1%}  top-5 {top5.mean():.1%}")
    print(f"\nTest 3, calibration. Brier {cal['brier']:.4f} (always guessing the average: "
          f"{cal['brier_always_average']:.4f}), calibration error {cal['expected_calibration_error']:.3f}")
    print(f"  {'predicted score':>16} {'actual':>8} {'positions':>10}")
    for r in cal["table"]:
        print(f"  {r['bin']:>9} ({r['predicted']:.2f}) {r['actual']:>8.2f} {r['n']:>10,}")
    for name, c in result["calibration_by_phase"].items():
        print(f"  {name:>10}: Brier {c['brier']:.4f} vs {c['brier_always_average']:.4f}, "
              f"calibration error {c['expected_calibration_error']:.3f}")
    print("\nTest 4, accuracy")
    for key in ("accuracy_by_phase", "accuracy_by_move", "accuracy_by_pieces"):
        for r in result[key]:
            print(f"  {r['group']:>16}  top-1 {r['top1']:.1%}  top-5 {r['top5']:.1%}  ({r['n']:,})")
        print()

    if args.limit is None:
        out = RUN / f"analysis_{args.split}.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
