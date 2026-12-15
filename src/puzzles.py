"""Gut feeling vs search on Lichess puzzles, by puzzle rating.

A puzzle starts one move before the tactic: we play the opponent's first move, then the bot must
find every one of its moves in the solution (the opponent's replies are given). Any move that
checkmates also counts, since Lichess accepts alternative mates.

    python src/puzzles.py --per-band 100 --sims 400
"""

import argparse
import csv
import io
import json
import time
import zlib
from pathlib import Path

import chess
import zstandard

from mcts import Evaluator, policy_move, search

ROOT = Path(__file__).resolve().parent.parent
PUZZLES = ROOT / "data" / "puzzles" / "lichess_db_puzzle.csv.zst"
BANDS = [(600, 1000), (1000, 1400), (1400, 1800), (1800, 2200), (2200, 2600), (2600, 3000)]


def sample_puzzles(per_band: int):
    picked = {band: [] for band in BANDS}
    with open(PUZZLES, "rb") as f:
        rows = csv.DictReader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f)))
        for row in rows:
            if int(row["RatingDeviation"]) > 100 or zlib.crc32(row["PuzzleId"].encode()) % 50:
                continue  # well-established ratings only; the hash takes a fixed pseudo-random 2%
            rating = int(row["Rating"])
            for band in BANDS:
                if band[0] <= rating < band[1] and len(picked[band]) < per_band:
                    picked[band].append(row)
            if all(len(v) >= per_band for v in picked.values()):
                break
    return picked


def solves(row, choose) -> bool:
    board = chess.Board(row["FEN"])
    moves = row["Moves"].split()
    board.push_uci(moves[0])  # the opponent's move that sets up the puzzle
    for i in range(1, len(moves), 2):
        expected = chess.Move.from_uci(moves[i])
        played = choose(board)
        if played != expected:
            board.push(played)
            return board.is_checkmate()
        board.push(played)
        if i + 1 < len(moves):
            board.push_uci(moves[i + 1])
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-band", type=int, default=100)
    p.add_argument("--sims", type=int, default=400)
    p.add_argument("--sweep", type=str, default=None,
                   help="comma-separated simulation counts, e.g. 50,100,200; search only, no gut-feeling column")
    args = p.parse_args()
    if args.sweep:
        return sweep(args)

    ev = Evaluator()
    picked = sample_puzzles(args.per_band)
    results = {"sims": args.sims, "per_band": args.per_band, "bands": []}
    start = time.time()
    print(f"{'puzzle rating':<14}{'gut feeling':>12}{f'search {args.sims}':>12}")
    for band, rows in picked.items():
        gut = sum(solves(r, lambda b: policy_move(b, ev)) for r in rows)
        srch = sum(solves(r, lambda b: search(b, ev, args.sims)[0]) for r in rows)
        n = len(rows)
        results["bands"].append({"band": band, "n": n, "gut": gut / n, "search": srch / n})
        print(f"{band[0]}-{band[1]:<9}{gut / n:>12.0%}{srch / n:>12.0%}   [{(time.time() - start) / 60:.1f} min]",
              flush=True)
    out = ROOT / "runs" / "run02-20M" / f"puzzles_{args.sims}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


def sweep(args):
    """How does solving change with more search? Same puzzles for every simulation count."""
    ev = Evaluator()
    picked = sample_puzzles(args.per_band)
    counts = [int(x) for x in args.sweep.split(",")]
    results = {"per_band": args.per_band, "rows": []}
    print("sims  seconds/move  " + "  ".join(f"{b[0]}-{b[1]}" for b in BANDS), flush=True)
    for sims in counts:
        start, moves, rates = time.time(), 0, []

        def choose(b):
            nonlocal moves
            moves += 1
            return search(b, ev, sims)[0]

        for band in BANDS:
            rows = picked[band]
            rates.append(sum(solves(r, choose) for r in rows) / len(rows))
        secs = (time.time() - start) / moves
        results["rows"].append({"sims": sims, "seconds_per_move": secs, "solve_rates": rates})
        print(f"{sims:<6}{secs:>10.2f}    " + "  ".join(f"{r:>8.0%}" for r in rates), flush=True)
    out = ROOT / "runs" / "run02-20M" / "puzzles_sweep.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
