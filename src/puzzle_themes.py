"""Paper test E: which kinds of tactics does the bot miss?

Lichess tags each puzzle with themes (fork, pin, back-rank mate, ...). Puzzles of different
themes have different difficulty, so we only take puzzles rated 1500-2100 (where the bot solves
roughly half) and report each theme's average rating next to its solve rate.

    python src/puzzle_themes.py --per-theme 100 --sims 400
"""

import argparse
import csv
import io
import json
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import zstandard

from mcts import Evaluator, search
from puzzles import PUZZLES, solves

ROOT = Path(__file__).resolve().parent.parent
THEMES = ["mateIn1", "mateIn2", "mateIn3", "backRankMate", "fork", "pin", "skewer", "discoveredAttack",
          "hangingPiece", "sacrifice", "deflection", "attraction", "quietMove", "defensiveMove",
          "zugzwang", "promotion", "pawnEndgame", "rookEndgame", "opening", "middlegame", "endgame"]
RATING = (1500, 2100)


def sample(per_theme):
    picked = {t: [] for t in THEMES}
    with open(PUZZLES, "rb") as f:
        for row in csv.DictReader(io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f))):
            if int(row["RatingDeviation"]) > 100 or not RATING[0] <= int(row["Rating"]) < RATING[1]:
                continue
            if zlib.crc32(row["PuzzleId"].encode()) % 10:
                continue  # a fixed pseudo-random 10%, so we don't just take the first puzzles in the file
            themes = row["Themes"].split()
            for t in THEMES:
                if t in themes and len(picked[t]) < per_theme:
                    picked[t].append(row)
            if all(len(v) >= per_theme for v in picked.values()):
                break
    return picked


_ev = None


def run_theme(job):
    global _ev
    theme, rows, sims = job
    if _ev is None:
        _ev = Evaluator()
    solved = sum(solves(r, lambda b: search(b, _ev, sims)[0]) for r in rows)
    return {"theme": theme, "n": len(rows), "solved": solved / len(rows),
            "avg_rating": sum(int(r["Rating"]) for r in rows) / len(rows)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-theme", type=int, default=100)
    p.add_argument("--sims", type=int, default=400)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()

    start = time.time()
    picked = sample(args.per_theme)
    print(f"sampled in {time.time() - start:.0f}s", flush=True)
    with Pool(args.workers) as pool:
        results = pool.map(run_theme, [(t, picked[t], args.sims) for t in THEMES], chunksize=1)
    results.sort(key=lambda r: r["solved"])
    print(f"\n{'theme':<18}{'solved':>8}{'avg rating':>12}{'puzzles':>9}")
    for r in results:
        print(f"{r['theme']:<18}{r['solved']:>8.0%}{r['avg_rating']:>12.0f}{r['n']:>9}")
    out = ROOT / "runs" / "run02-20M" / f"puzzle_themes_{args.sims}.json"
    out.write_text(json.dumps({"sims": args.sims, "rating_range": RATING, "themes": results}, indent=2))
    print(f"\nsaved {out.relative_to(ROOT)}  [{(time.time() - start) / 60:.0f} min]")


if __name__ == "__main__":
    main()
