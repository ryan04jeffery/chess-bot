"""Measure the bot's rating: matches against Stockfish set to fixed strength levels.

Stockfish's UCI_LimitStrength + UCI_Elo make it play at a target rating (1320-3190). We play
the bot against several levels, then find the single rating that best explains all the results
(maximum likelihood), with a 95% confidence range.

    python src/rating.py --levels 1400,1700,2000,2300 --pairs 15 --sims 400
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from match import MAX_PLIES, random_opening
from mcts import Evaluator, search

ROOT = Path(__file__).resolve().parent.parent
STOCKFISH_SECONDS = 0.5  # thinking time per Stockfish move


def expected(r: float, opp: float) -> float:
    return 1 / (1 + 10 ** ((opp - r) / 400))


def fit_rating(results):
    """results: list of (opponent rating, games, points). Returns (rating, 95% half-width)."""
    lo, hi = 0.0, 4000.0
    for _ in range(100):  # the log-likelihood is concave in r, so bisect on its slope
        mid = (lo + hi) / 2
        slope = sum(points - games * expected(mid, opp) for opp, games, points in results)
        lo, hi = (mid, hi) if slope > 0 else (lo, mid)
    r = (lo + hi) / 2
    k = math.log(10) / 400
    info = sum(games * expected(r, opp) * (1 - expected(r, opp)) * k * k for opp, games, _ in results)
    return r, 1.96 / math.sqrt(info)


def play_game(bot, engine, elo, bot_white, opening, seconds=STOCKFISH_SECONDS):
    board = chess.Board()
    for m in opening:
        board.push(m)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": elo})
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if (board.turn == chess.WHITE) == bot_white:
            board.push(bot(board))
        else:
            board.push(engine.play(board, chess.engine.Limit(time=seconds)).move)
    result = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
    return board, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--levels", default="1400,1700,2000,2300")
    p.add_argument("--pairs", type=int, default=15)
    p.add_argument("--sims", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--start-pair", type=int, default=0,
                   help="skip the first N pairs (their openings are still drawn, so later pairs match a full run)")
    p.add_argument("--sf-seconds", type=float, default=STOCKFISH_SECONDS, help="Stockfish thinking time per move")
    p.add_argument("--tag", default="", help="suffix for the output files, so runs don't overwrite each other")
    args = p.parse_args()

    ev = Evaluator()
    bot = lambda b: search(b, ev, args.sims)[0]  # noqa: E731
    rng = random.Random(args.seed)
    engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    engine.configure({"Threads": 1, "Hash": 64})
    name = f"vs_stockfish_{args.sims}{args.tag}"
    pgn_path = ROOT / "runs" / "run02-20M" / f"{name}.pgn"
    pgn_path.unlink(missing_ok=True)
    results, start = [], time.time()

    for elo in [int(x) for x in args.levels.split(",")]:
        points, tally = 0.0, [0, 0, 0]
        for pair in range(args.pairs):
            opening = random_opening(ev, rng)
            if pair < args.start_pair:
                continue
            for bot_white in (True, False):
                board, result = play_game(bot, engine, elo, bot_white, opening, args.sf_seconds)
                score = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
                score = score if bot_white else 1 - score
                points += score
                tally[0 if score == 1 else 1 if score == 0.5 else 2] += 1
                game = chess.pgn.Game.from_board(board)
                game.headers.update(Event=f"bot ({args.sims}) vs Stockfish {elo}",
                                    White=f"bot ({args.sims})" if bot_white else f"Stockfish {elo}",
                                    Black=f"Stockfish {elo}" if bot_white else f"bot ({args.sims})",
                                    Result=result)
                with open(pgn_path, "a") as f:
                    print(game, file=f, end="\n\n")
        games = 2 * (args.pairs - args.start_pair)
        results.append((elo, games, points))
        print(f"Stockfish {elo}: +{tally[0]} ={tally[1]} -{tally[2]}  score {points / games:.0%}   "
              f"[{(time.time() - start) / 60:.0f} min]", flush=True)

    engine.quit()
    rating, margin = fit_rating(results)
    print(f"\nestimated rating: {rating:.0f} ± {margin:.0f} (95%, on Stockfish's UCI_Elo scale)")
    out = ROOT / "runs" / "run02-20M" / f"{name}.json"
    out.write_text(json.dumps({"sims": args.sims, "stockfish_seconds": args.sf_seconds,
                               "results": results, "rating": rating, "margin": margin}, indent=2))


if __name__ == "__main__":
    main()
