"""Play full games between two players and save them as PGN.

Players: "gut" (network only), "search:N" (MCTS with N rounds), or, to measure what each part of
the bot is worth (an ablation): "novalue:N" (search, but every position scored as even),
"nopolicy:N" (search, but every legal move equally likely), "nomate:N" (search without the
mate-in-one rule).
Both bots are deterministic, so every game would be identical. To get different games, each pair of
games starts from an opening made of 4 random-but-plausible moves (sampled from the network's
policy), played once with each bot as White.

    python src/match.py --a search:400 --b gut --pairs 20
"""

import argparse
import datetime
import json
import math
import random
import time
from pathlib import Path

import chess
import chess.pgn

from mcts import Evaluator, policy_move, search

ROOT = Path(__file__).resolve().parent.parent
MAX_PLIES = 400  # adjudicate as a draw after 200 moves each


class NoValue:
    """The network's move probabilities, but every position is scored as even (0)."""

    def __init__(self, ev):
        self.ev = ev

    def __call__(self, board):
        return self.ev(board)[0], 0.0


class NoPolicy:
    """The network's position score, but every legal move gets the same probability."""

    def __init__(self, ev):
        self.ev = ev

    def __call__(self, board):
        priors, value = self.ev(board)
        return {m: 1 / len(priors) for m in priors}, value


def make_player(spec: str, ev: Evaluator):
    if spec == "gut":
        return lambda b: policy_move(b, ev)
    kind, n = spec.split(":")
    n = int(n)
    if kind == "search":
        return lambda b: search(b, ev, n)[0]
    if kind == "novalue":
        return lambda b: search(b, NoValue(ev), n)[0]
    if kind == "nopolicy":
        return lambda b: search(b, NoPolicy(ev), n)[0]
    if kind == "nomate":
        return lambda b: search(b, ev, n, mate_rule=False)[0]
    raise ValueError(spec)


def random_opening(ev: Evaluator, rng: random.Random, plies: int = 4) -> list[chess.Move]:
    board = chess.Board()
    moves = []
    for _ in range(plies):
        priors, _ = ev(board)
        move = rng.choices(list(priors), weights=list(priors.values()))[0]
        board.push(move)
        moves.append(move)
    return moves


def play(white, black, opening) -> tuple[chess.Board, str]:
    board = chess.Board()
    for m in opening:
        board.push(m)
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        board.push((white if board.turn == chess.WHITE else black)(board))
    if board.ply() >= MAX_PLIES and not board.is_game_over(claim_draw=True):
        return board, "1/2-1/2"
    return board, board.result(claim_draw=True)


def elo_difference(score: float) -> float:
    score = min(max(score, 0.001), 0.999)
    return -400 * math.log10(1 / score - 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--a", default="search:400")
    p.add_argument("--b", default="gut")
    p.add_argument("--pairs", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ev = Evaluator()
    players = {args.a: make_player(args.a, ev), args.b: make_player(args.b, ev)}
    rng = random.Random(args.seed)
    out = ROOT / "runs" / "run02-20M" / f"match_{args.a}_vs_{args.b}.pgn".replace(":", "")
    out.unlink(missing_ok=True)
    a_score, games, start = 0.0, 0, time.time()
    tally = {"win": 0, "draw": 0, "loss": 0}

    for pair in range(args.pairs):
        opening = random_opening(ev, rng)
        for a_is_white in (True, False):
            white, black = (args.a, args.b) if a_is_white else (args.b, args.a)
            board, result = play(players[white], players[black], opening)
            points = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
            a_points = points if a_is_white else 1 - points
            a_score += a_points
            games += 1
            tally["win" if a_points == 1 else "draw" if a_points == 0.5 else "loss"] += 1

            game = chess.pgn.Game.from_board(board)
            game.headers.update(Event=f"{args.a} vs {args.b}", Round=str(games), White=white, Black=black,
                                Result=result, Date=datetime.date.today().strftime("%Y.%m.%d"))
            with open(out, "a") as f:
                print(game, file=f, end="\n\n")
            print(f"game {games:>3}: {white:>11} vs {black:<11} {result:<8} {board.ply() // 2:>3} moves   "
                  f"{args.a} score {a_score}/{games}   [{(time.time() - start) / 60:.1f} min]", flush=True)

    score = a_score / games
    if score in (0.0, 1.0):
        # A clean sweep has no finite Elo estimate; report the 95% bound instead.
        bound = 0.05 ** (1 / games)
        gap = f"at least {elo_difference(bound):+.0f} Elo (95% confidence)" if score == 1 else \
              f"at most {-elo_difference(bound):+.0f} Elo (95% confidence)"
    else:
        gap = f"≈ {elo_difference(score):+.0f} Elo"
    print(f"\n{args.a}: +{tally['win']} ={tally['draw']} -{tally['loss']}  score {score:.1%}  {gap} vs {args.b}")
    print(f"games saved to {out}")
    out.with_suffix(".json").write_text(json.dumps(
        {"a": args.a, "b": args.b, "games": games, "score": score, **tally, "elo": gap}, indent=2))


if __name__ == "__main__":
    main()
