"""Reference answers from the Python bot, so the JavaScript bot can be checked against them.

Takes positions from real games (the Stockfish match), and for each records:
  - which of the 17x64 input squares are 1 (the encoding)
  - the network's probability for each legal move, and its value
  - the move search picks after 200 rounds, and the visit counts of its top moves
Writes web/engine/parity.json.
"""

import json
import random
from pathlib import Path

import chess
import chess.pgn

from encoding import encode_board
from mcts import Evaluator, search

ROOT = Path(__file__).resolve().parent.parent
SIMS = 200


def main():
    rng = random.Random(3)
    games = []
    with open(ROOT / "runs" / "run02-20M" / "vs_stockfish_400.pgn") as f:
        while (g := chess.pgn.read_game(f)) is not None:
            games.append([m.uci() for m in g.mainline_moves()])
    ev = Evaluator()
    vectors = []
    for moves in rng.sample(games, 50):
        for _ in range(2):
            cut = rng.randrange(0, len(moves))
            board = chess.Board()
            for u in moves[:cut]:
                board.push_uci(u)
            if board.is_game_over():
                continue
            priors, value = ev(board)
            best, root = search(board, ev, SIMS)
            top = sorted(root.children.items(), key=lambda kv: -kv[1].visits)[:3]
            vectors.append({
                "moves": moves[:cut],
                "planes_on": [int(i) for i in encode_board(board).reshape(-1).nonzero()[0]],
                "priors": {m.uci(): float(p) for m, p in priors.items()},
                "value": value,
                "best": best.uci(),
                "top_visits": {m.uci(): n.visits for m, n in top},
            })
    out = ROOT / "web" / "engine" / "parity.json"
    out.write_text(json.dumps({"sims": SIMS, "vectors": vectors}))
    print(f"{len(vectors)} positions -> {out}")


if __name__ == "__main__":
    main()
