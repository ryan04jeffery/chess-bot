"""Play against the bot in the terminal.

    .venv/bin/python src/play.py               # you play White, bot searches 400 rounds
    .venv/bin/python src/play.py --black --sims 200

Type moves like e4, Nf3, O-O, exd5, e8=Q (or UCI like e2e4). Type "quit" to stop.
The game is saved to runs/my_games.pgn.
"""

import argparse
import datetime
import random
from pathlib import Path

import chess
import chess.pgn

from mcts import Evaluator, pick_move, search

ROOT = Path(__file__).resolve().parent.parent


def show(board: chess.Board, you_are_white: bool):
    print()
    print(board.unicode(invert_color=True, borders=True, empty_square=" ", orientation=you_are_white))
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--black", action="store_true", help="play the black pieces")
    p.add_argument("--sims", type=int, default=400)
    args = p.parse_args()

    ev = Evaluator()
    rng = random.Random()
    board = chess.Board()
    you_white = not args.black
    print(f"You're {'White' if you_white else 'Black'}. Bot searches {args.sims} rounds per move.")

    while not board.is_game_over(claim_draw=True):
        show(board, you_white)
        if board.turn == (chess.WHITE if you_white else chess.BLACK):
            text = input("your move: ").strip()
            if text == "quit":
                break
            try:
                board.push(board.parse_san(text))
            except ValueError:
                try:
                    board.push(board.parse_uci(text))
                except ValueError:
                    print("  not a legal move, try again")
            continue
        _, root = search(board, ev, args.sims)
        move = pick_move(board, root, rng)
        value = root.children[move].q()
        print(f"bot plays {board.san(move)}   (it thinks it's {value:+.2f} for itself, -1 to +1)")
        board.push(move)

    show(board, you_white)
    print("result:", board.result(claim_draw=True))
    game = chess.pgn.Game.from_board(board)
    game.headers.update(White="Ryan" if you_white else f"bot ({args.sims})",
                        Black=f"bot ({args.sims})" if you_white else "Ryan",
                        Date=datetime.date.today().strftime("%Y.%m.%d"))
    with open(ROOT / "runs" / "my_games.pgn", "a") as f:
        print(game, file=f, end="\n\n")
    print("saved to runs/my_games.pgn")


if __name__ == "__main__":
    main()
