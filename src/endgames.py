"""Paper test 5: can the bot finish a won endgame?

Random winning positions with the bot (White) to move: king + queen vs king (KQK), king + rook vs
king (KRK), king + pawn vs king (KPK, only positions Stockfish says are won). Full-strength
Stockfish defends (0.1 s/move). Success = checkmate before a draw (50-move rule, repetition,
stalemate) or 200 half-moves. Same positions with the mate-in-one rule on and off.

For KQK and KRK, Stockfish also gives the shortest possible mate, so we can count wasted moves.

    python src/endgames.py --kind KQK --mate-rule on --n 50
"""

import argparse
import json
import random
import time
from pathlib import Path

import chess
import chess.engine

from mcts import Evaluator, search

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "run02-20M" / "endgames"
PIECES = {"KQK": [chess.QUEEN], "KRK": [chess.ROOK], "KPK": [chess.PAWN]}
DEFENCE_SECONDS = 0.1
MAX_PLIES = 200


def random_position(kind, rng, engine):
    while True:
        board = chess.Board(None)
        squares = rng.sample(chess.SQUARES, 3)
        board.set_piece_at(squares[0], chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(squares[1], chess.Piece(PIECES[kind][0], chess.WHITE))
        board.set_piece_at(squares[2], chess.Piece(chess.KING, chess.BLACK))
        board.turn = chess.WHITE
        if PIECES[kind][0] == chess.PAWN and chess.square_rank(squares[1]) not in range(1, 6):
            continue  # pawn on ranks 2-6 only
        if not board.is_valid() or board.is_game_over():
            continue
        if board.is_attacked_by(chess.BLACK, squares[1]) and not board.is_attacked_by(chess.WHITE, squares[1]):
            continue  # the piece just hangs; not the test we want
        info = engine.analyse(board, chess.engine.Limit(nodes=2_000_000))
        score = info["score"].white()
        if score.is_mate() and score.mate() > 0:
            return board, score.mate()
        if not score.is_mate() and score.score() >= 400:
            return board, None  # won, but no forced mate seen yet (typical for KPK)


def play(board, bot, engine):
    bot_moves = 0
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        if board.turn == chess.WHITE:
            board.push(bot(board))
            bot_moves += 1
        else:
            board.push(engine.play(board, chess.engine.Limit(time=DEFENCE_SECONDS)).move)
    return board.is_checkmate() and board.turn == chess.BLACK, bot_moves, board


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=PIECES, required=True)
    p.add_argument("--mate-rule", choices=("on", "off"), default="on")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--sims", type=int, default=400)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    ev = Evaluator()
    rule = args.mate_rule == "on"
    bot = lambda b: search(b, ev, args.sims, mate_rule=rule)[0]  # noqa: E731
    engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    engine.configure({"Threads": 1, "Hash": 64})
    rng = random.Random(f"{args.kind}-{args.seed}")  # same positions for rule on and off
    # All positions first, before any game touches Stockfish's memory, so both runs get the same ones.
    positions = [random_position(args.kind, rng, engine) for _ in range(args.n)]
    games, start = [], time.time()
    for i, (board, shortest) in enumerate(positions):
        fen = board.fen()
        won, bot_moves, final = play(board, bot, engine)
        games.append({"fen": fen, "shortest_mate": shortest, "won": won, "bot_moves": bot_moves,
                      "end": final.result(claim_draw=True) if final.is_game_over(claim_draw=True) else "move limit"})
        print(f"{args.kind} rule {args.mate_rule} {i + 1:>3}: {'mate' if won else 'FAILED':<6} in {bot_moves:>3} moves "
              f"(shortest {shortest})   [{(time.time() - start) / 60:.1f} min]", flush=True)
    engine.quit()

    won = [g for g in games if g["won"]]
    timed = [g for g in won if g["shortest_mate"]]
    summary = {"kind": args.kind, "mate_rule": args.mate_rule, "sims": args.sims, "n": len(games),
               "converted": len(won) / len(games),
               "avg_bot_moves_when_won": sum(g["bot_moves"] for g in won) / len(won) if won else None,
               "avg_extra_moves_vs_shortest": (sum(g["bot_moves"] - g["shortest_mate"] for g in timed) / len(timed)
                                              if timed else None),
               "games": games}
    print(f"\n{args.kind}, mate rule {args.mate_rule}: converted {summary['converted']:.0%} of {len(games)}"
          + (f", {summary['avg_extra_moves_vs_shortest']:.1f} moves longer than the shortest mate on average"
             if timed else ""))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.kind}_rule_{args.mate_rule}{'' if args.sims == 400 else f'_s{args.sims}'}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
