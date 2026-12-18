"""Paper test A: how good are the bot's moves, by game phase? (Test 4 measured guessing, this is playing.)

Full-strength Stockfish grades every move of the rating games. For each move we compare the
mover's expected score (0..1, from Stockfish's evaluation, Lichess's conversion) before and after
the move. The drop is how much that move cost. Stockfish's own (strength-limited) moves are graded
the same way as a reference.

    python src/move_quality.py                  # the 500 re-rating games, 8 processes
    python src/move_quality.py --limit 4        # quick check

Phases use the same rule as analysis.py: opening = first 10 moves each; endgame = 10 or fewer
pieces including kings; otherwise middlegame.
"""

import argparse
import glob
import json
import time
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "runs" / "run02-20M"
NODES = 200_000           # per position; single thread, about 0.1 s
BLUNDER = 0.15            # an expected-score drop of 15 points or more (Lichess's "blunder" line)
PHASES = ("opening", "middlegame", "endgame")


def phase(board: chess.Board) -> str:
    if board.ply() < 20:
        return "opening"
    return "endgame" if len(board.piece_map()) <= 10 else "middlegame"


def expected_for(board_after: chess.Board, info, mover: chess.Color) -> float:
    if board_after.is_checkmate():
        return 1.0  # the mover just delivered mate
    if board_after.is_stalemate() or board_after.is_insufficient_material():
        return 0.5
    return info["score"].pov(mover).wdl(model="lichess").expectation()


def grade_game(game_text: str):
    engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    engine.configure({"Threads": 1, "Hash": 64})
    game = chess.pgn.read_game(__import__("io").StringIO(game_text))
    bot_white = game.headers["White"].startswith("bot")
    level = game.headers["White"] if not bot_white else game.headers["Black"]
    board = game.board()
    rows = []

    def analyse(b):
        if b.is_game_over():
            return None
        return engine.analyse(b, chess.engine.Limit(nodes=NODES))

    info_before = analyse(board)
    for move in game.mainline_moves():
        mover = board.turn
        ph = phase(board)
        before = info_before["score"].pov(mover).wdl(model="lichess").expectation()
        board.push(move)
        info_after = analyse(board)
        after = expected_for(board, info_after, mover)
        rows.append({"who": "bot" if (mover == chess.WHITE) == bot_white else level,
                     "phase": ph, "loss": max(0.0, before - after), "before": before})
        info_before = info_after
        if info_after is None:
            break
    engine.quit()
    return rows


def summarise(rows):
    out = {}
    for who in sorted({r["who"] for r in rows}, key=lambda w: (w != "bot", w)):
        out[who] = {}
        for ph in PHASES + ("all",):
            sel = [r for r in rows if r["who"] == who and (ph == "all" or r["phase"] == ph)]
            if sel:
                out[who][ph] = {"moves": len(sel),
                                "avg_loss": sum(r["loss"] for r in sel) / len(sel),
                                "blunder_rate": sum(r["loss"] >= BLUNDER for r in sel) / len(sel)}
        # Converting: moves made from a clearly winning position (expected score 90%+).
        won = [r for r in rows if r["who"] == who and r["before"] >= 0.9]
        if won:
            out[who]["when_winning"] = {"moves": len(won), "avg_loss": sum(r["loss"] for r in won) / len(won),
                                        "blunder_rate": sum(r["loss"] >= BLUNDER for r in won) / len(won)}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pgn", default=str(RUN / "vs_stockfish_400_mate_[0-9]*.pgn"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    games = []
    for path in sorted(glob.glob(args.pgn)):
        with open(path) as f:
            while (g := chess.pgn.read_game(f)) is not None:
                games.append(str(g))
    games = games[: args.limit] if args.limit else games
    start = time.time()
    with Pool(args.workers) as pool:
        rows = [r for game_rows in pool.imap_unordered(grade_game, games) for r in game_rows]
    print(f"{len(games)} games, {len(rows):,} moves graded in {(time.time() - start) / 60:.1f} min")

    result = {"games": len(games), "nodes": NODES, "blunder_threshold": BLUNDER, "by_player": summarise(rows)}
    for who, phases in result["by_player"].items():
        print(f"\n{who}")
        for ph, m in phases.items():
            print(f"  {ph:>12}: avg loss {m['avg_loss']:.1%}  blunders {m['blunder_rate']:.1%}  ({m['moves']:,} moves)")
    if not args.limit:
        out = RUN / "move_quality.json"
        out.write_text(json.dumps(result, indent=2))
        print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
