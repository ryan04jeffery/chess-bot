"""
Phase 1: turn a Lichess monthly file into training data.

For every kept game, every position before a move becomes one example:
  planes  - the position (17 x 8 x 8 bits, packed into 136 bytes; see encoding.py)
  move    - the move the player actually made, 0-4095                          (policy label)
  value   - how the game ended for the player to move: +1 win, 0 draw, -1 loss  (value label)

Games are split into train / val / test (90 / 5 / 5) by game, never by position: every position
from one game goes to the same split. The split comes from a hash of the game's ID, so it's the
same every time the script runs.

Usage: python src/prepare_data.py data/raw/lichess_2017-01.pgn.zst data/processed [max_games]
"""

import json
from array import array
import sys
import time
import zlib
from pathlib import Path

import chess.pgn
import numpy as np

from encoding import encode_board, encode_move
from explore import MIN_BASE_SECONDS, MIN_ELO, base_seconds, open_pgn

RESULT_FOR_WHITE = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
SPLITS = ("train", "val", "test")


def keep(headers) -> bool:
    """Our filters: both players 2000+, not bullet, finished normally, with a result."""
    try:
        white, black = int(headers["WhiteElo"]), int(headers["BlackElo"])
    except (KeyError, ValueError):
        return False
    return (
        min(white, black) >= MIN_ELO
        and base_seconds(headers.get("TimeControl", "-")) >= MIN_BASE_SECONDS
        and headers.get("Termination") == "Normal"
        and headers.get("Result") in RESULT_FOR_WHITE
    )


class FilteringGameBuilder(chess.pgn.GameBuilder):
    """Reads a game's headers, and skips parsing its moves if we aren't keeping it (much faster)."""

    def end_headers(self):
        return chess.pgn.SKIP if not keep(self.game.headers) else None


def split_for(game_id: str) -> str:
    bucket = zlib.crc32(game_id.encode()) % 100
    return "train" if bucket < 90 else "val" if bucket < 95 else "test"


def main():
    src, out_dir = sys.argv[1], Path(sys.argv[2])
    max_games = int(sys.argv[3]) if len(sys.argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compact growable buffers (a Python list of 20M small arrays would waste several GB).
    data = {s: {"planes": bytearray(), "move": array("H"), "value": array("b")} for s in SPLITS}
    games_per_split = dict.fromkeys(SPLITS, 0)
    read = kept = 0
    start = time.time()
    pgn = open_pgn(src)

    while max_games is None or kept < max_games:
        game = chess.pgn.read_game(pgn, Visitor=FilteringGameBuilder)
        if game is None:
            break
        read += 1
        if not keep(game.headers):
            continue
        kept += 1

        split = split_for(game.headers.get("Site", str(read)))
        games_per_split[split] += 1
        white_result = RESULT_FOR_WHITE[game.headers["Result"]]
        bucket = data[split]
        board = game.board()
        for move in game.mainline_moves():
            bucket["planes"] += np.packbits(encode_board(board)).tobytes()
            bucket["move"].append(encode_move(board, move))
            bucket["value"].append(white_result if board.turn == chess.WHITE else -white_result)
            board.push(move)

        if kept % 10_000 == 0:
            positions = sum(len(d["move"]) for d in data.values())
            print(f"  {kept:,} games kept of {read:,} read, {positions:,} positions, "
                  f"{time.time() - start:.0f}s", flush=True)

    stats = {"source": Path(src).name, "games_read": read, "games_kept": kept,
             "seconds": round(time.time() - start, 1), "splits": {}}
    for split in SPLITS:
        d = data[split]
        planes = np.frombuffer(d["planes"], dtype=np.uint8).reshape(-1, 136)
        moves = np.frombuffer(d["move"], dtype=np.uint16)
        values = np.frombuffer(d["value"], dtype=np.int8)
        np.save(out_dir / f"{split}_planes.npy", planes)
        np.save(out_dir / f"{split}_move.npy", moves)
        np.save(out_dir / f"{split}_value.npy", values)
        stats["splits"][split] = {
            "games": games_per_split[split],
            "positions": int(len(moves)),
            "win_draw_loss_for_mover": [int((values == v).sum()) for v in (1, 0, -1)],
        }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
