"""
First look at a Lichess monthly file: how many games would pass our filters?

Reads only the headers (fast) of the first N games, streaming the compressed file.
Usage: python src/explore.py data/raw/lichess_2017-01.pgn.zst [N]
"""

import io
import sys
import time
from collections import Counter

import chess.pgn
import zstandard

MIN_ELO = 2000
MIN_BASE_SECONDS = 180  # 3 minutes: blitz or slower, no bullet


def open_pgn(path):
    """Stream a .pgn.zst file as text without decompressing it to disk."""
    raw = open(path, "rb")
    stream = zstandard.ZstdDecompressor().stream_reader(raw)
    return io.TextIOWrapper(stream, encoding="utf-8")


def base_seconds(time_control):
    """'180+2' -> 180. Correspondence games use '-'."""
    try:
        return int(time_control.split("+")[0])
    except ValueError:
        return 0


def main():
    path = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
    pgn = open_pgn(path)

    seen = 0
    reasons = Counter()
    kept_elos = []
    start = time.time()

    while seen < limit:
        headers = chess.pgn.read_headers(pgn)
        if headers is None:
            break
        seen += 1
        try:
            white, black = int(headers["WhiteElo"]), int(headers["BlackElo"])
        except (KeyError, ValueError):
            reasons["no rating"] += 1
            continue

        if min(white, black) < MIN_ELO:
            reasons["a player under 2000"] += 1
        elif base_seconds(headers.get("TimeControl", "-")) < MIN_BASE_SECONDS:
            reasons["bullet"] += 1
        elif headers.get("Termination") != "Normal":
            reasons[f"ended by {headers.get('Termination')}"] += 1
        elif headers.get("Result") not in ("1-0", "0-1", "1/2-1/2"):
            reasons["no result"] += 1
        else:
            reasons["KEPT"] += 1
            kept_elos.append((white + black) / 2)

    secs = time.time() - start
    print(f"Read {seen:,} games' headers in {secs:.1f}s ({seen / secs:,.0f} games/s)\n")
    for reason, n in reasons.most_common():
        print(f"  {reason:<28} {n:>8,}  {100 * n / seen:5.1f}%")
    if kept_elos:
        kept_elos.sort()
        print(f"\nKept games' average rating: median {kept_elos[len(kept_elos) // 2]:.0f}, "
              f"top {kept_elos[-1]:.0f}")


if __name__ == "__main__":
    main()
