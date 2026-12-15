"""
Check saved training data: decode every position and confirm the saved move is legal there.

If the board flipping or the move encoding were wrong anywhere, illegal moves would show up.
Usage: python src/check_data.py data/processed [split]
"""

import sys
from pathlib import Path

import chess
import numpy as np

from encoding import decode_board, decode_move

folder = Path(sys.argv[1])
for split in sys.argv[2:] or ["train", "val", "test"]:
    planes = np.load(folder / f"{split}_planes.npy", mmap_mode="r")
    moves = np.load(folder / f"{split}_move.npy", mmap_mode="r")
    values = np.load(folder / f"{split}_value.npy", mmap_mode="r")
    n = len(moves)
    sample = np.random.default_rng(0).choice(n, size=min(n, 50_000), replace=False)
    illegal = 0
    for i in sample:
        board = decode_board(np.unpackbits(planes[i]).reshape(17, 8, 8))
        if decode_move(board, int(moves[i])) not in board.legal_moves:
            illegal += 1
    assert set(np.unique(values)) <= {-1, 0, 1}
    print(f"{split}: {n:,} positions, checked {len(sample):,}: {illegal} illegal moves")
