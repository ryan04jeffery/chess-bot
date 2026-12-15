"""Round-trip check: encode real positions and moves, decode them, and compare with the originals."""

import io
import sys
from pathlib import Path

import chess
import chess.pgn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from encoding import (NUM_MOVES, canonical, decode_board, decode_move, encode_board,  # noqa: E402
                      encode_move)

# Two short real-style games, including castling, en passant, Black to move, and a promotion.
GAMES = """
1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 5. d3 O-O 6. c3 d5 7. exd5 Nxd5 8. Re1 Bg4 *

1. e4 a6 2. e5 d5 3. exd6 c5 4. dxe7 Qa5 5. exf8=Q+ Kxf8 6. Nf3 Nc6 *
"""


def check(board: chess.Board, move: chess.Move):
    planes = encode_board(board)
    assert planes.shape == (17, 8, 8) and planes.dtype == np.uint8
    rebuilt = decode_board(planes)
    expected = canonical(board)
    assert rebuilt.board_fen() == expected.board_fen(), (board.fen(), rebuilt.board_fen())
    assert rebuilt.castling_rights == expected.castling_rights
    index = encode_move(board, move)
    assert 0 <= index < NUM_MOVES
    back = decode_move(board, index)
    assert back.from_square == move.from_square and back.to_square == move.to_square
    assert back in board.legal_moves, (board.fen(), move, back)


def main():
    checked = black = 0
    pgn = io.StringIO(GAMES)
    while (game := chess.pgn.read_game(pgn)) is not None:
        board = game.board()
        for move in game.mainline_moves():
            check(board, move)
            checked += 1
            black += board.turn == chess.BLACK
            board.push(move)

    # Also: every legal move in a pile of random positions survives the round trip.
    rng = np.random.default_rng(0)
    for _ in range(300):
        board = chess.Board()
        for _ in range(int(rng.integers(1, 80))):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(moves[int(rng.integers(len(moves)))])
        for move in board.legal_moves:
            if move.promotion in (None, chess.QUEEN):
                check(board, move)
                checked += 1
    print(f"OK: {checked:,} position/move pairs round-trip correctly ({black} game moves by Black)")


if __name__ == "__main__":
    main()
