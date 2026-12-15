"""
How a chess position and a move become numbers.

Position -> 17 planes of 8x8, each 0 or 1:
  0-5    my pieces:    pawn, knight, bishop, rook, queen, king
  6-11   their pieces: pawn, knight, bishop, rook, queen, king
  12-15  castling rights: my kingside, my queenside, their kingside, their queenside (whole plane 1 or 0)
  16     en passant target square

"My" means the side to move. When Black is to move we mirror the board (flip it top to bottom and
swap the colours), so the network always sees the position from the mover's side, moving "up".

Move -> one number: from_square * 64 + to_square (0 to 4095), on the same mirrored board.
Under-promotions (to a knight, bishop or rook) are treated as queen promotions: they're very rare,
and the bot will always promote to a queen.
"""

import chess
import numpy as np

NUM_PLANES = 17
NUM_MOVES = 64 * 64
PIECE_ORDER = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING]


def canonical(board: chess.Board) -> chess.Board:
    """The board from the side-to-move's point of view: always 'White to move'."""
    return board if board.turn == chess.WHITE else board.mirror()


def encode_board(board: chess.Board) -> np.ndarray:
    """17 x 8 x 8 array of 0/1 (uint8) for the position, from the mover's point of view."""
    b = canonical(board)
    planes = np.zeros((NUM_PLANES, 8, 8), dtype=np.uint8)
    for square, piece in b.piece_map().items():
        row, col = divmod(square, 8)  # row 0 = rank 1, col 0 = file a
        index = PIECE_ORDER.index(piece.piece_type) + (0 if piece.color == chess.WHITE else 6)
        planes[index, row, col] = 1
    planes[12, :, :] = b.has_kingside_castling_rights(chess.WHITE)
    planes[13, :, :] = b.has_queenside_castling_rights(chess.WHITE)
    planes[14, :, :] = b.has_kingside_castling_rights(chess.BLACK)
    planes[15, :, :] = b.has_queenside_castling_rights(chess.BLACK)
    if b.ep_square is not None:
        row, col = divmod(b.ep_square, 8)
        planes[16, row, col] = 1
    return planes


def encode_move(board: chess.Board, move: chess.Move) -> int:
    """The move as a number 0-4095, in the same mirrored frame as encode_board."""
    if board.turn == chess.BLACK:
        move = chess.Move(chess.square_mirror(move.from_square), chess.square_mirror(move.to_square))
    return move.from_square * 64 + move.to_square


def decode_move(board: chess.Board, index: int) -> chess.Move:
    """Turn a move number back into a real move on the real board (used when the bot plays)."""
    from_sq, to_sq = divmod(index, 64)
    if board.turn == chess.BLACK:
        from_sq, to_sq = chess.square_mirror(from_sq), chess.square_mirror(to_sq)
    promotion = None
    piece = board.piece_at(from_sq)
    if piece and piece.piece_type == chess.PAWN and chess.square_rank(to_sq) in (0, 7):
        promotion = chess.QUEEN
    return chess.Move(from_sq, to_sq, promotion=promotion)


def decode_board(planes: np.ndarray) -> chess.Board:
    """Rebuild the (mirrored) board from planes. Only used to check the encoding is right."""
    b = chess.Board(None)
    for index in range(12):
        piece_type = PIECE_ORDER[index % 6]
        color = chess.WHITE if index < 6 else chess.BLACK
        for row, col in zip(*np.nonzero(planes[index])):
            b.set_piece_at(chess.square(int(col), int(row)), chess.Piece(piece_type, color))
    rights = ""
    for plane, letter in zip(range(12, 16), "KQkq"):
        if planes[plane, 0, 0]:
            rights += letter
    b.set_castling_fen(rights or "-")
    b.turn = chess.WHITE
    ep = np.nonzero(planes[16])
    if len(ep[0]):
        b.ep_square = chess.square(int(ep[1][0]), int(ep[0][0]))
    return b
