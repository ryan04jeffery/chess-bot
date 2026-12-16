// Position -> 17x8x8 planes and move -> number, exactly as in src/encoding.py.
// Planes 0-5: my P N B R Q K, 6-11: theirs, 12-15: castling (my K, my Q, their K, their Q),
// 16: en passant square. When Black is to move the board is mirrored (ranks flipped, colours swapped).
import { squareIndex } from "./position.js";

export const NUM_PLANES = 17;
const ORDER = "pnbrqk";

export function encodeBoard(pos) {
  const planes = new Float32Array(NUM_PLANES * 64);
  const mirror = pos.turn() === "b";
  const me = pos.turn();
  pos.game.board().forEach((row, i) =>
    row.forEach((piece) => {
      if (!piece) return;
      let sq = squareIndex(piece.square);
      if (mirror) sq ^= 56; // flip the rank
      const plane = ORDER.indexOf(piece.type) + (piece.color === me ? 0 : 6);
      planes[plane * 64 + sq] = 1;
    }),
  );
  const them = me === "w" ? "b" : "w";
  const mine = pos.game.getCastlingRights(me);
  const theirs = pos.game.getCastlingRights(them);
  [mine.k, mine.q, theirs.k, theirs.q].forEach((on, j) => {
    if (on) planes.fill(1, (12 + j) * 64, (13 + j) * 64);
  });
  if (pos.ep !== null) planes[16 * 64 + (mirror ? pos.ep ^ 56 : pos.ep)] = 1;
  return planes;
}

export function encodeMove(pos, move) {
  let from = squareIndex(move.from);
  let to = squareIndex(move.to);
  if (pos.turn() === "b") {
    from ^= 56;
    to ^= 56;
  }
  return from * 64 + to;
}
