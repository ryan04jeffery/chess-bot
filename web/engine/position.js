// A chess position plus the extra history the bot needs, matching the Python version exactly:
//  - the en passant square after ANY two-square pawn move (python-chess sets it even when no
//    capture is possible, and the network was trained that way)
//  - the positions since the last irreversible move, for spotting repetitions
import { Chess } from "chess.js";

export const squareIndex = (sq) => (sq.charCodeAt(1) - 49) * 8 + (sq.charCodeAt(0) - 97); // a1 = 0, h8 = 63
const squareName = (i) => String.fromCharCode(97 + (i % 8)) + String.fromCharCode(49 + (i >> 3));

export class Position {
  constructor(uciMoves = []) {
    this.game = new Chess();
    this.ep = null; // en passant square index, or null
    this.hist = [{ key: this.key(), irreversible: true }];
    this.undoStack = [];
    for (const u of uciMoves) this.pushUci(u);
  }

  key() {
    return this.game.fen().split(" ").slice(0, 4).join(" ");
  }

  turn() {
    return this.game.turn(); // "w" or "b"
  }

  halfmoveClock() {
    return Number(this.game.fen().split(" ")[4]);
  }

  legalMoves() {
    // Under-promotions share the queen's move number, so the bot only considers queen promotions.
    return this.game
      .moves({ verbose: true })
      .filter((m) => !m.promotion || m.promotion === "q")
      .map((m) => ({
        from: m.from,
        to: m.to,
        promotion: m.promotion,
        uci: m.from + m.to + (m.promotion || ""),
        mate: m.san.endsWith("#"), // chess.js marks checkmating moves in their notation
      }));
  }

  push(move) {
    const fenBefore = this.game.fen().split(" ");
    const done = this.game.move({ from: move.from, to: move.to, promotion: move.promotion });
    const fenAfter = this.game.fen().split(" ");
    const irreversible =
      Boolean(done.captured) || done.piece === "p" || fenBefore[2] !== fenAfter[2] || fenBefore[3] !== "-";
    this.undoStack.push(this.ep);
    const from = squareIndex(done.from);
    const to = squareIndex(done.to);
    this.ep = done.piece === "p" && Math.abs(to - from) === 16 ? (from + to) / 2 : null;
    this.hist.push({ key: fenAfter.slice(0, 4).join(" "), irreversible });
  }

  pushUci(uci) {
    this.push({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
  }

  undo() {
    this.game.undo();
    this.ep = this.undoStack.pop();
    this.hist.pop();
  }

  // Has the current position appeared before (at least twice in total), looking back no further
  // than `windowStart` and stopping at an irreversible move? Same rule as python-chess
  // is_repetition(2) on a board copied with the last 8 moves.
  isRepetition(windowStart = 0) {
    const key = this.hist[this.hist.length - 1].key;
    let count = 0;
    for (let i = this.hist.length - 1; i >= windowStart; i--) {
      if (this.hist[i].key === key && ++count >= 2) return true;
      if (this.hist[i].irreversible) break;
    }
    return false;
  }

  epSquareName() {
    return this.ep === null ? null : squareName(this.ep);
  }
}
