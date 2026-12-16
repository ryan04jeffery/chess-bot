// Monte Carlo Tree Search, a line-by-line port of src/mcts.py.
import { encodeBoard, encodeMove } from "./encoding.js";

const C_PUCT = 1.5;

class Node {
  constructor(prior, move = null) {
    this.prior = prior;
    this.move = move;
    this.visits = 0;
    this.valueSum = 0;
    this.children = null; // filled in when the position is first evaluated
  }
  q() {
    return this.visits ? this.valueSum / this.visits : 0;
  }
}

// Wraps an ONNX Runtime session: position -> legal-move probabilities + value for the side to move.
export function makeEvaluator(ort, session) {
  return async (pos) => {
    const input = new ort.Tensor("float32", encodeBoard(pos), [1, 17, 8, 8]);
    const out = await session.run({ planes: input });
    const logits = out.policy.data;
    const moves = pos.legalMoves();
    const scores = moves.map((m) => logits[encodeMove(pos, m)]);
    const max = Math.max(...scores);
    const exps = scores.map((s) => Math.exp(s - max));
    const total = exps.reduce((a, b) => a + b, 0);
    return { moves, priors: exps.map((e) => e / total), value: out.value.data[0] };
  };
}

function terminalValue(pos, windowStart) {
  const g = pos.game;
  if (g.isCheckmate()) return -1;
  if (g.isStalemate() || g.isInsufficientMaterial() || pos.halfmoveClock() >= 100 || pos.isRepetition(windowStart))
    return 0;
  return null;
}

// Same rule as mate_first in Python: if a move checkmates right now, it gets all the prior.
function expand(node, { moves, priors }) {
  const mates = moves.filter((m) => m.mate).length;
  node.children = moves.map((m, i) => new Node(mates ? (m.mate ? 1 / mates : 0) : priors[i], m));
}

export async function search(pos, evaluate, simulations = 400, onProgress = null) {
  const root = new Node(1);
  expand(root, await evaluate(pos));
  root.visits = 1;
  const windowStart = Math.max(0, pos.hist.length - 1 - 8); // the Python bot keeps the last 8 moves

  for (let s = 0; s < simulations; s++) {
    let node = root;
    const path = [root];
    let pushed = 0;

    // 1. SELECT
    while (node.children && node.children.length) {
      const sqrtN = Math.sqrt(node.visits);
      let best = null;
      let bestScore = -Infinity;
      for (const c of node.children) {
        const score = c.q() + (C_PUCT * c.prior * sqrtN) / (1 + c.visits);
        if (score > bestScore) {
          bestScore = score;
          best = c;
        }
      }
      pos.push(best.move);
      pushed++;
      node = best;
      path.push(node);
    }

    // 2. EXPAND + EVALUATE
    let value = terminalValue(pos, windowStart);
    if (value === null) {
      const result = await evaluate(pos);
      expand(node, result);
      value = result.value;
    }

    // 3. BACKUP
    for (let i = path.length - 1; i >= 0; i--) {
      value = -value;
      path[i].valueSum += value;
      path[i].visits++;
    }
    for (let i = 0; i < pushed; i++) pos.undo();
    if (onProgress && (s + 1) % 20 === 0) onProgress(s + 1);
  }

  const best = root.children.reduce((a, b) =>
    b.visits > a.visits || (b.visits === a.visits && b.prior > a.prior) ? b : a,
  );
  return { move: best.move, root };
}

// Variety in the opening (same rule as pick_move in Python): for the first 10 moves each, pick among
// moves searched at least half as much as the top one, weighted by visits; then always the top move.
export function pickMove(pos, root, random = Math.random, samplePlies = 20, keep = 0.5) {
  const ranked = [...root.children].sort((a, b) => b.visits - a.visits || b.prior - a.prior);
  if (pos.hist.length - 1 >= samplePlies) return ranked[0].move;
  const close = ranked.filter((c) => c.visits >= keep * ranked[0].visits);
  const total = close.reduce((a, c) => a + c.visits, 0);
  let r = random() * total;
  for (const c of close) {
    r -= c.visits;
    if (r <= 0) return c.move;
  }
  return close[0].move;
}
