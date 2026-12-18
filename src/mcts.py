"""Monte Carlo Tree Search guided by the network (the AlphaZero recipe, simplified).

Each simulation:
  1. SELECT: walk down the tree, at each step taking the move with the best
     score = Q (how good it has looked so far) + U (curiosity bonus).
     U is big for moves the policy likes and moves we've barely visited; it shrinks with visits.
  2. EXPAND + EVALUATE: at a position we haven't seen, ask the network for move priors and a value.
  3. BACKUP: pass the value back up the path, flipping sign each step (good for me = bad for you).
After all simulations, play the move that was visited most.
"""

import math
from pathlib import Path

import chess
import numpy as np
import torch

from encoding import NUM_PLANES, encode_board, encode_move
from model import ChessNet

ROOT = Path(__file__).resolve().parent.parent
C_PUCT = 1.5  # how strong the curiosity bonus is


class Node:
    __slots__ = ("prior", "visits", "value_sum", "children")

    def __init__(self, prior: float):
        self.prior = prior          # policy head's probability for the move leading here
        self.visits = 0
        self.value_sum = 0.0        # from the point of view of the player who made that move
        self.children: dict[chess.Move, "Node"] = {}

    def q(self) -> float:
        return self.value_sum / self.visits if self.visits else 0.0


class Evaluator:
    """Runs the network on one position: legal-move probabilities + value for the side to move."""

    def __init__(self, model_path: Path = ROOT / "runs" / "run02-20M" / "model.pt", device: str = "cpu"):
        self.device = device
        self.model = ChessNet()
        self.model.load_state_dict(torch.load(model_path, map_location=device))
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, board: chess.Board):
        planes = torch.from_numpy(encode_board(board)).float().unsqueeze(0).to(self.device)
        logits, value = self.model(planes)
        logits = logits[0].cpu().numpy()
        # Only legal moves count. Under-promotions share the queen's number, so keep one move per number.
        moves = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
        scores = np.array([logits[encode_move(board, m)] for m in moves])
        probs = np.exp(scores - scores.max())
        probs /= probs.sum()
        return dict(zip(moves, probs)), float(value.item())


def terminal_value(board: chess.Board):
    """Value for the side to move if the game is over here, else None."""
    if board.is_checkmate():
        return -1.0
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.halfmove_clock >= 100 or board.is_repetition(2)):
        return 0.0
    return None


def mate_first(board: chess.Board, priors: dict) -> dict:
    """If a move checkmates right now, put all the prior on it (mates shared equally).

    Why: once the bot is clearly winning, every move already looks like +1, so nothing pushes the
    search toward the move that actually ends the game, and a mating move the policy rates low may
    never get explored. In 180 games vs Stockfish it missed an available mate-in-one 34% of the
    time. Checking is cheap: only moves that give check can mate.
    """
    mates = []
    for m in priors:
        if board.gives_check(m):
            board.push(m)
            if board.is_checkmate():
                mates.append(m)
            board.pop()
    if not mates:
        return priors
    return {m: (1.0 / len(mates) if m in mates else 0.0) for m in priors}


def search(board: chess.Board, evaluator: Evaluator, simulations: int = 400, mate_rule: bool = True):
    """Returns (best move, root node) after `simulations` rounds of search.

    mate_rule=False turns off `mate_first` (only for measuring what the fix changed).
    """
    mates = mate_first if mate_rule else (lambda _b, pr: pr)
    root = Node(1.0)
    priors, _ = evaluator(board)
    root.children = {m: Node(p) for m, p in mates(board, priors).items()}
    root.visits = 1

    for _ in range(simulations):
        node, path, b = root, [root], board.copy(stack=8)

        # 1. SELECT
        while node.children:
            sqrt_n = math.sqrt(node.visits)
            move, node = max(
                node.children.items(),
                key=lambda kv: kv[1].q() + C_PUCT * kv[1].prior * sqrt_n / (1 + kv[1].visits),
            )
            b.push(move)
            path.append(node)

        # 2. EXPAND + EVALUATE (value is for the side to move in b)
        value = terminal_value(b)
        if value is None:
            priors, value = evaluator(b)
            node.children = {m: Node(p) for m, p in mates(b, priors).items()}

        # 3. BACKUP: the leaf node's move was made by the *other* player, so start with -value.
        for n in reversed(path):
            value = -value
            n.value_sum += value
            n.visits += 1

    best = max(root.children.items(), key=lambda kv: (kv[1].visits, kv[1].prior))[0]  # ties: trust the policy
    return best, root


def pick_move(board: chess.Board, root: Node, rng, sample_plies: int = 20, keep: float = 0.5) -> chess.Move:
    """Variety without playing worse.

    For the first `sample_plies` half-moves (10 each), pick randomly among the moves searched at
    least `keep` (50%) as much as the most-searched move, weighted by visits. After that, always
    play the most-searched move.
    """
    ranked = sorted(root.children.items(), key=lambda kv: (kv[1].visits, kv[1].prior), reverse=True)
    if board.ply() >= sample_plies:
        return ranked[0][0]
    top = ranked[0][1].visits
    close = [(m, n.visits) for m, n in ranked if n.visits >= keep * top]
    return rng.choices([m for m, _ in close], weights=[v for _, v in close])[0]


def policy_move(board: chess.Board, evaluator: Evaluator) -> chess.Move:
    """No search: just the network's top choice (the 'gut feeling' bot)."""
    priors, _ = evaluator(board)
    return max(priors, key=priors.get)


if __name__ == "__main__":
    import time

    ev = Evaluator()
    tests = {
        # Philidor's smothered mate: 1. Qg8+! Rxg8 2. Nf7#. The queen "hangs", but it's mate.
        "smothered mate (Qg8+)": ("r6k/6pp/7N/8/8/1Q6/6PP/6K1 w - - 0 1", "b3g8"),
        # Black's queen is attacked by the e4 knight's fork? No: simple free queen on d5 for White to take.
        "free queen (Nxd5? no, exd5)": ("rnb1kbnr/ppp2ppp/8/3q4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3", "e4d5"),
    }
    for name, (fen, answer) in tests.items():
        board = chess.Board(fen)
        gut = policy_move(board, ev)
        start = time.perf_counter()
        best, root = search(board, ev, simulations=400)
        secs = time.perf_counter() - start
        top = sorted(root.children.items(), key=lambda kv: -kv[1].visits)[:3]
        print(f"\n{name}  (correct: {answer})")
        print(f"  gut feeling: {gut.uci()}   search (400 sims, {secs:.1f}s): {best.uci()}")
        for m, n in top:
            print(f"    {m.uci()}: prior {n.prior:.1%}  visits {n.visits}  value {n.q():+.2f}")
