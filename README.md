# Can you beat my chess bot?

**Play it: [chess.ryanjeffery.dev](https://chess.ryanjeffery.dev)**

![Playing the bot: it shows its top candidate moves and who it thinks is winning](docs/demo.gif)

A chess bot built the way AlphaZero-style engines are, on a laptop budget: a neural network
learns from strong human games, and a search looks ahead before every move. It runs entirely in
your browser.

> **How this was built:** I directed the project and made the design decisions (what data, what
> network, how to search, how to measure it); the code was written with AI coding tools. Every
> result below comes from scripts in this repo.

## Results

| What | Result |
| --- | --- |
| Training data | 22.3 million positions from 303,840 Lichess games (January 2017), both players rated 2000+, blitz or slower |
| Move prediction on unseen games | **50.4%** top-1, **88.2%** top-5 (random legal move: ~3%) |
| Puzzles solved half the time | ~1200-rated with the network alone → **~2400-rated** with search |
| Search bot vs network alone | **40–0** |
| Strength vs Stockfish 19 (fixed levels, 180 games) | **≈ 2,360 ± 82** on Stockfish's UCI_Elo scale |
| Browser vs Python bot (100 positions) | Same move 100/100 |
| Speed in the browser (400 rounds of search) | ~1–2 s per move on a laptop, ~5 s on an iPhone |

**Read the rating with care.** Stockfish's strength levels are calibrated against other engines,
not people, and each level on its own suggested a different number (about 1,900 against the
weakest, 2,650 against the strongest). So it's "roughly 2,200–2,600 on an engine scale", not a
Lichess or Chess.com rating. It was also measured before the mate-in-one fix below.

## How it works

1. **Data** (`src/prepare_data.py`). Games from the [Lichess open database](https://database.lichess.org)
   (CC0), filtered to both players 2000+, base time ≥ 3 minutes, normal endings. Each position is
   17 planes of 8×8 (my pieces, their pieces, castling rights, en passant), always from the side
   to move's point of view; the labels are the move played and the final result. Split 90/5/5
   **by game**, so no game is in both training and testing.
2. **Network** (`src/model.py`). A residual CNN: 10 blocks of 128 channels, a policy head that
   scores all 4,096 from-to moves, and a value head that predicts the result (−1 to +1).
   11.4M weights.
3. **Training** (`src/train.py`). One pass over 20M positions, AdamW with a one-cycle learning-rate
   schedule, cross-entropy + mean-squared-error loss. 91 minutes on an Apple M4 Pro GPU (MPS).
4. **Search** (`src/mcts.py`). PUCT Monte Carlo tree search, as in AlphaZero: the policy suggests
   moves, the value judges positions, 400 simulations per move. Variety in the first 10 moves comes
   from sampling among moves searched at least half as much as the best one.
5. **Measurement** (`src/puzzles.py`, `src/match.py`, `src/rating.py`). Lichess puzzles by rating
   band, the search bot against the network alone, and matches against Stockfish 19 with
   `UCI_LimitStrength` at six levels, fitted by maximum likelihood.
6. **Browser** (`src/export_onnx.py`, `web/`). Exported to ONNX with half-precision weights (23 MB,
   99.98% identical top moves), search rewritten in JavaScript, run in a Web Worker with
   [ONNX Runtime Web](https://onnxruntime.ai). `web/engine/parity.test.js` checks the browser bot
   against the Python bot, and deploys fail if they disagree.

### A bug found by playing it

After playing it, I noticed it won the middlegame and then wandered around instead of
checkmating. Measured on the Stockfish games: it had a mate in one available 137 times and missed
46 of them. Once it's clearly winning, every move already looks like a win, so nothing pushed the
search toward the move that ends the game. Now any move that checkmates on the spot gets the
search's full attention (`mate_first` in `src/mcts.py`, mirrored in `web/engine/mcts.js`).

## Running it yourself

```bash
# Python 3.12. One month of games needs about 10 GB free.
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/raw && curl -o data/raw/lichess_2017-01.pgn.zst \
  https://database.lichess.org/standard/lichess_db_standard_rated_2017-01.pgn.zst
python src/prepare_data.py data/raw/lichess_2017-01.pgn.zst data/processed
python src/train.py --name my-run   # → runs/my-run/model.pt
python src/play.py                  # play it in the terminal
python src/export_onnx.py           # → web/public/model/model-fp16.onnx

# Website
cd web && npm ci && npm run dev
```

The trained model the site uses is attached to the
[`model-v1` release](https://github.com/ryan04jeffery/chess-bot/releases/tag/model-v1).

## Credits

- Games and puzzles: [Lichess open database](https://database.lichess.org) (CC0).
- Board: [cm-chessboard](https://github.com/shaack/cm-chessboard) (MIT). Pieces by Cburnett
  (CC BY-SA 3.0). Rules: [chess.js](https://github.com/jhlywa/chess.js) (BSD-2-Clause) and
  [python-chess](https://github.com/niklasf/python-chess) (GPL-3.0, used for training and testing).
- Rating reference: [Stockfish](https://stockfishchess.org) (GPL-3.0, used only to measure strength).
- The approach follows AlphaZero (Silver et al., 2018) and Leela Chess Zero.

## Contributions

This is a personal project, so it doesn't take issues or pull requests. You're welcome to fork it.
