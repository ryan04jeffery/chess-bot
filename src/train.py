"""Train ChessNet on the processed Lichess positions.

Each step: take a random batch, predict move + result, measure the loss, nudge the weights.
Logs to runs/<name>/ (TensorBoard + results.json) and saves the weights to runs/<name>/model.pt.

    python src/train.py --name first-run --positions 2000000 --epochs 1
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from encoding import NUM_PLANES
from model import ChessNet, count_parameters

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
BIT_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)  # np.packbits stores the first value in the top bit


def load_split(split: str, limit: int | None = None):
    planes = np.load(DATA / f"{split}_planes.npy", mmap_mode="r")
    moves = np.load(DATA / f"{split}_move.npy", mmap_mode="r")
    values = np.load(DATA / f"{split}_value.npy", mmap_mode="r")
    n = len(moves) if limit is None else min(limit, len(moves))
    # Copy into memory (2.7 GB for the full training set; the Mac has 24 GB).
    return np.array(planes[:n]), np.array(moves[:n]), np.array(values[:n])


def to_tensors(planes, moves, values, device):
    """Packed bytes -> 17x8x8 float planes, unpacked on the GPU."""
    packed = torch.from_numpy(planes).to(device)
    bits = (packed.unsqueeze(-1) >> BIT_SHIFTS.to(device)) & 1
    x = bits.reshape(-1, NUM_PLANES, 8, 8).float()
    y_move = torch.from_numpy(moves.astype(np.int64)).to(device)
    y_value = torch.from_numpy(values.astype(np.float32)).to(device)
    return x, y_move, y_value


@torch.no_grad()
def evaluate(model, data, device, batch_size=4096):
    model.eval()
    planes, moves, values = data
    totals = {"policy_loss": 0.0, "value_loss": 0.0, "top1": 0, "top5": 0}
    for i in range(0, len(moves), batch_size):
        x, y_move, y_value = to_tensors(planes[i:i + batch_size], moves[i:i + batch_size],
                                        values[i:i + batch_size], device)
        logits, value = model(x)
        n = len(y_move)
        totals["policy_loss"] += F.cross_entropy(logits, y_move, reduction="sum").item()
        totals["value_loss"] += F.mse_loss(value, y_value, reduction="sum").item()
        top5 = logits.topk(5, dim=1).indices
        totals["top1"] += (top5[:, 0] == y_move).sum().item()
        totals["top5"] += (top5 == y_move.unsqueeze(1)).any(dim=1).sum().item()
    model.train()
    n = len(moves)
    return {
        "policy_loss": totals["policy_loss"] / n,
        "value_loss": totals["value_loss"] / n,
        "top1_accuracy": totals["top1"] / n,
        "top5_accuracy": totals["top5"] / n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--positions", type=int, default=None, help="use only the first N training positions")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--value-weight", type=float, default=1.0)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--channels", type=int, default=128)
    p.add_argument("--val-positions", type=int, default=100_000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    print("loading data...")
    train = load_split("train", args.positions)
    # Fixed random sample of validation positions, the same every run, so runs are comparable.
    val_all = load_split("val")
    val_idx = np.sort(np.random.default_rng(1234).choice(len(val_all[1]), args.val_positions, replace=False))
    val = tuple(a[val_idx] for a in val_all)
    del val_all
    n_train = len(train[1])
    steps = math.ceil(n_train * args.epochs / args.batch_size)
    print(f"train positions: {n_train:,}  steps: {steps:,}  device: {device}")

    model = ChessNet(args.blocks, args.channels).to(device)
    print(f"parameters: {count_parameters(model):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Learning-rate schedule: warm up over the first 2% of steps, then glide down to ~0 (cosine).
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.02)

    writer = SummaryWriter(run_dir)
    history = []
    start = time.time()
    running = {"policy": 0.0, "value": 0.0, "count": 0}

    def log_eval(step):
        metrics = evaluate(model, val, device)
        metrics.update(step=step, positions_seen=step * args.batch_size, minutes=(time.time() - start) / 60)
        history.append(metrics)
        for k in ("policy_loss", "value_loss", "top1_accuracy", "top5_accuracy"):
            writer.add_scalar(f"val/{k}", metrics[k], step)
        print(f"step {step:>7,}  val top1 {metrics['top1_accuracy']:.1%}  top5 {metrics['top5_accuracy']:.1%}  "
              f"policy {metrics['policy_loss']:.3f}  value {metrics['value_loss']:.3f}  "
              f"[{metrics['minutes']:.1f} min]", flush=True)

    log_eval(0)
    for step in range(1, steps + 1):
        idx = np.sort(rng.integers(0, n_train, args.batch_size))  # random positions from all over the month
        x, y_move, y_value = to_tensors(train[0][idx], train[1][idx], train[2][idx], device)

        logits, value = model(x)
        policy_loss = F.cross_entropy(logits, y_move)
        value_loss = F.mse_loss(value, y_value)
        loss = policy_loss + args.value_weight * value_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()

        running["policy"] += policy_loss.item()
        running["value"] += value_loss.item()
        running["count"] += 1
        if step % 100 == 0:
            writer.add_scalar("train/policy_loss", running["policy"] / running["count"], step)
            writer.add_scalar("train/value_loss", running["value"] / running["count"], step)
            writer.add_scalar("train/lr", schedule.get_last_lr()[0], step)
            running = {"policy": 0.0, "value": 0.0, "count": 0}
        if step % args.eval_every == 0 or step == steps:
            log_eval(step)
            torch.save(model.state_dict(), run_dir / "model.pt")

    results = {"args": vars(args), "parameters": count_parameters(model), "train_positions": n_train,
               "final": history[-1], "history": history}
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    writer.close()
    print(f"done in {(time.time() - start) / 60:.1f} min -> {run_dir}")


if __name__ == "__main__":
    main()
