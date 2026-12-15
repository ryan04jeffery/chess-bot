"""The chess network: a residual CNN with a policy head and a value head.

Board planes (17x8x8) -> stem conv -> N residual blocks -> two heads:
  policy: a score (logit) for each of the 4096 from*64+to moves
  value:  one number in [-1, 1], how good the position is for the side to move
"""

import torch
from torch import nn

from encoding import NUM_MOVES, NUM_PLANES


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions, then add the block's input back (the skip connection)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return torch.relu(x + out)  # the "+ x" is the shortcut


class ChessNet(nn.Module):
    def __init__(self, blocks: int = 10, channels: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(NUM_PLANES, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])

        # Policy head: shrink to 32 feature maps, then one score per move.
        self.policy = nn.Sequential(
            nn.Conv2d(channels, 32, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 64, NUM_MOVES),
        )

        # Value head: shrink to 1 feature map, a small hidden layer, then tanh to [-1, 1].
        self.value = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh(),
        )

    def forward(self, planes):
        x = self.tower(self.stem(planes))
        return self.policy(x), self.value(x).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import time

    model = ChessNet()
    print(f"parameters: {count_parameters(model):,}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    batch = torch.rand(256, NUM_PLANES, 8, 8, device=device)
    with torch.no_grad():
        policy, value = model(batch)
        if device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            model(batch)
        if device == "mps":
            torch.mps.synchronize()
    elapsed = (time.perf_counter() - start) / 10
    print(f"policy {tuple(policy.shape)}, value {tuple(value.shape)}")
    print(f"{device}: {256 / elapsed:,.0f} positions/second (forward only)")
