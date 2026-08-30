"""ConvLSTM residual-correction layer -- Report Section 7.1.

WHAT THE REPORT ASKS FOR
------------------------
"a neural network (specifically an LSTM/ConvLSTM) that learns from historical
data where the physics-based model tends to be wrong, and corrects it".
Crucially, Section 7.2 is explicit that the ML layer must NOT try to predict the
flood from scratch -- with two events there is nowhere near enough data -- but
only to learn a smaller, constrained residual.

This module implements exactly that: the physics model's output is an INPUT
channel, and the network predicts a correction to it.

================================================================================
 HOW LITTLE DATA THIS IS -- READ BEFORE QUOTING ANY SKILL SCORE
================================================================================
The report anticipates two training events. The measured reality for Kolhapur is
worse than that:

  * 2019 -- NO Sentinel-1 exists over Kolhapur during the monsoon, so there is
    no flood-extent ground truth at all. It cannot be trained or validated on.
  * 2021 -- exactly ONE usable SAR acquisition (2021-07-22 06:25 IST).

So the ML layer is fitted against **one observed flood map**. That is a single
spatial pattern, not a time series of events. Consequences:

  1. A random pixel split would be meaningless -- neighbouring pixels are
     strongly autocorrelated, so a random test pixel is effectively memorised
     from its neighbours. This module therefore uses **spatial block
     cross-validation**: the AOI is cut into large contiguous blocks, and whole
     blocks are held out. That is the only honest split available here.
  2. Even so, what is being measured is generalisation ACROSS SPACE within one
     storm, NOT across storms. Nothing here demonstrates that the correction
     transfers to a different event. It cannot, until more events are observed.
  3. The network is deliberately tiny (~10k parameters). A larger one would
     simply memorise the single target.

Anyone presenting these numbers must say "spatial cross-validation on a single
observed flood extent", not "validated on the 2019 and 2021 events".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..common.logging_utils import get_logger

log = get_logger("layer4.ml")


# ---------------------------------------------------------------------------
# ConvLSTM
# ---------------------------------------------------------------------------
class ConvLSTMCell(nn.Module):
    """A single ConvLSTM cell (Shi et al. 2015).

    Identical in structure to an LSTM cell, except every gate is computed by a
    2-D convolution instead of a matrix multiply. That is what lets it carry a
    spatial hidden state through time -- the property the report wants for
    "sequences of images (like a satellite-derived water map changing from pass
    to pass)".
    """

    def __init__(self, in_channels: int, hidden_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        # One convolution produces all four gates at once (input, forget,
        # output, candidate), which is the standard efficiency trick.
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size,
            padding=padding,
        )

    def forward(self, x, state):
        h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_state(self, batch, shape, device):
        h = torch.zeros(batch, self.hidden_channels, *shape, device=device)
        return h, h.clone()


class FloodCorrectionNet(nn.Module):
    """ConvLSTM stack predicting a LOGIT CORRECTION to the physics model.

    The final output is::

        logit(P_corrected) = logit(P_physics) + delta

    where ``delta`` is what the network learns. This parameterisation is the
    heart of the "correction layer" idea:

      * With ``delta = 0`` the model reproduces the physics output exactly, so
        an untrained or unhelpful network degrades to the physics baseline
        rather than to noise.
      * The network only has to learn where the physics is wrong and by how
        much -- a far smaller function than the flood map itself.

    The final convolution is zero-initialised so training genuinely starts from
    "physics is right everywhere" and moves away only where the data insists.
    """

    def __init__(self, in_channels: int, hidden_channels=(16, 16), kernel_size: int = 3):
        super().__init__()
        self.cells = nn.ModuleList()
        prev = in_channels
        for hc in hidden_channels:
            self.cells.append(ConvLSTMCell(prev, hc, kernel_size))
            prev = hc
        self.head = nn.Conv2d(prev, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, seq, physics_logit):
        """``seq``: (B, T, C, H, W). ``physics_logit``: (B, 1, H, W)."""
        b, t, _, h, w = seq.shape
        states = [cell.init_state(b, (h, w), seq.device) for cell in self.cells]
        for step in range(t):
            x = seq[:, step]
            for i, cell in enumerate(self.cells):
                states[i] = cell(x, states[i])
                x = states[i][0]
        delta = self.head(x)
        return physics_logit + delta, delta


# ---------------------------------------------------------------------------
# Training data assembly
# ---------------------------------------------------------------------------
def _logit(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def depth_to_probability(depth_m: np.ndarray, min_depth_m: float = 0.05, width: float = 0.10) -> np.ndarray:
    """Turn a physics depth field into a flood PROBABILITY.

    A hard depth threshold gives the correction layer nothing to work with near
    the boundary, where the physics is least certain. A logistic ramp centred on
    the reporting threshold preserves that uncertainty.
    """
    return (1.0 / (1.0 + np.exp(-(depth_m - min_depth_m) / width))).astype("float32")


@dataclass
class TrainingSample:
    """One (sequence, physics, target) triple covering the whole AOI."""

    sequence: np.ndarray      # (T, C, H, W)
    physics_prob: np.ndarray  # (H, W)
    target: np.ndarray        # (H, W) binary
    valid: np.ndarray         # (H, W) bool -- cells eligible for loss
    channel_names: list[str] = field(default_factory=list)


def build_sample(
    physics_sequence: list[np.ndarray],
    static_features: dict[str, np.ndarray],
    target_mask: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_depth_m: float = 0.05,
) -> TrainingSample:
    """Assemble the model input from physics depths plus static predictors.

    ``physics_sequence`` is a list of depth rasters at successive lead-up times
    (oldest first); the last one corresponds to the target instant.
    """
    static_order = sorted(static_features)
    stat = np.stack([_normalise(static_features[k]) for k in static_order])  # (S,H,W)

    frames = []
    for depth in physics_sequence:
        prob = depth_to_probability(depth, min_depth_m)
        frame = np.concatenate([prob[None], _normalise(depth)[None], stat], axis=0)
        frames.append(frame)
    sequence = np.stack(frames).astype("float32")  # (T, C, H, W)

    physics_prob = depth_to_probability(physics_sequence[-1], min_depth_m)
    if valid_mask is None:
        valid_mask = np.ones(target_mask.shape, dtype=bool)

    return TrainingSample(
        sequence=sequence,
        physics_prob=physics_prob.astype("float32"),
        target=target_mask.astype("float32"),
        valid=valid_mask,
        channel_names=["physics_prob", "physics_depth"] + static_order,
    )


def _normalise(a: np.ndarray) -> np.ndarray:
    """Robust 0-1 scaling by 1st/99th percentile, NaN-safe."""
    a = np.asarray(a, dtype="float32")
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return np.zeros_like(a)
    lo, hi = np.percentile(finite, [1, 99])
    if hi - lo < 1e-9:
        return np.zeros_like(a)
    out = (a - lo) / (hi - lo)
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype("float32")


def spatial_blocks(shape: tuple[int, int], n_blocks: int = 4) -> np.ndarray:
    """Label the grid with contiguous blocks for spatial cross-validation.

    Returns an int array of block ids. Blocks are large and contiguous so that
    a held-out block shares almost no spatial autocorrelation with the training
    data -- unlike a random pixel split, which would leak badly.
    """
    h, w = shape
    side = int(np.ceil(np.sqrt(n_blocks)))
    rows = np.minimum((np.arange(h) * side // h), side - 1)
    cols = np.minimum((np.arange(w) * side // w), side - 1)
    ids = rows[:, None] * side + cols[None, :]
    return ids.astype("int32")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_fold(
    sample: TrainingSample,
    train_mask: np.ndarray,
    cfg_ml: dict,
    device: str = "cpu",
    verbose: bool = True,
) -> tuple[FloodCorrectionNet, list[float]]:
    """Train the correction network on the cells selected by ``train_mask``."""
    torch.manual_seed(int(cfg_ml.get("seed", 42)))
    np.random.seed(int(cfg_ml.get("seed", 42)))

    seq = torch.from_numpy(sample.sequence[None]).to(device)          # (1,T,C,H,W)
    phys_logit = torch.from_numpy(_logit(sample.physics_prob)[None, None]).to(device)
    target = torch.from_numpy(sample.target[None, None]).to(device)

    loss_mask = torch.from_numpy(
        (train_mask & sample.valid).astype("float32")[None, None]
    ).to(device)

    net = FloodCorrectionNet(
        in_channels=sample.sequence.shape[1],
        hidden_channels=tuple(cfg_ml["hidden_channels"]),
        kernel_size=int(cfg_ml["kernel_size"]),
    ).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg_ml["learning_rate"]))

    # Class imbalance: flooded cells are a small minority. Without a positive
    # weight the network's cheapest solution is to predict "never flooded".
    n_pos = float((sample.target * (train_mask & sample.valid)).sum())
    n_neg = float((train_mask & sample.valid).sum() - n_pos)
    pos_weight = torch.tensor([min(max(n_neg / max(n_pos, 1.0), 1.0), 50.0)], device=device)
    if verbose:
        log.info("Fold: %d train cells, %d positive (%.2f%%), pos_weight %.1f",
                 int((train_mask & sample.valid).sum()), int(n_pos),
                 100 * n_pos / max((train_mask & sample.valid).sum(), 1), float(pos_weight))

    lossfn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    history = []
    for epoch in range(int(cfg_ml["epochs"])):
        net.train()
        opt.zero_grad()
        logits, delta = net(seq, phys_logit)
        raw = lossfn(logits, target)
        loss = (raw * loss_mask).sum() / loss_mask.sum().clamp(min=1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        history.append(float(loss))
        if verbose and (epoch % 10 == 0 or epoch == int(cfg_ml["epochs"]) - 1):
            log.info("  epoch %3d  loss %.5f  |delta| mean %.3f",
                     epoch, float(loss), float(delta.abs().mean()))
    return net, history


@torch.no_grad()
def predict(net: FloodCorrectionNet, sample: TrainingSample, device: str = "cpu") -> np.ndarray:
    """Corrected flood probability over the whole AOI."""
    net.eval()
    seq = torch.from_numpy(sample.sequence[None]).to(device)
    phys_logit = torch.from_numpy(_logit(sample.physics_prob)[None, None]).to(device)
    logits, _ = net(seq, phys_logit)
    return torch.sigmoid(logits)[0, 0].cpu().numpy().astype("float32")


def save(net: FloodCorrectionNet, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)
    log.info("Model saved -> %s", path)


def load(path: Path, in_channels: int, cfg_ml: dict, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    net = FloodCorrectionNet(
        in_channels=in_channels,
        hidden_channels=tuple(cfg_ml["hidden_channels"]),
        kernel_size=int(cfg_ml["kernel_size"]),
    ).to(device)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt.get("meta", {})
