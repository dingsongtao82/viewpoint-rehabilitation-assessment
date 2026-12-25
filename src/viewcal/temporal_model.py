from __future__ import annotations

import random

import numpy as np


def require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError(
            "PyTorch is required. Run scripts/setup_tcn_environment.ps1 and use "
            ".venv\\Scripts\\python.exe."
        ) from error
    return torch, nn


def set_deterministic_seed(seed: int) -> None:
    torch, _ = require_torch()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))


def standardization_parameters(sequences: np.ndarray):
    mean = sequences.mean(axis=(0, 1), keepdims=True)
    scale = sequences.std(axis=(0, 1), keepdims=True)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def standardize_sequences(sequences, mean, scale):
    return ((np.asarray(sequences, dtype=np.float32) - mean) / scale).astype(np.float32)


def build_tcn(input_signals: int, outputs: int, channels: int,
              kernel_size: int, dilations, dropout: float,
              angle_conditioned: bool = False):
    torch, nn = require_torch()

    class ResidualBlock(nn.Module):
        def __init__(self, width, dilation):
            super().__init__()
            padding = dilation * (kernel_size - 1) // 2
            self.layers = nn.Sequential(
                nn.Conv1d(width, width, kernel_size, padding=padding,
                          dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Conv1d(width, width, kernel_size, padding=padding,
                          dilation=dilation),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

        def forward(self, values):
            return values + self.layers(values)

    class TemporalNetwork(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = nn.Conv1d(input_signals, channels, 1)
            self.blocks = nn.Sequential(*[
                ResidualBlock(channels, int(dilation)) for dilation in dilations
            ])
            design_width = 3 * channels + 2 if angle_conditioned else channels
            self.output = nn.Linear(design_width, outputs)

        def encode(self, values):
            values = values.transpose(1, 2)
            values = self.input_projection(values)
            values = self.blocks(values)
            return values.mean(dim=2)

        def design(self, values, angles=None):
            embedding = self.encode(values)
            if not angle_conditioned:
                return embedding
            if angles is None:
                raise ValueError("Angles are required for the conditioned TCN")
            radians = torch.deg2rad(angles.reshape(-1, 1))
            basis = torch.cat([torch.sin(radians), torch.cos(radians)], dim=1)
            interactions = torch.cat([
                embedding * basis[:, [0]], embedding * basis[:, [1]]
            ], dim=1)
            return torch.cat([embedding, basis, interactions], dim=1)

        def forward(self, values, angles=None):
            return self.output(self.design(values, angles))

    return TemporalNetwork()


def train_tcn(sequences, targets, config, seed, angles=None):
    torch, nn = require_torch()
    set_deterministic_seed(seed)
    conditioned = angles is not None
    model = build_tcn(
        sequences.shape[2], targets.shape[1],
        int(config["temporal_channels"]),
        int(config["temporal_kernel_size"]),
        config["temporal_dilations"],
        float(config["temporal_dropout"]),
        angle_conditioned=conditioned,
    )
    x = torch.from_numpy(np.asarray(sequences, dtype=np.float32))
    y = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    angle_tensor = None if angles is None else torch.from_numpy(
        np.asarray(angles, dtype=np.float32))
    positives = y.sum(dim=0)
    negatives = len(y) - positives
    positive_weight = negatives / torch.clamp(positives, min=1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["temporal_learning_rate"]),
        weight_decay=float(config["temporal_weight_decay"]))
    batch_size = int(config["temporal_batch_size"])
    generator = torch.Generator().manual_seed(seed)
    model.train()
    losses = []
    for _ in range(int(config["temporal_epochs"])):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_angles = None if angle_tensor is None else angle_tensor[batch]
            loss = criterion(model(x[batch], batch_angles), y[batch])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(x))
    return model, losses


def predict_tcn(model, sequences, angles=None, batch_size=256):
    torch, _ = require_torch()
    x = torch.from_numpy(np.asarray(sequences, dtype=np.float32))
    angle_tensor = None if angles is None else torch.from_numpy(
        np.asarray(angles, dtype=np.float32))
    rows = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = start + batch_size
            batch_angles = None if angle_tensor is None else angle_tensor[start:stop]
            logits = model(x[start:stop], batch_angles)
            rows.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(rows)


def parameter_count(model) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()
                   if parameter.requires_grad))
