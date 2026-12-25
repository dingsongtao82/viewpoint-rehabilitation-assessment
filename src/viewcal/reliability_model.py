from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .temporal_model import require_torch, set_deterministic_seed


def build_residual_tcn(input_signals, outputs, channels, kernel_size,
                       dilations, dropout):
    torch, nn = require_torch()

    class ResidualBlock(nn.Module):
        def __init__(self, width, dilation):
            super().__init__()
            padding = dilation * (kernel_size - 1) // 2
            self.layers = nn.Sequential(
                nn.Conv1d(width, width, kernel_size, padding=padding,
                          dilation=dilation),
                nn.ReLU(), nn.Dropout(dropout),
                nn.Conv1d(width, width, kernel_size, padding=padding,
                          dilation=dilation),
                nn.ReLU(), nn.Dropout(dropout),
            )

        def forward(self, values):
            return values + self.layers(values)

    class ResidualViewTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_projection = nn.Conv1d(input_signals, channels, 1)
            self.blocks = nn.Sequential(*[
                ResidualBlock(channels, int(dilation))
                for dilation in dilations
            ])
            self.fixed_head = nn.Linear(channels, outputs)
            self.residual_head = nn.Linear(3 * channels + 2, outputs)

        def encode(self, values):
            values = self.input_projection(values.transpose(1, 2))
            return self.blocks(values).mean(dim=2)

        def forward(self, values, angles):
            embedding = self.encode(values)
            radians = torch.deg2rad(angles.reshape(-1, 1))
            basis = torch.cat([torch.sin(radians), torch.cos(radians)], 1)
            design = torch.cat([
                embedding, basis, embedding * basis[:, [0]],
                embedding * basis[:, [1]],
            ], 1)
            fixed = self.fixed_head(embedding)
            correction = self.residual_head(design)
            return fixed, fixed + correction, embedding, correction

    return ResidualViewTCN()


def grouped_batches(group_ids, batch_size, generator, torch):
    unique = torch.unique(group_ids, sorted=True)
    order = unique[torch.randperm(len(unique), generator=generator)]
    groups_per_batch = max(1, int(batch_size) // 3)
    for start in range(0, len(order), groups_per_batch):
        selected = order[start:start + groups_per_batch]
        yield torch.nonzero(
            torch.isin(group_ids, selected), as_tuple=False).reshape(-1)


def view_consistency_loss(embedding, group_ids, torch):
    normalized = torch.nn.functional.normalize(embedding, dim=1)
    losses = []
    for group in torch.unique(group_ids):
        rows = normalized[group_ids == group]
        if len(rows) > 1:
            centroid = rows.mean(dim=0, keepdim=True)
            losses.append(torch.mean((rows - centroid) ** 2))
    if not losses:
        return embedding.new_tensor(0.0)
    return torch.stack(losses).mean()


def parameter_count(model):
    return int(sum(parameter.numel() for parameter in model.parameters()
                   if parameter.requires_grad))


def train_residual_tcn(sequences, targets, angles, group_ids, config, seed):
    torch, nn = require_torch()
    set_deterministic_seed(seed)
    model = build_residual_tcn(
        sequences.shape[2], targets.shape[1],
        int(config["temporal_channels"]),
        int(config["temporal_kernel_size"]),
        config["temporal_dilations"],
        float(config["temporal_dropout"]),
    )
    x = torch.from_numpy(np.asarray(sequences, dtype=np.float32))
    y = torch.from_numpy(np.asarray(targets, dtype=np.float32))
    angle_tensor = torch.from_numpy(np.asarray(angles, dtype=np.float32))
    groups = torch.from_numpy(np.asarray(group_ids, dtype=np.int64))
    positives = y.sum(dim=0)
    positive_weight = (len(y) - positives) / torch.clamp(positives, min=1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["temporal_learning_rate"]),
        weight_decay=float(config["temporal_weight_decay"]))
    generator = torch.Generator().manual_seed(seed)
    history = []
    model.train()
    for _ in range(int(config["temporal_epochs"])):
        totals = np.zeros(5, dtype=float)
        seen = 0
        for batch in grouped_batches(
                groups, int(config["temporal_batch_size"]), generator, torch):
            optimizer.zero_grad(set_to_none=True)
            fixed, residual, embedding, correction = model(
                x[batch], angle_tensor[batch])
            fixed_loss = criterion(fixed, y[batch])
            residual_loss = criterion(residual, y[batch])
            consistency = view_consistency_loss(
                embedding, groups[batch], torch)
            residual_l1 = correction.abs().mean()
            loss = (fixed_loss + residual_loss +
                    float(config["gated_consistency_weight"]) * consistency +
                    float(config["gated_residual_l1_weight"]) * residual_l1)
            loss.backward()
            optimizer.step()
            count = len(batch)
            values = [loss, fixed_loss, residual_loss, consistency, residual_l1]
            totals += np.asarray([float(value.detach()) for value in values]) * count
            seen += count
        history.append((totals / seen).tolist())
    return model, np.asarray(history, dtype=float)


def predict_residual_tcn(model, sequences, angles, batch_size=256):
    torch, _ = require_torch()
    x = torch.from_numpy(np.asarray(sequences, dtype=np.float32))
    angle_tensor = torch.from_numpy(np.asarray(angles, dtype=np.float32))
    fixed_rows, residual_rows, embedding_rows, correction_rows = [], [], [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            stop = start + batch_size
            fixed, residual, embedding, correction = model(
                x[start:stop], angle_tensor[start:stop])
            fixed_rows.append(torch.sigmoid(fixed).cpu().numpy())
            residual_rows.append(torch.sigmoid(residual).cpu().numpy())
            embedding_rows.append(embedding.cpu().numpy())
            correction_rows.append(correction.cpu().numpy())
    return (np.vstack(fixed_rows), np.vstack(residual_rows),
            np.vstack(embedding_rows), np.vstack(correction_rows))


def nearest_angle_distance(angles, training_angles):
    angles = np.asarray(angles, dtype=float).reshape(-1, 1)
    training = np.asarray(training_angles, dtype=float).reshape(1, -1)
    if training.size == 0:
        raise ValueError("At least one training angle is required")
    difference = (angles - training + 180.0) % 360.0 - 180.0
    return np.min(np.abs(difference), axis=1)


def support_weight(distance, scale_degrees):
    distance = np.asarray(distance, dtype=float)
    return np.exp(-np.square(distance / float(scale_degrees)))


def gate_design(base_features, fixed_probability, residual_probability):
    fixed_probability = np.asarray(fixed_probability, dtype=float)
    residual_probability = np.asarray(residual_probability, dtype=float)
    return np.column_stack([
        np.asarray(base_features, dtype=float),
        np.abs(fixed_probability - 0.5),
        np.abs(residual_probability - 0.5),
        np.abs(residual_probability - fixed_probability),
    ])


def gate_target(y, fixed_probability, residual_probability):
    y = np.asarray(y, dtype=float)
    fixed = np.clip(fixed_probability, 1e-6, 1.0 - 1e-6)
    residual = np.clip(residual_probability, 1e-6, 1.0 - 1e-6)
    fixed_loss = -(y * np.log(fixed) + (1.0 - y) * np.log(1.0 - fixed))
    residual_loss = -(y * np.log(residual) +
                      (1.0 - y) * np.log(1.0 - residual))
    return (residual_loss < fixed_loss).astype(int)


def fit_reliability_gate(design, target):
    target = np.asarray(target, dtype=int)
    if len(np.unique(target)) < 2:
        return float(target[0])
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, class_weight="balanced", solver="liblinear",
            max_iter=2000, random_state=20261225),
    )
    return model.fit(np.asarray(design, dtype=float), target)


def predict_reliability_gate(model, design):
    if isinstance(model, float):
        return np.full(len(design), model, dtype=float)
    return model.predict_proba(np.asarray(design, dtype=float))[:, 1]
