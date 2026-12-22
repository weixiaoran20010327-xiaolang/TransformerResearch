import json
import os
import tempfile
from pathlib import Path

import numpy as np


def atomic_save_npz(path, arrays):
    """Atomically save NumPy arrays without overwriting a valid checkpoint
    if writing fails.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            suffix=".npz",
            delete=False,
        ) as f:
            temp_path = Path(f.name)

            np.savez(f, **arrays)

            f.flush()
            os.fsync(f.fileno())

        os.replace(temp_path, path)

    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_checkpoint(
    path,
    model,
    optimizer,
    train_loader,
    *,
    epoch,
    best_val_loss,
    model_config,
):
    """Save a complete epoch-boundary training checkpoint."""

    model_state = model.state_dict()
    optimizer_state = optimizer.state_dict(model.named_parameters())
    loader_state = train_loader.state_dict()

    arrays = {}

    # 1. Model parameters
    for name, value in model_state.items():
        arrays[f"model.{name}"] = value

    # 2. AdamW first and second moments
    for key in ("momentum", "velocity"):
        moments = optimizer_state.pop(key)

        for name, value in moments.items():
            arrays[f"optimizer.{key}.{name}"] = value

    # 3. JSON-compatible metadata
    metadata = {
        "format_version": 1,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "model_config": model_config,
        "optimizer": optimizer_state,
        "train_loader": loader_state,
    }

    arrays["metadata"] = np.array(
        json.dumps(
            metadata,
            ensure_ascii=False,
            allow_nan=False,
        )
    )

    # 4. Atomic file replacement
    atomic_save_npz(path, arrays)


def load_checkpoint(path):
    """Load and reconstruct a training checkpoint without pickle."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    model_state = {}
    momentum = {}
    velocity = {}

    with np.load(path, allow_pickle=False) as data:

        if "metadata" not in data.files:
            raise ValueError("Checkpoint metadata is missing.")

        metadata = json.loads(data["metadata"].item())

        if not isinstance(metadata, dict):
            raise ValueError("Invalid checkpoint metadata.")

        if metadata.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format version.")

        required_keys = {
            "epoch",
            "best_val_loss",
            "model_config",
            "optimizer",
            "train_loader",
        }

        missing = required_keys - metadata.keys()

        if missing:
            raise ValueError(f"Missing metadata fields: {missing}")

        for key in data.files:

            if key == "metadata":
                continue

            if key.startswith("model."):
                name = key.removeprefix("model.")
                model_state[name] = data[key]

            elif key.startswith("optimizer.momentum."):
                name = key.removeprefix("optimizer.momentum.")
                momentum[name] = data[key]

            elif key.startswith("optimizer.velocity."):
                name = key.removeprefix("optimizer.velocity.")
                velocity[name] = data[key]

            else:
                raise ValueError(f"Unknown checkpoint key: {key}")

    if not model_state:
        raise ValueError("Checkpoint contains no model parameters.")

    if momentum.keys() != velocity.keys():
        raise ValueError("Optimizer moment names do not match.")

    optimizer_state = metadata["optimizer"]

    if not isinstance(optimizer_state, dict):
        raise ValueError("Invalid optimizer metadata.")

    optimizer_state["momentum"] = momentum
    optimizer_state["velocity"] = velocity

    return {
        "epoch": metadata["epoch"],
        "best_val_loss": metadata["best_val_loss"],
        "model_config": metadata["model_config"],
        "model": model_state,
        "optimizer": optimizer_state,
        "train_loader": metadata["train_loader"],
    }