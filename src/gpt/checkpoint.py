from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    *,
    model_config: dict[str, int],
    stoi: dict[str, int],
    device: torch.device,
    lr: float,
) -> tuple[int, list[float], list[float]]:
    checkpoint = torch.load(path, map_location=device)
    if checkpoint["model_config"] != model_config:
        raise ValueError("Checkpoint model configuration does not match")
    if checkpoint["stoi"] != stoi:
        raise ValueError("Checkpoint vocabulary does not match")

    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = lr

    torch.set_rng_state(checkpoint["cpu_rng_state"].cpu())
    cuda_rng_states = checkpoint["cuda_rng_states"]
    if torch.cuda.is_available() and cuda_rng_states is not None:
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_states])

    return (
        checkpoint["epoch"],
        checkpoint["train_losses"],
        checkpoint["val_losses"],
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer,
    *,
    epoch: int,
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    model_config: dict[str, int],
    stoi: dict[str, int],
) -> None:
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "train_losses": list(train_losses),
        "val_losses": list(val_losses),
        "model_config": model_config,
        "stoi": stoi,
        "cpu_rng_state": torch.get_rng_state(),
        "cuda_rng_states": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        ),
    }

    checkpoint_path = Path(path)
    temporary_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(checkpoint_path)
