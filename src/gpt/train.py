import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections.abc import Callable

from gpt.data.loader import get_batch


def _evaluate(
    model: nn.Module,
    data: torch.Tensor,
    batch_size: int,
    context_length: int,
    batches: int
) -> float:
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(batches):
            X, Y = get_batch(data, batch_size=batch_size,
                             context_length=context_length)
            logits = model(X)
            B, T, C = logits.shape
            losses.append(
                F.cross_entropy(logits.reshape(B * T, C),
                                Y.reshape(B * T)).item()
            )

    model.train(was_training)
    return sum(losses) / len(losses)


def train(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    epochs: int,
    context_length: int,
    batch_size: int,
    lr: float,
    steps_per_epoch: int = 100,
    eval_batches: int = 10,
    on_epoch: Callable[[int, float, float], None] | None = None,
    *,
    optimizer: optim.Optimizer | None = None,
    start_epoch: int = 0,
) -> tuple[list[float], list[float]]:
    # Train the GPT model using AdamW and cross_entropy loss.
    if start_epoch < 0:
        raise ValueError("start_epoch must be non-negative")
    if optimizer is None:
        optimizer = optim.AdamW(model.parameters(), lr=lr)

    train_losses, val_losses = [], []

    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        total_loss = 0.0

        for _ in range(steps_per_epoch):
            X, Y = get_batch(train_data,
                             batch_size=batch_size,
                             context_length=context_length)
            logits = model(X)
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), Y.view(B * T))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_loss = total_loss / steps_per_epoch
        val_loss = _evaluate(
            model, val_data, batch_size, context_length, eval_batches
        )
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if on_epoch is not None:
            on_epoch(epoch + 1, train_loss, val_loss)

    return train_losses, val_losses
