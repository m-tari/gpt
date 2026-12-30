import torch
from torchtyping import TensorType
from typing import Tuple


def get_batch(
        data: TensorType[int],
        *,
        context_length: int,
        batch_size: int
) -> Tuple[TensorType[int], TensorType[int]]:
    # data: 1D tensor of encoded text (integer token IDs)
    # context_length: number of tokens in each training example
    # batch_size: number of examples per batch
    #
    # Return (X, Y) where:
    # - X has shape (batch_size, context_length)
    # - Y has shape (batch_size, context_length)
    # - Y is X shifted right by 1 (Y[i][j] = data[start_i + j + 1])
    #
    # Use torch.randint to pick random starting positions
    ix = torch.randint(0, len(data) - context_length,
                       (batch_size,), device=data.device)
    X = torch.stack([data[i:i + context_length] for i in ix])
    Y = torch.stack([data[i + 1:i + context_length + 1] for i in ix])
    return X, Y
