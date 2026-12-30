import math

import torch
import torch.nn as nn
from torchtyping import TensorType


def generate(
    model,
    new_chars: int,
    context: TensorType[int],
    context_length: int,
    int_to_char: dict,
    temperature: float = 0.8,
    top_k: int | None = 20,
) -> str:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite number greater than 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be greater than 0 or None")

    model.eval()
    result = []
    for _ in range(new_chars):
        # Crop context to max length the model can handle
        if context.shape[1] > context_length:
            context = context[:, -context_length:]

        # Forward pass -> logits for every position
        with torch.inference_mode():
            logits = model(context)  # (1, T, vocab_size)

        last_logits = logits[:, -1, :] / temperature
        if top_k is not None:
            k = min(top_k, last_logits.size(-1))
            top_values = torch.topk(last_logits, k, dim=-1).values
            cutoff = top_values[:, -1, None]
            last_logits = last_logits.masked_fill(
                last_logits < cutoff, float("-inf")
            )
        probs = nn.functional.softmax(last_logits, dim=-1)

        # Sample next token
        next_token = torch.multinomial(probs, 1)

        # Append token to context and decode
        context = torch.cat((context, next_token), dim=-1)
        result.append(int_to_char[next_token.item()])

    return ''.join(result)
