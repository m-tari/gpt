import torch
import torch.nn as nn
from torchtyping import TensorType

from gpt.model.attention import SingleHeadAttention


class MultiHeadedSelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, attention_dim: int, num_heads: int):
        super().__init__()
        # Create num_heads SingleHeadAttention instances using nn.ModuleList
        # Each head size = attention_dim // num_heads
        # Use: self.SingleHeadAttention(embedding_dim, head_size)
        # After the heads, add an output projection: nn.Linear(attention_dim, attention_dim, bias=False)
        self.heads = nn.ModuleList(
            [SingleHeadAttention(embedding_dim, attention_dim // num_heads)
             for _ in range(num_heads)]
        )
        self.output_projection = nn.Linear(
            attention_dim, attention_dim, bias=False)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # Run each head on the input, concatenate outputs along dim=2
        # Pass concatenated result through the output projection (W_O)
        # Return result rounded to 4 decimal places
        outputs = torch.cat([head(embedded) for head in self.heads], dim=2)
        return self.output_projection(outputs)
