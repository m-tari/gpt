import torch
import torch.nn as nn
from torchtyping import TensorType

from gpt.model.transformer import TransformerBlock


class GPT(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, model_dim: int, num_blocks: int, num_heads: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, model_dim)
        self.position_embedding = nn.Embedding(context_length, model_dim)
        self.blocks = nn.Sequential(
            *[TransformerBlock(model_dim, num_heads) for _ in range(num_blocks)])
        self.layer_norm = nn.LayerNorm(model_dim)
        self.output_proj = nn.Linear(model_dim, vocab_size)

    def forward(self, context: TensorType[int]) -> TensorType[float]:
        # 1. Add token embeddings + position embeddings (use torch.arange for positions)
        # 2. Pass through transformer blocks
        # 3. Apply final LayerNorm, then project to vocab_size
        # 4. Return logits rounded to 4 decimal places (no softmax)
        positions = torch.arange(
            context.shape[1],
            device=context.device,
        )
        embedded = self.embedding(context) + self.position_embedding(positions)
        h = self.blocks(embedded)
        h = self.layer_norm(h)
        logits = self.output_proj(h)
        return logits
