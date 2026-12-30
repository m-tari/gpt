import torch
import torch.nn as nn
from torchtyping import TensorType

from gpt.model.multi_head_attention import MultiHeadedSelfAttention


class VanillaNeuralNetwork(nn.Module):
    def __init__(self, model_dim: int):
        super().__init__()
        self.up_projection = nn.Linear(model_dim, model_dim * 4)
        self.relu = nn.ReLU()
        self.down_projection = nn.Linear(model_dim * 4, model_dim)
        self.dropout = nn.Dropout(0.2)  # using p = 0.2

    def forward(self, x: TensorType[float]) -> TensorType[float]:
        return self.dropout(self.down_projection(self.relu(self.up_projection(x))))


class TransformerBlock(nn.Module):
    # Uses Pre-LN architecture: LayerNorm is applied BEFORE each sub-layer, not after.
    # This differs from the original "Attention is All You Need" diagram but trains better.
    def __init__(self, model_dim: int, num_heads: int):
        super().__init__()
        self.multi_head_attention = MultiHeadedSelfAttention(
            model_dim, model_dim, num_heads)
        self.vanilla_neural_network = VanillaNeuralNetwork(model_dim)
        self.layer_norm_1 = nn.LayerNorm(model_dim)
        self.layer_norm_2 = nn.LayerNorm(model_dim)

    def forward(self, embedded: TensorType[float]) -> TensorType[float]:
        # Two residual connections with Pre-LN:
        #   x = x + attention(layer_norm_1(x))
        #   x = x + feed_forward(layer_norm_2(x))
        # Return result rounded to 4 decimal places
        x = embedded
        x = x + self.multi_head_attention(self.layer_norm_1(x))
        x = x + self.vanilla_neural_network(self.layer_norm_2(x))
        return x
