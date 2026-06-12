"""CNN + Transformer feature extractor for SB3.
Implemented by me
Augmented with Cursor IDE 
"""

import torch
import torch.nn as nn
import gymnasium as gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CNNTransformerExtractor(BaseFeaturesExtractor):
    """
    Feature extractor: NatureCNN-style backbone → Transformer encoder.

    Input: (B, frame_stack, H, W) — SB3 puts channel-first after transpose.
    Architecture:
        Conv(C→32, 8×8, s=4) → ReLU
        Conv(32→64, 4×4, s=2) → ReLU
        Conv(64→64, 3×3, s=1) → ReLU
        Reshape → (B, N_tokens, 64)
        + Learned positional embedding
        TransformerEncoder(num_layers, num_heads, ffn_dim=256)
        Mean-pool → (B, 64)
        Linear(64 → features_dim)
    """

    def __init__(
        self,
        observation_space: gym.Space,
        features_dim: int = 512,
        num_heads: int = 4,
        num_layers: int = 2,
    ):
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # Compute token count dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, *observation_space.shape)
            cnn_out = self.cnn(dummy)  # (1, 64, H', W')
            _, embed_dim, h, w = cnn_out.shape
            n_tokens = h * w

        self.embed_dim = embed_dim
        self.n_tokens = n_tokens

        # Learned positional embedding
        self.pos_embedding = nn.Parameter(torch.zeros(1, n_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.0,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.projection = nn.Linear(embed_dim, features_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        # obs: (B, C, H, W), float32 in [0, 1]
        x = self.cnn(obs)  # (B, 64, H', W')
        B, C, H, W = x.shape
        x = x.view(B, C, H * W).permute(0, 2, 1)  # (B, N_tokens, 64)
        x = x + self.pos_embedding  # broadcast positional embedding
        x = self.transformer(x)  # (B, N_tokens, 64)
        x = x.mean(dim=1)  # (B, 64) — mean pool
        x = self.projection(x)  # (B, features_dim)
        return x
