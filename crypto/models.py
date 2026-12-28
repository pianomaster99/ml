import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================== LSTM ====================

class LSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        output_size,
        num_layers,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output)


# ==================== Transformer ====================

class Transformer(nn.Module):
    def __init__(
        self,
        input_size,
        output_size,
        d_model,
        nhead,
        num_blocks,
        seq_len,
        dropout=0.1,
    ):
        super().__init__()

        self.embedding = nn.Linear(input_size, d_model)

        self.pos_embedding = nn.Parameter(
            torch.randn(1, seq_len, d_model) * 0.02
        )

        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=4 * d_model,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                bias=True,
            )
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(d_model)

        if output_size is not None:
            self.out = nn.Linear(d_model, output_size)

            nn.init.normal_(
                self.out.weight,
                mean=0.0,
                std=0.01,
            )

            nn.init.zeros_(self.out.bias)

        else:
            self.out = nn.Identity()

    def encode(self, x):
        """Return the hidden representation of the final time step."""

        x = self.embedding(x)

        x = x + self.pos_embedding[:, :x.size(1), :]

        for block in self.blocks:
            x = block(x)

        x = x[:, -1, :]

        return self.norm(x)

    def forward(self, x):
        return self.out(self.encode(x))


# ==================== Regression Transformer ====================

class RegressionTransformer(Transformer):
    def __init__(
        self,
        input_size,
        d_model,
        nhead,
        num_blocks,
        seq_len,
        dropout=0.1,
    ):
        super().__init__(
            input_size,
            1,
            d_model,
            nhead,
            num_blocks,
            seq_len,
            dropout=dropout,
        )

    def forward(self, x):
        return super().forward(x).squeeze(-1)


# ==================== Gaussian Transformer ====================

class GaussianTransformer(Transformer):
    def __init__(
        self,
        input_size,
        d_model,
        nhead,
        num_blocks,
        seq_len,
        dropout=0.1,
        initial_variance=1.0,
        min_variance=1e-6,
    ):
        super().__init__(
            input_size,
            None,
            d_model,
            nhead,
            num_blocks,
            seq_len,
            dropout=dropout,
        )

        if min_variance <= 0:
            raise ValueError("Minimum variance must be positive.")

        if initial_variance <= min_variance:
            raise ValueError(
                "Initial variance must exceed minimum variance."
            )

        self.min_variance = min_variance

        # Expected return prediction head
        self.mean_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # Variance prediction head
        self.variance_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # Initialize expected returns near zero
        nn.init.normal_(
            self.mean_head[-1].weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.zeros_(self.mean_head[-1].bias)

        # Initialize variance near initial_variance
        nn.init.normal_(
            self.variance_head[-1].weight,
            mean=0.0,
            std=0.01,
        )

        target = initial_variance - min_variance

        # Numerically stable inverse softplus
        variance_bias = target + math.log(-math.expm1(-target))

        nn.init.constant_(
            self.variance_head[-1].bias,
            variance_bias,
        )

    def forward(self, x):
        hidden = self.encode(x)

        mean = self.mean_head(hidden).squeeze(-1)

        variance = (
            F.softplus(
                self.variance_head(hidden).squeeze(-1).float()
            ) + self.min_variance
        )

        return mean, variance