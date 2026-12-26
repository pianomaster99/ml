import torch
import torch.nn as nn
import torch.nn.functional as F

class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, num_layers):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        output, (h_n, c_n) = self.lstm(x)

        output = output[:, -1, :]

        return self.fc(output)

class Transformer(nn.Module):
    def __init__(self, input_size, output_size, d_model, nhead, num_blocks, seq_len):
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
                dropout=0.1, 
                activation="gelu",
                batch_first=True,
                bias=True
            )
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, output_size)


    def forward(self, x):
        x = self.embedding(x)
        x = x + self.pos_embedding
        for block in self.blocks:
            x = block(x)

        x = x[:, -1, :]
        return self.out(x)

class RegressionTransformer(Transformer):
    def __init__(self, input_size, d_model, nhead, num_blocks, seq_len):
        super().__init__(input_size, 1, d_model, nhead, num_blocks, seq_len)

    def forward(self, x):
        return super().forward(x).squeeze(-1)

class GaussianTransformer(Transformer):
    def __init__(self, input_size, d_model, nhead, num_blocks, seq_len):
        super().__init__(input_size, 2, d_model, nhead, num_blocks, seq_len)

    def forward(self, x):
        outputs = super().forward(x)

        mean = outputs[:, 0]
        variance = F.softplus(outputs[:, 1]) + 1e-8

        return mean, variance