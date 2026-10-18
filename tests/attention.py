from dl.attention import SingleHeadAttention, MultiHeadAttention
import torch

model = MultiHeadAttention(4, 2, True)

inputs = torch.ones([1, 3, 4])

print(model(inputs))