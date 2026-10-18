from dl.transformer import TransformerBlock, Transformer
import torch

test_block = Transformer(4, 17, 4, 2, False, 16)
test_inputs = torch.ones([2, 5], dtype=int)

test_outputs = test_block(test_inputs)
