import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from torchao.quantization import (
    quantize_,
    Int8DynamicActivationInt8WeightConfig,
    Int2DynamicActivationInt2WeightConfig
)

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32
)

model.eval()

# Quantize linear layers
quantize_(
    model,
    Int8DynamicActivationInt8WeightConfig()
)

messages = [
    {"role": "user", "content": "Explain Nash equilibrium."}
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

print(tokenizer.decode(new_tokens, skip_special_tokens=True))