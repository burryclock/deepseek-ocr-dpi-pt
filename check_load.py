import torch
from transformers import AutoModel

MODEL_DIR = r"E:\models\deepseek-ocr"

print("Loading DeepSeek-OCR model ...")

model = AutoModel.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Model class:", type(model))
print("Device:", next(model.parameters()).device)

print("Has chat method:", hasattr(model, "chat"))

print("✅ DeepSeek-OCR MODEL LOAD SUCCESS")


