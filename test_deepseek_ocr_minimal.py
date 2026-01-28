import sys
sys.path.append(r"E:\models")

import torch
from transformers import PreTrainedTokenizerFast
from deepseek_ocr.modeling_deepseekocr import DeepseekOCRForCausalLM

MODEL_DIR = r"E:\models\deepseek_ocr"

# ✅ 正确 tokenizer（绕开 sentencepiece）
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=MODEL_DIR + r"\tokenizer.json"
)

# model
model = DeepseekOCRForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="cuda",
    trust_remote_code=True
)

model.eval()

print("✅ DeepSeek-OCR tokenizer & model loaded successfully")


