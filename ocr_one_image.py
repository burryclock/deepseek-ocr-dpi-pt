import sys
from pathlib import Path

# =====================================================
# 1. Python 路径（非常关键）
# =====================================================
# deepseek_ocr 的上一级目录
sys.path.append(r"E:\models")

# =====================================================
# 2. 基础依赖
# =====================================================
import torch
from transformers import PreTrainedTokenizerFast
from deepseek_ocr.modeling_deepseekocr import DeepseekOCRForCausalLM

# =====================================================
# 3. 路径配置
# =====================================================
MODEL_DIR = Path(r"E:\models\deepseek_ocr")

IMAGE_PATH = r"C:\Users\burry\Desktop\7af5718953800d88bd74bd2e7c18d294.jpg"
OUTPUT_DIR = Path("./ocr_output")
OUTPUT_DIR.mkdir(exist_ok=True)

# =====================================================
# 4. 设备
# =====================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# =====================================================
# 5. 加载 tokenizer
# =====================================================
print("Loading tokenizer...")
tokenizer = PreTrainedTokenizerFast(
    tokenizer_file=str(MODEL_DIR / "tokenizer.json")
)
tokenizer.bos_token = "<|begin_of_sentence|>"
tokenizer.eos_token = "<|end_of_sentence|>"
tokenizer.pad_token = tokenizer.eos_token

# =====================================================
# 6. 加载模型
# =====================================================
print("Loading DeepSeek OCR model...")
model = DeepseekOCRForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=DTYPE,
)
model.to(DEVICE)
model.eval()

print(f"Model ready on {DEVICE}")

# =====================================================
# 7. OCR 推理（infer 接口）
# =====================================================
print("\nRunning OCR...")

result = model.infer(
    tokenizer=tokenizer,
    prompt="<image>\n请逐字识别图片中的文字，只输出识别结果。",
    image_file=IMAGE_PATH,
    output_path=str(OUTPUT_DIR),
    eval_mode=True,
)

print("\n================ OCR RESULT ================")
print(result)
print("============================================")
