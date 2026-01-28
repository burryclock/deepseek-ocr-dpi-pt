# =====================================================
# DeepSeek OCR 单张图片安全识别脚本（最终工程版）
# =====================================================

from __future__ import annotations

# =====================================================
# 0. Python 路径（非常关键）
# =====================================================
import sys
from pathlib import Path

# deepseek_ocr 的上一级目录（本地权重已下载到 E:\jupyter notebook）
sys.path.append(r"E:\jupyter notebook")  # ← 如有需要自行修改

# =====================================================
# 1. 基础依赖
# =====================================================
import time
import re
import torch
import numpy as np
from PIL import Image
from transformers import AutoTokenizer, AutoModel

# =====================================================
# 2. 路径配置（需要你确认的只有这里）
# =====================================================
MODEL_DIR = Path(r"E:\jupyter notebook")   # 模型目录（modelscope 下载到此）
IMAGE_PATH = Path(r"E:\jupyter notebook\ocr\ocr-fontsize-resolution\outputs\a4_pt5_7_step0p5_png\a4_pt5p0_50dpi.png")
OUTPUT_DIR = Path(r"e:\jupyter notebook\ocr\ocr-fontsize-resolution\outputs")
MAX_NEW_TOKENS = 1536


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "ocr_outputs.txt"
TABLE_FILE = OUTPUT_DIR / "real_ocr_table.csv"

# =====================================================
# 3. 设备
# =====================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# =====================================================
# 4. OCR Prompt（强约束，防语言模型续写）
# =====================================================
SAFE_OCR_PROMPT = "<image>\n请逐字转写图片中的文字，不要添加或遗漏。"

# =====================================================
# 5. 加载 tokenizer
# =====================================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

# =====================================================
# 6. 加载模型
# =====================================================
print("Loading DeepSeek OCR model...")
model = AutoModel.from_pretrained(
    MODEL_DIR,
    trust_remote_code=True,
    use_safetensors=True,
    attn_implementation="eager",
)
model.to(DEVICE)
model.eval()

print(f"Model ready on {DEVICE}")

# =====================================================
# 7. OCR 输出拒绝机制（核心）
# =====================================================
def normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())

def edit_distance(a: str, b: str) -> int:
    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    dp[:, 0] = np.arange(len(a) + 1)
    dp[0, :] = np.arange(len(b) + 1)

    for i, ca in enumerate(a, 1):
        for j, cb in enumerate(b, 1):
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + (ca != cb),
            )
    return int(dp[-1, -1])

def char_accuracy(gt: str, pred: str) -> float:
    gt = normalize_text(gt).replace(" ", "")
    pred = normalize_text(pred).replace(" ", "")
    if not gt:
        return 0.0
    return max(0.0, 1.0 - edit_distance(gt, pred) / len(gt))

def script_profile(s: str) -> dict[str, int]:
    counts = {"cjk": 0, "latin": 0, "digit": 0, "other": 0}
    for c in s:
        if '\u4e00' <= c <= '\u9fff':
            counts["cjk"] += 1
        elif ('A' <= c <= 'Z') or ('a' <= c <= 'z'):
            counts["latin"] += 1
        elif '0' <= c <= '9':
            counts["digit"] += 1
        else:
            counts["other"] += 1
    return counts

BAD_MARKERS = [
        "http://", "https://",
        "```", "## ", "![](",
        "<|begin", "<|end",
        "原文", "来源", "markdown",
        "The attention layers",
        "position_ids",
        "position_embeddings",
        "friendly reminder",
        "maximum length",
    ]

def first_bad_index(s: str) -> int:
    idx = -1
    for b in BAD_MARKERS:
        i = s.find(b)
        if i != -1:
            idx = i if idx == -1 else min(idx, i)
    return idx

def contains_lm_artifacts(s: str) -> bool:
    return first_bad_index(s) != -1

def has_repeated_gibberish(s: str) -> bool:
    return bool(re.search(r"(.)\1{5,}", s))

def truncate_on_artifacts(s: str) -> str:
    if not s:
        return s
    if "[UNREADABLE]" in s:
        return "[UNREADABLE]"
    cut = first_bad_index(s)
    if cut != -1:
        s = s[:cut]
    return normalize_text(s)

def strip_special_tokens(s: str) -> str:
    if not s:
        return s
    return s.replace("<｜end▁of▁sentence｜>", "").replace("<｜begin▁of▁sentence｜>", "").strip()

def should_hard_block_continuation(s: str, *, min_prefix_len: int = 8) -> bool:
    cut = first_bad_index(s)
    if cut == -1:
        return False
    prefix = normalize_text(s[:cut])
    return len(prefix) < min_prefix_len

def reject_ocr_output(
    text: str,
    *,
    min_len: int = 2,
    max_len: int = 300,
    min_content_ratio: float = 0.3,
    min_alpha_ratio: float = 0.1,
    min_digit_ratio: float = 0.2,
) -> bool:
    return False

# =====================================================
# 8. 安全 OCR 调用（防死循环）
# =====================================================
def safe_ocr_infer(
    *,
    model,
    tokenizer,
    image_path: Path,
    output_dir: Path,
    prompt: str,
) -> tuple[str, str]:

    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    try:
        with Image.open(image_path) as im:
            im.verify()
    except Exception as e:
        raise RuntimeError(f"image open/verify failed: {e}")

    raw = model.infer(
        tokenizer,
        prompt=prompt,
        image_file=str(image_path),
        output_path=str(output_dir),
        base_size=1024,
        image_size=1024,
        crop_mode=False,
        eval_mode=True,
        save_results=False,
        test_compress=False,
    )

    if raw is None:
        return "", ""

    if not isinstance(raw, str):
        raise RuntimeError("infer() did not return string")

    cleaned = strip_special_tokens(raw)
    if cleaned:
        return raw, normalize_text(cleaned)
    return raw, (raw if raw else "")

# =====================================================
# 9. main
# =====================================================
def main():
    print("\nRunning OCR...")

    raw, result = safe_ocr_infer(
        model=model,
        tokenizer=tokenizer,
        image_path=IMAGE_PATH,
        output_dir=OUTPUT_DIR,
        prompt=SAFE_OCR_PROMPT,
    )

    gt_text = (
        "实验目的：评估OCR在不同字号与分辨率下的识别稳定性。\n"
        "本段包含常用中文、英文、数字与符号，用于综合测试。\n\n"
        "中文样例：\n"
        "1）深度学习模型在OCR中的表现差异。\n"
        "2）不同分辨率对细节笔画识别影响明显。\n"
        "3）测试样本包含：标点、括号与引号。\n\n"
        "English sample:\n"
        "The quick brown fox jumps over the lazy dog.\n"
        "OCR accuracy should be evaluated across sizes and resolutions.\n\n"
        "Digits & symbols:\n"
        "0123456789 2025-12-31 3.14159 1/2 75%\n"
        "Punct: , . ! ? ; : ( ) [ ] { } - _ / \\ \" ' @ # & *"
    )

    acc = char_accuracy(gt_text, result)

    print("\n================ OCR RESULT ================")
    if not result and raw:
        print("[warn] Cleaned output empty; showing raw output below.")
        print(raw)
    else:
        print(result)
    print("\n================= ACC ======================")
    print(f"acc={acc:.4f}")
    print("===========================================")

    # Match batch logging format
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(f"[a4 | dpi=50 | pt=5.0 | file={IMAGE_PATH.name}]\n")
        f.write("OCR OUTPUT:\n")
        f.write((result if result else raw) + "\n")
        f.write("-" * 40 + "\n")

    # Match batch table schema (dpi, pt, accuracy, ocr_text, filename)
    if not TABLE_FILE.exists():
        with TABLE_FILE.open("w", encoding="utf-8", newline="") as f:
            f.write("dpi,pt,accuracy,ocr_text,filename\n")
    with TABLE_FILE.open("a", encoding="utf-8", newline="") as f:
        out_text = result if result else raw
        f.write(f"50,5.0,{acc:.4f},\"{out_text}\",{IMAGE_PATH.name}\n")

if __name__ == "__main__":
    main()

