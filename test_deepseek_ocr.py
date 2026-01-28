# =====================================================
# 字号 × 分辨率 → OCR 准确率 实验（DeepSeek OCR）
# =====================================================

from __future__ import annotations

# =====================================================
# 0. Python 路径（必须）
# =====================================================
import os
import sys
from pathlib import Path

# DeepSeek OCR 模型目录（需包含模型权重与配置文件）
# 用环境变量覆盖：DEEPSEEK_OCR_MODEL_DIR=/path/to/model
model_dir_env = os.environ.get("DEEPSEEK_OCR_MODEL_DIR", "").strip()
if model_dir_env:
    MODEL_DIR = Path(model_dir_env)
else:
    # 默认：项目根目录（你当前的权重布局在根目录）
    MODEL_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = MODEL_DIR.resolve()
if not MODEL_DIR.exists():
    raise FileNotFoundError(
        "DeepSeek OCR model dir not found. "
        "Set DEEPSEEK_OCR_MODEL_DIR to the folder containing the model files."
    )
sys.path.append(str(MODEL_DIR))

# =====================================================
# 1. 基础依赖
# =====================================================
import torch
import numpy as np
from PIL import Image
import csv
from transformers import AutoTokenizer, AutoModel

# =====================================================
# 2. 路径与设备
# =====================================================
ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs"
IMAGE_DIR = OUTPUT_DIR / "images"
BATCH_PNG_DIR = OUTPUT_DIR / "batch_png_1024"
A4_PNG_DIR = OUTPUT_DIR / "a4_pt5_7_step0p25_png"
FIXED_H_PX = 8  # set to a single H_px for quick sweep across DPI
MAX_DPI_COUNT = 0  # 0 = no cap
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUTPUT_DIR / "ocr_outputs.txt"
TABLE_FILE = OUTPUT_DIR / "a4_pt5_7_step0p25_results.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.bfloat16 if DEVICE == "cuda" else torch.float32

# =====================================================
# 3. 真实图片目录
# =====================================================
REAL_IMAGE_DIR = ROOT / "outputs" / "docx_images"

# =====================================================
# 4. tokenizer & model（你已验证可用的方式）
# =====================================================
print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)

print("Loading model...")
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
# 5. 评估指标（字符级）
# =====================================================
def normalize_text(s: str) -> str:
    return " ".join(s.strip().split())

def edit_distance(a: str, b: str) -> int:
    dp = np.zeros((len(a)+1, len(b)+1), dtype=int)
    dp[:, 0] = np.arange(len(a)+1)
    dp[0, :] = np.arange(len(b)+1)

    for i, ca in enumerate(a, 1):
        for j, cb in enumerate(b, 1):
            dp[i, j] = min(
                dp[i-1, j] + 1,
                dp[i, j-1] + 1,
                dp[i-1, j-1] + (ca != cb),
            )
    return int(dp[-1, -1])

def char_accuracy(gt: str, pred: str) -> float:
    # ignore whitespace differences
    gt = normalize_text(gt).replace(" ", "")
    pred = normalize_text(pred).replace(" ", "")
    if not gt:
        return 0.0
    return max(0.0, 1.0 - edit_distance(gt, pred) / len(gt))

def clean_ocr_output(s: str) -> str:
    if not s:
        return ""
    s = s.replace("<｜begin▁of▁sentence｜>", "").strip()
    end_token = "<｜end▁of▁sentence｜>"
    if end_token in s:
        s = s.split(end_token, 1)[0]
    return normalize_text(s)

# =====================================================
# 6. OCR 接口（用 infer）
# =====================================================
def run_ocr(img_path: Path) -> str:
    raw = model.infer(
        tokenizer,
        prompt="<image>\n请逐字转写图片中的文字，不要添加或遗漏。",
        image_file=str(img_path),
        output_path=str(OUTPUT_DIR),
        base_size=1024,
        image_size=1024,
        crop_mode=False,
        eval_mode=True,
        save_results=False,
        test_compress=False,
    )
    if raw is None:
        return ""
    return clean_ocr_output(raw if isinstance(raw, str) else str(raw))

# =====================================================
# 7. 实验主循环（真实图片）
# =====================================================
def run_experiment(
    text: str,
    dpis: list[int],
) -> list[tuple[int, int, float, str]]:
    results = []

    def extract_pt_tag(name: str) -> str:
        for part in name.split("_"):
            if part.endswith("pt") and part[:-2].isdigit():
                return part
        return "ptNA"

    if not REAL_IMAGE_DIR.exists():
        raise FileNotFoundError(f"Real image dir not found: {REAL_IMAGE_DIR}")
    all_pngs = sorted(REAL_IMAGE_DIR.glob("*.png"))
    if not all_pngs:
        raise FileNotFoundError(f"No PNG found in: {REAL_IMAGE_DIR}")

    for dpi in dpis:
        pngs = [p for p in all_pngs if f"_{dpi}dpi" in p.stem]
        if not pngs:
            print(f"[warn] No images found for dpi={dpi} in {REAL_IMAGE_DIR}")
            continue
        merged_preds: list[str] = []
        for img_src in pngs:
            base_img = Image.open(img_src).convert("RGB")
            img = base_img
            pt_tag = extract_pt_tag(img_src.stem)
            img_path = IMAGE_DIR / f"{img_src.stem}_{pt_tag}.png"
            img.save(img_path)
            print(f"Saved image: {img_path}")

            pred = run_ocr(img_path)
            merged_preds.append(pred)

        # 合并多页输出，用于整体准确率
        merged_text = "\n".join(p for p in merged_preds if p)
        merged_acc = char_accuracy(text, merged_text)
        results.append((0, dpi, merged_acc, merged_text))
        print(f"[real | merged | dpi={dpi}] acc={merged_acc:.3f}")
        print("\n--- OCR MERGED OUTPUT START ---")
        print(merged_text)
        print("--- OCR MERGED OUTPUT END ---\n")
        with LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(f"[real | merged | dpi={dpi}]\n")
            f.write("OCR OUTPUT:\n")
            f.write(merged_text + "\n")
            f.write("-" * 40 + "\n")
    return results

# =====================================================
# 8. main
# =====================================================
def main():
    # 真实图片测试（Word 转 PNG）
    real_text = (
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

    # 实验梯度：直接用 DPI
    dpis = [100, 120, 150, 180, 200, 240, 300, 360, 400, 450, 500, 600]

    # 单图快速测试（优先级最高）
    single_image_path = os.environ.get("SINGLE_IMAGE_PATH", "").strip()
    if single_image_path:
        img_path = Path(single_image_path)
        if not img_path.exists():
            raise FileNotFoundError(f"SINGLE_IMAGE_PATH not found: {img_path}")

        print("\n==== SINGLE IMAGE TEST ====")
        print(f"Image: {img_path}")
        pred = run_ocr(img_path)
        acc = char_accuracy(real_text, pred)

        print("\n--- OCR OUTPUT START ---")
        print(pred)
        print("--- OCR OUTPUT END ---\n")
        print(f"acc={acc:.4f}")
        return

    # 如果存在 A4 png，则优先用它做 A4 6pt 多 DPI 测试
    if A4_PNG_DIR.exists():
        pngs = sorted(A4_PNG_DIR.glob("a4_pt*_*.png"))
    else:
        pngs = []

    if pngs:
        print("\n==== A4 PT6 TEST ====")
        print("GT text:")
        print(real_text)
        LOG_FILE.write_text("", encoding="utf-8")
        TABLE_FILE.write_text("", encoding="utf-8")

        results_batch: list[tuple[int, int, float, str]] = []
        with TABLE_FILE.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dpi", "pt", "accuracy", "ocr_text", "filename"])

            for p in pngs:
                name = p.stem
                # a4_pt{pt}_{dpi}dpi
                parts = name.split("_")
                pt = parts[1].replace("pt", "").replace("p", ".")
                dpi = int(parts[2].replace("dpi", ""))
                if float(pt) < 2:
                    continue

                print(f"Starting OCR: {p.name} (pt={pt}, dpi={dpi})")
                pred = run_ocr(p)
                acc = char_accuracy(real_text, pred)
                results_batch.append((dpi, 0, acc, pred))

                print(f"[a4 | dpi={dpi} | pt={pt}] acc={acc:.3f}")
                with LOG_FILE.open("a", encoding="utf-8") as lf:
                    lf.write(f"[a4 | dpi={dpi} | pt={pt}]\n")
                    lf.write("OCR OUTPUT:\n")
                    lf.write(pred + "\n")
                    lf.write("-" * 40 + "\n")

                writer.writerow([dpi, pt, f"{acc:.4f}", pred, p.name])

        print(f"\nSaved table: {TABLE_FILE}")
        return

    # 清空日志与表格
    LOG_FILE.write_text("", encoding="utf-8")
    TABLE_FILE.write_text("", encoding="utf-8")

    print("\n==== REAL IMAGE SAMPLE ====")
    print("GT text:")
    print(real_text)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write("\n==== REAL IMAGE SAMPLE ====\n")
        f.write("GT text:\n")
        f.write(real_text + "\n")
        f.write("-" * 40 + "\n")

    results = run_experiment(real_text, dpis)

    # 输出表格
    with TABLE_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dpi", "accuracy", "ocr_text"])
        for _fs, dpi, acc, pred in results:
            writer.writerow([dpi, f"{acc:.4f}", pred])

    print("\nFinal result (real image):")
    for _fs, dpi, acc, _pred in results:
        print(f"real dpi={dpi} acc={acc:.3f}")
    print(f"\nSaved table: {TABLE_FILE}")

if __name__ == "__main__":
    main()
