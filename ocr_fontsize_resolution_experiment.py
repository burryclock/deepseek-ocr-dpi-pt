"""
Minimal DeepSeek OCR sanity check.
"""

import os
import re
import base64
import requests
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
import numpy as np


# ===================== 路径（已修正为绝对路径） =====================
CHINESE_FONT_PATH = r"E:\jupyter notebook\fonts\simsunb.ttf"
ASCII_FONT_PATH   = r"E:\jupyter notebook\fonts\times.ttf"

assert os.path.exists(CHINESE_FONT_PATH), CHINESE_FONT_PATH
assert os.path.exists(ASCII_FONT_PATH), ASCII_FONT_PATH


# ===================== DeepSeek API =====================
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-vl-chat"  # ⚠️ 若控制台不同，改这里


# ===================== 工具函数 =====================
def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"\s+", "", text.strip())
    return text.replace("，", ",").replace("。", ".")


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
    return dp[-1, -1]


def char_accuracy(gt: str, pred: str) -> float:
    gt, pred = normalize_text(gt), normalize_text(pred)
    return 1 - edit_distance(gt, pred) / max(len(gt), 1)


# ===================== 渲染测试图 =====================
def render_test_image(text: str, font_size=12):
    img = Image.new("L", (1024, 1024), 255)
    draw = ImageDraw.Draw(img)

    zh = ImageFont.truetype(CHINESE_FONT_PATH, font_size)
    en = ImageFont.truetype(ASCII_FONT_PATH, font_size)

    x, y = 40, 40
    for ch in text:
        font = en if ord(ch) < 128 else zh
        w = draw.textlength(ch, font=font)
        draw.text((x, y), ch, fill=0, font=font)
        x += w
    return img


# ===================== DeepSeek OCR =====================
def deepseek_ocr(img: Image.Image) -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY not set")

    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请逐字逐行OCR，不要解释。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }
        ],
        "temperature": 0.0,
    }

    r = requests.post(
        DEEPSEEK_ENDPOINT,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


# ===================== 主程序 =====================
if __name__ == "__main__":
    text = "这是一个OCR最小验证实验。This is a sanity check. 1234567890"

    img = render_test_image(text)
    img.save("test_input.png")

    print("Calling DeepSeek OCR...")
    out = deepseek_ocr(img)

    print("\n===== OCR OUTPUT =====")
    print(out)

    print("\nCharacter accuracy:", char_accuracy(text, out))

