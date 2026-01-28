from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs" / "batch_png_1024"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_DIR = ROOT / "fonts"
CHINESE_FONT_CANDIDATES = [
    Path(r"C:\Windows\Fonts\simsun.ttc"),
    Path(r"C:\Windows\Fonts\simsun.ttf"),
    FONT_DIR / "simsunb.ttf",
    FONT_DIR / "simsun.ttf",
]
ASCII_FONT = FONT_DIR / "times.ttf"
USE_SINGLE_FONT = True

CANVAS_PX = 1024

# Fixed H_px values and DPI values (from your table).
# H_px range and DPI list (per your new table).
H_PX_LIST = [8]
DPI_LIST = [100, 120, 150, 180, 200]


def is_ascii(ch: str) -> bool:
    return ord(ch) < 128


_CN_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}
_CN_FONT_PATH: Path | None = None


def pick_chinese_font(font_px: int) -> ImageFont.FreeTypeFont:
    # Cache by size to avoid repeated loading.
    if font_px in _CN_FONT_CACHE:
        return _CN_FONT_CACHE[font_px]

    # Force SimSun first (宋体).
    for p in CHINESE_FONT_CANDIDATES:
        if not p.exists():
            continue
        for idx in (0, 1, 2):
            try:
                font = ImageFont.truetype(str(p), font_px, index=idx)
                # Basic glyph check; still allow if missing to surface font issues.
                font.getmask("中")
                global _CN_FONT_PATH
                _CN_FONT_PATH = p
                _CN_FONT_CACHE[font_px] = font
                return font
            except Exception:
                continue
    raise FileNotFoundError(
        "SimSun (宋体) not found or cannot be loaded. "
        "Please install SimSun or provide a simsun.ttf/ttc in the fonts folder."
    )


def render_text_1024(text: str, font_px: int) -> Image.Image:
    img = Image.new("L", (CANVAS_PX, CANVAS_PX), 255)
    draw = ImageDraw.Draw(img)

    cn_font = pick_chinese_font(font_px)
    en_font = ImageFont.truetype(str(ASCII_FONT), font_px)

    margin = max(20, int(0.04 * CANVAS_PX))
    x, y = margin, margin
    max_w = CANVAS_PX - margin * 2
    line_gap = max(4, int(0.15 * font_px))
    line_h = font_px + line_gap

    for ch in text:
        if ch == "\n":
            x = margin
            y += line_h
            if y + line_h > CANVAS_PX - margin:
                break
            continue

        font = cn_font if USE_SINGLE_FONT or not is_ascii(ch) else en_font
        w = draw.textlength(ch, font=font)

        if x + w > max_w:
            x = margin
            y += line_h
            if y + line_h > CANVAS_PX - margin:
                break

        draw.text((x, y), ch, fill=0, font=font)
        x += w

    img = img.filter(ImageFilter.SHARPEN)
    return img.convert("RGB")


def main() -> None:
    text = (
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

    # Probe image to confirm Chinese font rendering.
    probe_font = pick_chinese_font(32)
    probe = Image.new("L", (400, 80), 255)
    d = ImageDraw.Draw(probe)
    d.text((10, 10), "中文测试", font=probe_font, fill=0)
    probe_path = OUTPUT_DIR / "_font_probe.png"
    probe.save(probe_path)
    if _CN_FONT_PATH is not None:
        print(f"Using Chinese font: {_CN_FONT_PATH}")
    print(f"Saved probe: {probe_path}")

    # Clean previous outputs (keep probe and manifest re-written).
    for p in OUTPUT_DIR.glob("*.png"):
        p.unlink()

    manifest = OUTPUT_DIR / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dpi", "h_px", "pt", "paper_in", "filename"])

        for dpi in DPI_LIST:
            paper_in = CANVAS_PX / dpi
            for h_px in H_PX_LIST:
                pt = 72.0 * h_px / dpi
                font_px = max(1, int(round(pt * dpi / 72.0)))
                img = render_text_1024(text, font_px)

                pt_tag = f"{pt:.3f}".rstrip("0").rstrip(".").replace(".", "p")
                filename = f"dpi{dpi}_H{h_px}px_pt{pt_tag}.png"
                out_path = OUTPUT_DIR / filename
                img.save(out_path)

                writer.writerow([dpi, h_px, f"{pt:.6f}", f"{paper_in:.6f}", filename])

    print(f"Saved PNGs to: {OUTPUT_DIR}")
    print(f"Saved manifest: {manifest}")


if __name__ == "__main__":
    main()
