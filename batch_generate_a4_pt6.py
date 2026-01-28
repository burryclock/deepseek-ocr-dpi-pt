from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).parent
OUTPUT_DIR = ROOT / "outputs" / "a4_pt5_7_step0p25_png"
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

# A4 in inches
PAPER_INCH = (8.2677, 11.6929)
PT_LIST = [5.0, 5.25, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 7.0]
DPI_LIST = list(range(100, 301, 10))


def is_ascii(ch: str) -> bool:
    return ord(ch) < 128


def pick_chinese_font(font_px: int) -> ImageFont.FreeTypeFont:
    for p in CHINESE_FONT_CANDIDATES:
        if not p.exists():
            continue
        for idx in (0, 1, 2):
            try:
                font = ImageFont.truetype(str(p), font_px, index=idx)
                font.getmask("中")
                return font
            except Exception:
                continue
    raise FileNotFoundError(
        "SimSun (宋体) not found or cannot be loaded. "
        "Please install SimSun or provide a simsun.ttf/ttc in the fonts folder."
    )


def render_text(text: str, font_px: int, size_px: tuple[int, int]) -> Image.Image:
    img = Image.new("L", size_px, 255)
    draw = ImageDraw.Draw(img)

    cn_font = pick_chinese_font(font_px)
    en_font = ImageFont.truetype(str(ASCII_FONT), font_px)

    margin = max(20, int(0.04 * min(size_px)))
    x, y = margin, margin
    max_w = size_px[0] - margin * 2
    line_gap = max(4, int(0.15 * font_px))
    line_h = font_px + line_gap

    for ch in text:
        if ch == "\n":
            x = margin
            y += line_h
            if y + line_h > size_px[1] - margin:
                break
            continue

        font = cn_font if USE_SINGLE_FONT or not is_ascii(ch) else en_font
        w = draw.textlength(ch, font=font)
        if x + w > max_w:
            x = margin
            y += line_h
            if y + line_h > size_px[1] - margin:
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

    # Clear old PNGs
    for p in OUTPUT_DIR.glob("*.png"):
        p.unlink()

    for pt in PT_LIST:
        for dpi in DPI_LIST:
            w_px = int(round(PAPER_INCH[0] * dpi))
            h_px = int(round(PAPER_INCH[1] * dpi))
            font_px = max(1, int(round(pt * dpi / 72.0)))
            img = render_text(text, font_px, (w_px, h_px))
            pt_tag = str(pt).replace(".", "p")
            out_path = OUTPUT_DIR / f"a4_pt{pt_tag}_{dpi}dpi.png"
            img.save(out_path)
            print(f"Saved: {out_path} ({w_px}x{h_px})")


if __name__ == "__main__":
    main()
