from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Suggest export DPI to match target model size")
    parser.add_argument("--image", type=Path, required=True, help="Path to a reference PNG")
    parser.add_argument("--ref-dpi", type=float, default=300.0, help="DPI used to create the reference PNG")
    parser.add_argument("--target-size", type=int, default=1024, help="Target short-side size (model input)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"image not found: {args.image}")

    img = Image.open(args.image)
    w, h = img.size
    short_side = min(w, h)

    scale = args.target_size / short_side
    suggested_dpi = args.ref_dpi * scale

    print(f"Image size: {w}x{h} (short side {short_side})")
    print(f"Reference DPI: {args.ref_dpi}")
    print(f"Target short side: {args.target_size}")
    print(f"Suggested export DPI: {suggested_dpi:.1f}")
    print("Tip: round to a common value like 100/120/125/150/200/300.")


if __name__ == "__main__":
    main()
