from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "deepseek-ai/DeepSeek-OCR"
DEFAULT_IMAGE = Path(r"C:\Users\burry\Desktop\7af5718953800d88bd74bd2e7c18d294.jpg")
DEFAULT_OUTPUT = Path("./ocr_output_hf")
DEFAULT_PROMPT = "<image>\n<|grounding|>Convert the document to markdown. "


def pick_attn_impl() -> str:
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def pick_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepSeek-OCR official HF test runner")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE, help="Path to image file")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Prompt text (include <image>)")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Device to run on")
    parser.add_argument("--attn", type=str, default="auto", choices=["auto", "flash_attention_2", "sdpa"], help="Attention implementation")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    attn_impl = pick_attn_impl() if args.attn == "auto" else args.attn
    dtype = pick_dtype() if args.device == "cuda" else torch.float32

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print(f"Loading model ({attn_impl=}, {dtype=})")
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        _attn_implementation=attn_impl,
        trust_remote_code=True,
        use_safetensors=True,
    )
    model = model.eval()
    if args.device == "cuda" and torch.cuda.is_available():
        model = model.cuda().to(dtype)

    if not args.image.exists():
        raise FileNotFoundError(f"image not found: {args.image}")

    print("Running infer...")
    res = model.infer(
        tokenizer,
        prompt=args.prompt,
        image_file=str(args.image),
        output_path=str(args.output),
        base_size=1024,
        image_size=640,
        crop_mode=True,
        save_results=True,
        test_compress=True,
    )
    print("\n================ OCR RESULT ================")
    print(res)
    print("===========================================")


if __name__ == "__main__":
    main()
