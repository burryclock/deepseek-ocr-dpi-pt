from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepSeek-OCR local weights test")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"E:\jupyter notebook"),
        help="Local directory containing DeepSeek-OCR weights",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(r"C:\Users\burry\Desktop\7af5718953800d88bd74bd2e7c18d294.jpg"),
        help="Image file to OCR",
    )
    parser.add_argument("--output", type=Path, default=Path("./ocr_output_hf_local"))
    parser.add_argument(
        "--prompt",
        type=str,
        default="<image>\nFree OCR. ",
        help="Prompt (must include <image>)",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--attn",
        choices=["auto", "sdpa", "flash_attention_2", "eager"],
        default="auto",
    )
    return parser.parse_args()


def pick_attn_impl(choice: str) -> str:
    if choice != "auto":
        return choice
    try:
        import flash_attn  # noqa: F401
        return "flash_attention_2"
    except Exception:
        return "sdpa"


def pick_dtype(device: str) -> torch.dtype:
    if device == "cuda" and torch.cuda.is_available():
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.model_dir.exists():
        raise FileNotFoundError(f"model dir not found: {args.model_dir}")
    if not args.image.exists():
        raise FileNotFoundError(f"image not found: {args.image}")

    attn_impl = pick_attn_impl(args.attn)
    dtype = pick_dtype(args.device)

    print(f"Loading tokenizer from: {args.model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    print(f"Loading model from: {args.model_dir} ({attn_impl=}, {dtype=})")
    model = AutoModel.from_pretrained(
        args.model_dir,
        _attn_implementation=attn_impl,
        trust_remote_code=True,
        use_safetensors=True,
    )
    model = model.eval()
    if args.device == "cuda" and torch.cuda.is_available():
        model = model.cuda().to(dtype)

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
