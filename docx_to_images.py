from __future__ import annotations

import argparse
from pathlib import Path

import fitz  # PyMuPDF


def convert_docx_to_pdf(docx_path: Path, pdf_path: Path) -> None:
    try:
        from docx2pdf import convert  # requires Word/WPS on Windows
    except Exception as e:
        raise RuntimeError(
            "docx2pdf is required to convert DOCX to PDF. "
            "Install it with: pip install docx2pdf"
        ) from e

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    convert(str(docx_path), str(pdf_path))


def render_pdf_to_images(pdf_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    paths: list[Path] = []

    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    for i in range(doc.page_count):
        page = doc.load_page(i)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"{pdf_path.stem}_p{i+1:02d}_{dpi}dpi.png"
        pix.save(out_path)
        paths.append(out_path)

    doc.close()
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DOCX to PDF and render pages to images")
    parser.add_argument("--docx", type=Path, required=False, help="Path to .docx file")
    parser.add_argument("--pdf", type=Path, required=False, help="Path to .pdf file")
    parser.add_argument("--out", type=Path, default=Path("./outputs/docx_images"), help="Output directory")
    parser.add_argument("--dpi", type=int, default=300, help="Render DPI for output images")
    parser.add_argument("--pt", type=float, default=None, help="Font size in pt (used for filename tag)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = args.out.resolve()

    if args.pdf:
        pdf_path = args.pdf.resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
    elif args.docx:
        docx_path = args.docx.resolve()
        if not docx_path.exists():
            raise FileNotFoundError(f"DOCX not found: {docx_path}")
        pdf_path = out_dir / f"{docx_path.stem}.pdf"
        print(f"Converting DOCX to PDF: {docx_path} -> {pdf_path}")
        convert_docx_to_pdf(docx_path, pdf_path)
    else:
        raise ValueError("Provide --pdf or --docx")

    print(f"Rendering PDF to images at {args.dpi} dpi...")
    images = render_pdf_to_images(pdf_path, out_dir, args.dpi)

    print("Images saved:")
    if args.pt is not None:
        renamed = []
        pt_tag = str(args.pt).rstrip("0").rstrip(".")
        pt_tag = pt_tag.replace(".", "p")
        for p in images:
            new_name = f"{p.stem}_{pt_tag}pt{p.suffix}"
            new_path = p.with_name(new_name)
            if new_path.exists():
                new_path.unlink()
            p.rename(new_path)
            renamed.append(new_path)
        for p in renamed:
            print(p)
    else:
        for p in images:
            print(p)


if __name__ == "__main__":
    main()
