"""Replace Figure 5's original labels while retaining its point-cloud renders."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ORIGINAL_SHA256 = "22cf11bb7650e10bb3b51dd424f932a7aee93f33826291e4e856d4746a651c29"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--font-dir", type=Path, help="Optional directory with times.ttf and timesbd.ttf")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    source = args.source.read_bytes()
    if sha256(source).hexdigest() != ORIGINAL_SHA256:
        raise ValueError("The source differs from the original Figure 5 PDF.")
    reader = PdfReader(BytesIO(source))
    writer = PdfWriter()
    page = writer.add_page(reader.pages[0])
    content = page.get_contents().get_data()
    content, text_count = re.subn(rb"\bBT\b.*?\bET\b", b"", content, flags=re.S)
    content, dash_count = re.subn(
        rb"q [^\n]* /F1-timesbd-uni000000b1 Do Q", b"", content
    )
    content, swatch_count = re.subn(
        rb"[\d.]+ 8\.4725 m\s+[\d.]+ 8\.4725 l\s+[\d.]+ 18\.8225 l"
        rb"\s+[\d.]+ 18\.8225 l\s+h\s+f\b", b"", content
    )
    if (text_count, dash_count, swatch_count) != (9, 3, 3):
        raise ValueError(f"Unexpected annotation counts: {text_count}, {dash_count}, {swatch_count}")
    updated = DecodedStreamObject()
    updated.set_data(content)
    page.replace_contents(updated)

    regular, bold = "Times-Roman", "Times-Bold"
    if args.font_dir:
        for name, file in (("Times New Roman", "times.ttf"), ("Times New Roman Bold", "timesbd.ttf")):
            pdfmetrics.registerFont(TTFont(name, str(args.font_dir / file)))
        regular, bold = "Times New Roman", "Times New Roman Bold"
    buffer = BytesIO()
    layer = Canvas(buffer, pagesize=(float(page.mediabox.width), float(page.mediabox.height)))
    layer.setFillColorRGB(.067, .067, .067)
    layer.setFont(bold, 17)
    for center, limit in zip((110.835, 329.054, 547.274), (11, 22, 33)):
        layer.drawCentredString(center, 471, f"Frames 0–{limit}")
    layer.setFont(bold, 18)
    for y, mark in zip((445, 297.3, 149.7), ("a", "b", "c")):
        layer.drawString(24, y, f"({mark})")
    layer.setFont(regular, 16)
    for x, stage, color in zip((173.5, 283.5, 393.5), (1, 2, 3),
                               ("#B8B8B8", "#76A9C6", "#75AD82")):
        layer.saveState()
        layer.setFillColor(color)
        layer.setFillAlpha(.72)
        layer.rect(x, 8.47, 18.6, 10.35, fill=1, stroke=0)
        layer.restoreState()
        layer.drawString(x + 24, 8, f"Window {stage}")
    layer.save()
    page.merge_page(PdfReader(BytesIO(buffer.getvalue())).pages[0])
    writer.add_metadata({"/Title": "ScalLoc Figure 5 — Cumulative point clouds"})
    with args.output.open("wb") as stream:
        writer.write(stream)


if __name__ == "__main__":
    main()
