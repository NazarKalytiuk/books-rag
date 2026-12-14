"""
Convert a scanned PDF to Markdown using Apple Vision OCR.
Processes each page as an image, runs VNRecognizeTextRequest,
and outputs structured markdown.
"""

import Quartz
import Vision
from Foundation import NSArray, NSURL


def pdf_page_to_cgimage(pdf_path, page_index, scale=2.0):
    """Render a PDF page to a CGImage at the given scale."""
    url = NSURL.fileURLWithPath_(pdf_path)
    pdf_doc = Quartz.CGPDFDocumentCreateWithURL(url)
    if not pdf_doc:
        raise RuntimeError(f"Could not open PDF: {pdf_path}")

    page = Quartz.CGPDFDocumentGetPage(pdf_doc, page_index + 1)  # 1-indexed
    if not page:
        return None

    page_rect = Quartz.CGPDFPageGetBoxRect(page, Quartz.kCGPDFMediaBox)
    w = int(page_rect.size.width * scale)
    h = int(page_rect.size.height * scale)

    color_space = Quartz.CGColorSpaceCreateDeviceRGB()
    ctx = Quartz.CGBitmapContextCreate(
        None, w, h, 8, w * 4, color_space,
        Quartz.kCGImageAlphaPremultipliedLast
    )

    Quartz.CGContextSetRGBFillColor(ctx, 1, 1, 1, 1)
    Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, w, h))

    Quartz.CGContextScaleCTM(ctx, scale, scale)
    Quartz.CGContextDrawPDFPage(ctx, page)

    cgimage = Quartz.CGBitmapContextCreateImage(ctx)
    return cgimage


def ocr_cgimage(cgimage, languages=None):
    """Run Apple Vision OCR on a CGImage. Returns list of recognized text lines."""
    if languages is None:
        languages = ["ru", "en"]

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(
        cgimage, None
    )

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(languages)
    request.setUsesLanguageCorrection_(True)

    success = handler.performRequests_error_([request], None)
    if not success[0]:
        return []

    results = request.results()
    if not results:
        return []

    lines = []
    for observation in results:
        candidate = observation.topCandidates_(1)
        if candidate and len(candidate) > 0:
            text = candidate[0].string()
            bbox = observation.boundingBox()
            lines.append({
                "text": text,
                "x": bbox.origin.x,
                "y": bbox.origin.y,
                "w": bbox.size.width,
                "h": bbox.size.height,
            })

    # Vision returns results top-to-bottom already, but sort by y descending
    # (Vision coords: origin bottom-left, so higher y = higher on page)
    lines.sort(key=lambda l: -l["y"])
    return lines


def lines_to_markdown(lines):
    """Convert OCR lines to basic markdown text."""
    if not lines:
        return ""

    text_parts = []
    for line in lines:
        t = line["text"].strip()
        if t:
            text_parts.append(t)

    return "\n".join(text_parts)


def convert_pdf(pdf_path, output_path, scale=2.0):
    """Convert entire PDF to markdown using Vision OCR."""
    url = NSURL.fileURLWithPath_(pdf_path)
    pdf_doc = Quartz.CGPDFDocumentCreateWithURL(url)
    if not pdf_doc:
        raise RuntimeError(f"Could not open PDF: {pdf_path}")

    num_pages = Quartz.CGPDFDocumentGetNumberOfPages(pdf_doc)
    print(f"PDF has {num_pages} pages. Starting OCR...")

    all_text = []

    for i in range(num_pages):
        cgimage = pdf_page_to_cgimage(pdf_path, i, scale=scale)
        if cgimage is None:
            print(f"  Page {i+1}/{num_pages}: skipped (no image)")
            continue

        lines = ocr_cgimage(cgimage)
        page_md = lines_to_markdown(lines)

        all_text.append(f"<!-- Page {i+1} -->\n\n{page_md}")

        if (i + 1) % 10 == 0 or (i + 1) == num_pages:
            print(f"  Page {i+1}/{num_pages} done")

    full_md = "\n\n---\n\n".join(all_text)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_md)

    print(f"\nDone! Output: {output_path} ({len(full_md)} chars)")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("pdf", type=Path, help="scanned PDF to convert")
    parser.add_argument(
        "output", type=Path, nargs="?",
        help="markdown file to write (default: the PDF's path with .md)",
    )
    parser.add_argument("--scale", type=float, default=2.0, help="render scale (default 2.0)")
    args = parser.parse_args()
    convert_pdf(str(args.pdf), str(args.output or args.pdf.with_suffix(".md")), scale=args.scale)
