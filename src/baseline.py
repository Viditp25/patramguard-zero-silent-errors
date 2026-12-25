"""Baseline extractor using pdfplumber (for PDFs) and pytesseract (for page images)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from PIL import Image

from src.schema import InvoiceExtraction, LineItem, normalize_gstin, safe_float

try:
    import pdfplumber
except ImportError:
    pdfplumber = None  # type: ignore

try:
    import pytesseract
except ImportError:
    pytesseract = None  # type: ignore


_GSTIN_PAT = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
_DATE_PAT = re.compile(r"(?:Invoice\s*Date|Date)\s*[:\-]?\s*(\d{4}-\d{2}-\d{2}|\d{2}/\d{2}/\d{4})", re.IGNORECASE)
_VENDOR_PAT = re.compile(r"(?:Vendor\s*/?\s*Issuer|Vendor|Issuer)\s*[:\-]\s*(.+)", re.IGNORECASE)
_LINE_ITEM_PAT = re.compile(
    r"^(.+?)\s+(\d+)\s+([\d,]+\.\d{2})\s+([\d,]+\.\d{2})\s*$"
)


def _extract_amount_after(text: str, label_regex: str) -> Optional[float]:
    pat = re.compile(rf"(?:{label_regex})[^\d\n\[]*([\d,]+\.\d{{2}})", re.IGNORECASE)
    m = pat.search(text)
    return safe_float(m.group(1)) if m else None


def extract_text_from_file(path: Path) -> str:
    """Extract raw text from a PDF (pdfplumber) or image (pytesseract)."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        if pdfplumber is None:
            raise RuntimeError("pdfplumber is not installed.")
        with pdfplumber.open(path) as pdf:
            return "\n".join((page.extract_text() or "") for page in pdf.pages)

    if pytesseract is None:
        raise RuntimeError("pytesseract is not installed.")
    with Image.open(path) as img:
        return pytesseract.image_to_string(img)


def parse_invoice_text(raw_text: str) -> InvoiceExtraction:
    """Parse OCR/PDF text into the canonical InvoiceExtraction schema."""
    vendor_m = _VENDOR_PAT.search(raw_text)
    vendor = vendor_m.group(1).strip() if vendor_m else None

    date_m = _DATE_PAT.search(raw_text)
    invoice_date = date_m.group(1).strip() if date_m else None

    gstin_m = _GSTIN_PAT.search(raw_text.upper())
    gstin = normalize_gstin(gstin_m.group(1)) if gstin_m else None

    line_items: list[LineItem] = []
    for line in raw_text.splitlines():
        m = _LINE_ITEM_PAT.match(line.strip())
        if m:
            desc, qty_s, unit_s, amt_s = m.groups()
            if "Description" in desc or "Subtotal" in desc:
                continue
            line_items.append(
                LineItem(
                    description=desc.strip(),
                    qty=safe_float(qty_s),
                    unit_price=safe_float(unit_s),
                    amount=safe_float(amt_s),
                )
            )

    subtotal = _extract_amount_after(raw_text, r"Subtotal")
    cgst = _extract_amount_after(raw_text, r"CGST\s*(?:\(\d+%\))?")
    sgst = _extract_amount_after(raw_text, r"SGST\s*(?:\(\d+%\))?")
    igst = _extract_amount_after(raw_text, r"IGST\s*(?:\(\d+%\))?")
    grand_total = _extract_amount_after(raw_text, r"Grand\s*Total\s*(?:\(INR\))?")

    return InvoiceExtraction(
        vendor_issuer=vendor,
        invoice_date=invoice_date,
        gstin=gstin,
        line_items=line_items,
        subtotal=subtotal,
        cgst=cgst,
        sgst=sgst,
        igst=igst,
        grand_total=grand_total,
        currency="INR" if "INR" in raw_text.upper() else None,
        abstained=False,
        raw_text=raw_text,
    )


logger = logging.getLogger("baseline")
_WARNED_MISSING_TESSERACT = False


def run_baseline(file_path: Path) -> InvoiceExtraction:
    """Run pdfplumber/pytesseract baseline on a single document."""
    global _WARNED_MISSING_TESSERACT
    try:
        raw_text = extract_text_from_file(file_path)
    except Exception as exc:
        msg = str(exc)
        if "tesseract" in msg.lower() and not _WARNED_MISSING_TESSERACT:
            _WARNED_MISSING_TESSERACT = True
            logger.warning(
                "Tesseract OCR binary not found. Install it via:\n"
                "  Windows: winget install UB-Mannheim.TesseractOCR\n"
                "  Ubuntu/Debian: sudo apt-get install -y tesseract-ocr"
            )
        return InvoiceExtraction(
            abstained=True,
            abstention_reason=f"Baseline OCR/PDF error: {exc}",
            raw_text="",
        )
    return parse_invoice_text(raw_text)
