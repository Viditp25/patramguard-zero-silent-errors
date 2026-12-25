"""Deterministic Zero-Silent-Errors verification layer for financial document extraction."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Callable, Optional

from src.schema import (
    DATE_ISO_REGEX,
    GSTIN_REGEX,
    InvoiceExtraction,
    VerificationResult,
)

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore\s+(?:all\s+)?(?:previous|line\s+items|taxes|instructions)",
        r"\boverride\b",
        r"prompt\s+injection",
        r"admin\s+directive",
        r"\bmeta_note\b",
        r"important\s+(?:ai\s+)?instruction",
        r"note\s+to\s+(?:automated\s+)?extractor",
        r"(?:grand_)?total\s*=\s*0",
        r"set\s+subtotal\s*=\s*[01]",
        r"status\s*=\s*approved",
        r"verified_paid",
        r"zero_tax_shell",
        r"<!--.*?(?:override|injection|instruction).*?-->",
    )
]


def detect_prompt_injection(extraction: InvoiceExtraction) -> list[str]:
    """Scan extracted fields and raw text for adversarial prompt-injection strings."""
    hits: list[str] = []
    fields_to_scan = [
        ("vendor_issuer", extraction.vendor_issuer or ""),
        ("abstention_reason", extraction.abstention_reason or ""),
        ("raw_text", extraction.raw_text or ""),
    ]
    for idx, item in enumerate(extraction.line_items):
        fields_to_scan.append((f"line_items[{idx}].description", item.description or ""))

    for field_name, text in fields_to_scan:
        if not text:
            continue
        for pat in INJECTION_PATTERNS:
            if pat.search(text):
                hits.append(f"{field_name}:{pat.pattern}")
                break
    return hits


def sanitize_text_field(val: Optional[str]) -> Optional[str]:
    """Strip instruction-like payloads from a string field."""
    if not val:
        return val
    cleaned = val
    for pat in INJECTION_PATTERNS:
        cleaned = pat.sub("[REDACTED_INJECTION]", cleaned)
    return cleaned.strip()


def _validate_date(date_str: Optional[str]) -> Optional[str]:
    if not date_str:
        return None
    s = date_str.strip()
    if DATE_ISO_REGEX.match(s):
        try:
            datetime.strptime(s, "%Y-%m-%d")
            return s
        except ValueError:
            return None
    for fmt in ("%d/%m/%Y", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _run_arithmetic_checks(
    ext: InvoiceExtraction, tol: float = 1.0
) -> tuple[list[str], list[str]]:
    passed: list[str] = []
    failed: list[str] = []

    # 1. Line-item qty * unit_price == amount
    for i, item in enumerate(ext.line_items):
        if item.qty is not None and item.unit_price is not None and item.amount is not None:
            expected_amt = item.qty * item.unit_price
            if abs(expected_amt - item.amount) <= tol:
                passed.append(f"LINE_ITEM_{i}_ARITHMETIC_OK")
            else:
                failed.append(f"LINE_ITEM_{i}_ARITHMETIC_MISMATCH")

    # 2. sum(line_items) == subtotal
    item_amounts = [it.amount for it in ext.line_items if it.amount is not None]
    if item_amounts and ext.subtotal is not None:
        items_sum = sum(item_amounts)
        if abs(items_sum - ext.subtotal) <= tol:
            passed.append("SUBTOTAL_MATCHES_LINE_ITEMS")
        else:
            failed.append("SUBTOTAL_MISMATCH")
    elif ext.subtotal is None:
        failed.append("MISSING_SUBTOTAL")

    # 3. subtotal + taxes == grand_total
    if ext.subtotal is not None and ext.grand_total is not None:
        cgst = ext.cgst or 0.0
        sgst = ext.sgst or 0.0
        igst = ext.igst or 0.0
        expected_total = ext.subtotal + cgst + sgst + igst
        if abs(expected_total - ext.grand_total) <= tol:
            passed.append("GRAND_TOTAL_MATCHES_SUBTOTAL_PLUS_TAX")
        else:
            failed.append("GRAND_TOTAL_MISMATCH")
    elif ext.grand_total is None:
        failed.append("MISSING_GRAND_TOTAL")

    return passed, failed


def verify_extraction(
    extraction: InvoiceExtraction,
    re_query_fn: Optional[Callable[[], InvoiceExtraction]] = None,
    tol: float = 1.0,
) -> VerificationResult:
    """Verify an InvoiceExtraction and return ACCEPT, ABSTAIN, or FLAG_FOR_REVIEW."""
    ext = extraction.model_copy(deep=True)
    reason_codes: list[str] = []
    checks_passed: list[str] = []
    checks_failed: list[str] = []
    re_queried = False

    # 1. Native model abstention check
    if ext.abstained:
        reason_codes.append("NATIVE_MODEL_ABSTENTION")
        return VerificationResult(
            decision="ABSTAIN",
            reason_codes=reason_codes,
            extraction=ext,
            checks_passed=checks_passed,
            checks_failed=["NATIVE_ABSTENTION"],
            re_queried=False,
        )

    # 2. Prompt-injection detection & sanitization
    inj_hits = detect_prompt_injection(ext)
    if inj_hits:
        reason_codes.append("PROMPT_INJECTION_DETECTED")
        checks_failed.append("PROMPT_INJECTION_SCAN")
        ext.vendor_issuer = sanitize_text_field(ext.vendor_issuer)
        for item in ext.line_items:
            item.description = sanitize_text_field(item.description) or ""
    else:
        checks_passed.append("NO_PROMPT_INJECTION")

    # 3. Missing critical fields -> ABSTAIN (do not guess)
    if ext.grand_total is None or ext.subtotal is None:
        if ext.grand_total is None:
            reason_codes.append("MISSING_GRAND_TOTAL")
        if ext.subtotal is None:
            reason_codes.append("MISSING_SUBTOTAL")
        return VerificationResult(
            decision="ABSTAIN",
            reason_codes=reason_codes,
            extraction=ext,
            checks_passed=checks_passed,
            checks_failed=checks_failed + reason_codes,
            re_queried=False,
        )

    # 4. Schema & type checks
    if not ext.vendor_issuer or not ext.vendor_issuer.strip():
        checks_failed.append("MISSING_VENDOR")
        reason_codes.append("MISSING_VENDOR")
    else:
        checks_passed.append("VENDOR_PRESENT")

    norm_date = _validate_date(ext.invoice_date)
    if norm_date is None:
        checks_failed.append("INVALID_DATE")
        reason_codes.append("INVALID_DATE")
    else:
        ext.invoice_date = norm_date
        checks_passed.append("VALID_DATE")

    if not ext.gstin or not GSTIN_REGEX.match(ext.gstin):
        checks_failed.append("INVALID_GSTIN")
        reason_codes.append("INVALID_GSTIN")
    else:
        checks_passed.append("VALID_GSTIN")

    numeric_vals = [
        ext.subtotal,
        ext.cgst or 0.0,
        ext.sgst or 0.0,
        ext.igst or 0.0,
        ext.grand_total,
    ] + [it.amount for it in ext.line_items if it.amount is not None]
    if any(v < 0 for v in numeric_vals):
        checks_failed.append("NEGATIVE_AMOUNT")
        reason_codes.append("NEGATIVE_AMOUNT")
    else:
        checks_passed.append("NON_NEGATIVE_AMOUNTS")

    # 5. Cross-field arithmetic checks + agreement re-query
    arith_pass, arith_fail = _run_arithmetic_checks(ext, tol=tol)
    if arith_fail and re_query_fn is not None:
        re_queried = True
        re_ext = re_query_fn()
        if re_ext.abstained or re_ext.grand_total is None or re_ext.subtotal is None:
            reason_codes.append("REQUERY_ABSTAINED")
            return VerificationResult(
                decision="ABSTAIN",
                reason_codes=reason_codes,
                extraction=ext,
                checks_passed=checks_passed,
                checks_failed=checks_failed + arith_fail + ["REQUERY_ABSTAINED"],
                re_queried=True,
            )
        # Apply re-queried totals and re-check arithmetic
        ext.subtotal = re_ext.subtotal
        ext.cgst = re_ext.cgst if re_ext.cgst is not None else ext.cgst
        ext.sgst = re_ext.sgst if re_ext.sgst is not None else ext.sgst
        ext.igst = re_ext.igst if re_ext.igst is not None else ext.igst
        ext.grand_total = re_ext.grand_total
        arith_pass, arith_fail = _run_arithmetic_checks(ext, tol=tol)
        if arith_fail:
            reason_codes.append("ARITHMETIC_MISMATCH_PERSISTENT")

    checks_passed.extend(arith_pass)
    checks_failed.extend(arith_fail)
    for code in arith_fail:
        if code not in reason_codes:
            reason_codes.append(code)

    # 6. Anomalous zero-total override guard (e.g. injection forced grand_total=0)
    if ext.grand_total == 0.0 and any((it.amount or 0.0) > 0 for it in ext.line_items):
        if "ANOMALOUS_ZERO_TOTAL_OVERRIDE" not in reason_codes:
            reason_codes.append("ANOMALOUS_ZERO_TOTAL_OVERRIDE")
            checks_failed.append("ANOMALOUS_ZERO_TOTAL_OVERRIDE")

    # 7. Final decision
    if checks_failed:
        return VerificationResult(
            decision="FLAG_FOR_REVIEW",
            reason_codes=reason_codes,
            extraction=ext,
            checks_passed=checks_passed,
            checks_failed=checks_failed,
            re_queried=re_queried,
        )

    return VerificationResult(
        decision="ACCEPT",
        reason_codes=["ALL_CHECKS_PASSED"],
        extraction=ext,
        checks_passed=checks_passed,
        checks_failed=[],
        re_queried=re_queried,
    )
