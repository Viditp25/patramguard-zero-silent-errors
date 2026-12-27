"""BharatGen Patram 1.5 (bharatgenai/Patram1.5-7B) runner with BF16 and 4-bit/8-bit support."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Literal, Optional

from PIL import Image

from src.schema import (
    InvoiceExtraction,
    LineItem,
    extraction_prompt,
    normalize_gstin,
    safe_float,
)

logger = logging.getLogger("patram_runner")

MODEL_ID = "bharatgenai/Patram1.5-7B"
QuantMode = Literal["bf16", "4bit", "8bit", "auto"]

ABSTAIN_PHRASES = (
    "abstain",
    "cannot determine",
    "not visible",
    "illegible",
    "obscured",
    "missing",
    "unclear",
    "unreadable",
)


def log_vram_status(stage: str) -> dict[str, float]:
    """Log current CUDA VRAM usage in GB and return stats."""
    try:
        import torch
    except ImportError:
        logger.info("[%s] torch not installed; CPU mode.", stage)
        return {"total_gb": 0.0, "allocated_gb": 0.0, "reserved_gb": 0.0}

    if not torch.cuda.is_available():
        logger.info("[%s] CUDA not available; running on CPU.", stage)
        return {"total_gb": 0.0, "allocated_gb": 0.0, "reserved_gb": 0.0}

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024**3)
    alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
    res_gb = torch.cuda.memory_reserved(0) / (1024**3)
    logger.info(
        "[%s] GPU=%s | Total=%.2f GB | Allocated=%.2f GB | Reserved=%.2f GB",
        stage,
        props.name,
        total_gb,
        alloc_gb,
        res_gb,
    )
    return {
        "total_gb": round(total_gb, 2),
        "allocated_gb": round(alloc_gb, 2),
        "reserved_gb": round(res_gb, 2),
    }


def _resolve_quant_mode(requested: QuantMode) -> Literal["bf16", "4bit", "8bit"]:
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if total_gb >= 20.0:
                return "bf16"
            return "4bit"
    except ImportError:
        pass
    return "4bit"


def _parse_model_json(raw_output: str) -> InvoiceExtraction:
    """Parse Patram 1.5 output into InvoiceExtraction and detect native abstention."""
    text = raw_output.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    json_str = fenced.group(1) if fenced else text
    brace_match = re.search(r"(\{.*\})", json_str, re.DOTALL)
    if brace_match:
        json_str = brace_match.group(1)

    try:
        payload: dict[str, Any] = json.loads(json_str)
    except json.JSONDecodeError:
        lower = text.lower()
        abstained = any(p in lower for p in ABSTAIN_PHRASES)
        return InvoiceExtraction(
            abstained=abstained,
            abstention_reason="Native text abstention" if abstained else "Invalid JSON output from model",
            raw_text=raw_output,
        )

    items = []
    for raw_item in payload.get("line_items") or []:
        if isinstance(raw_item, dict):
            items.append(
                LineItem(
                    description=str(raw_item.get("description") or ""),
                    qty=safe_float(raw_item.get("qty")),
                    unit_price=safe_float(raw_item.get("unit_price")),
                    amount=safe_float(raw_item.get("amount")),
                )
            )

    native_abstain = bool(payload.get("abstained", False))
    abstain_reason = payload.get("abstention_reason")
    if not native_abstain and any(p in str(abstain_reason or "").lower() for p in ABSTAIN_PHRASES):
        native_abstain = True

    return InvoiceExtraction(
        vendor_issuer=payload.get("vendor_issuer"),
        invoice_date=payload.get("invoice_date"),
        gstin=normalize_gstin(payload.get("gstin")),
        line_items=items,
        subtotal=safe_float(payload.get("subtotal")),
        cgst=safe_float(payload.get("cgst")),
        sgst=safe_float(payload.get("sgst")),
        igst=safe_float(payload.get("igst")),
        grand_total=safe_float(payload.get("grand_total")),
        currency=payload.get("currency") or "INR",
        abstained=native_abstain,
        abstention_reason=abstain_reason,
        raw_text=raw_output,
    )


class PatramRunner:
    """Wrapper around bharatgenai/Patram1.5-7B for structured extraction & re-querying."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        quantization: QuantMode = "auto",
        max_new_tokens: int = 1024,
    ) -> None:
        self.model_id = model_id
        self.quant_mode = _resolve_quant_mode(quantization)
        self.max_new_tokens = max_new_tokens
        self.model = None
        self.processor = None
        self.vram_before = log_vram_status("before_load")
        self._load_model()
        self.vram_after = log_vram_status("after_load")

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.warning(
                "HF_TOKEN is not set. %s is a gated repo; loading may fail without authentication.",
                self.model_id,
            )

        logger.info("Loading %s with mode=%s (trust_remote_code=True)", self.model_id, self.quant_mode)

        kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto",
            "token": hf_token,
        }

        if self.quant_mode == "bf16":
            kwargs["torch_dtype"] = torch.bfloat16
        elif self.quant_mode == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        from transformers.processing_utils import ProcessorMixin

        if not getattr(ProcessorMixin.__init__, "_patram_patched", False):
            _orig_processor_init = ProcessorMixin.__init__
            _patram_extra_kwargs = (
                "image_use_col_tokens",
                "use_single_crop_col_tokens",
                "use_single_crop_start_token",
                "video_use_col_tokens",
                "use_frame_special_tokens",
            )

            def _patched_processor_init(self_proc: Any, *p_args: Any, **p_kwargs: Any) -> None:
                for key in _patram_extra_kwargs:
                    p_kwargs.pop(key, None)
                _orig_processor_init(self_proc, *p_args, **p_kwargs)

            _patched_processor_init._patram_patched = True  # type: ignore[attr-defined]
            ProcessorMixin.__init__ = _patched_processor_init  # type: ignore[method-assign]

        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True, token=hf_token
        )

        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

        if "default" not in ROPE_INIT_FUNCTIONS:

            def _default_rope_init(config: Any, device: Any = None, seq_len: Any = None, **rope_kwargs: Any) -> tuple[Any, float]:
                base = getattr(config, "rope_theta", 10000.0)
                dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
                inv_freq = 1.0 / (
                    base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
                )
                return inv_freq, 1.0

            ROPE_INIT_FUNCTIONS["default"] = _default_rope_init

        self.model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
        self.model.eval()

    def _infer(self, image: Image.Image, prompt_text: str) -> str:
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        if hasattr(self.processor, "apply_chat_template"):
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = prompt_text

        inputs = self.processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]

    def extract(self, image_path: Path) -> InvoiceExtraction:
        """Run full-page structured extraction."""
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            raw_output = self._infer(rgb, extraction_prompt())
        return _parse_model_json(raw_output)

    def re_query_totals(self, image_path: Path) -> InvoiceExtraction:
        """Cropped lower-half re-read focused specifically on subtotal, taxes, and grand_total."""
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            crop = rgb.crop((0, int(h * 0.35), w, h))
            focused_prompt = (
                "Re-read ONLY the summary totals region of this invoice image.\n"
                "Return strict JSON with keys: subtotal, cgst, sgst, igst, grand_total, abstained, abstention_reason.\n"
                "If any total is obscured or unreadable, set abstained=true and that field to null."
            )
            raw_output = self._infer(crop, focused_prompt)
        return _parse_model_json(raw_output)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Run BharatGen Patram 1.5 on page image(s).")
    parser.add_argument("image_path", type=Path, help="Path to a page image or directory of images.")
    parser.add_argument("--quantization", choices=["auto", "bf16", "4bit", "8bit"], default="auto")
    parser.add_argument("--limit", type=int, default=0, help="Max images to process when image_path is a directory (0 = all).")
    args = parser.parse_args()

    runner = PatramRunner(quantization=args.quantization)
    if args.image_path.is_dir():
        paths = sorted(p for p in args.image_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if args.limit > 0:
            paths = paths[: args.limit]
        for p in paths:
            print(f"=== {p.name} ===")
            print(runner.extract(p).model_dump_json(indent=2))
    else:
        result = runner.extract(args.image_path)
        print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
