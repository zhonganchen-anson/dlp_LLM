"""Run local DLP pre-filter scan over prompt and attachments."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.extract.router import FileExtraction, extract_attachments
from src.pii.gliner_mask import GlinerPIIMasker
from src.risk.business_classifier import (
    SafeFallbackBusinessClassifier,
    build_local_classifier,
    estimate_pii_score,
    risk_action_for_score,
)
from src.risk.prompt_injection_classifier import (
    SafeFallbackPromptInjectionClassifier,
    build_local_prompt_injection_classifier,
)
from src.risk.policy import load_policy
from src.sensitive.secrets import redact_secrets


LOGGER = logging.getLogger("run_scan")


def _configure_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s")


def _safe_read_prompt(prompt_path: Path) -> str:
    if not prompt_path.exists():
        raise FileNotFoundError(f"Missing prompt file: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8", errors="ignore")


def _sanitize_span_payload(mask_output: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [span.to_audit_dict() for span in mask_output["pii_spans"]]


def _summarize_pii(masked_items: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for item in masked_items:
        for span in item.get("pii_spans", []):
            if isinstance(span, dict):
                label = span.get("label")
            else:
                label = getattr(span, "label", None)
            if label:
                counts[str(label)] += 1
    return dict(counts)

def _collect_extraction_failures(extractions: List[FileExtraction]) -> List[dict]:
    failures: List[dict] = []
    for item in extractions:
        if item.status not in {"ok", "partial", "truncated"}:
            failures.append(
                {
                    "file": item.file,
                    "status": item.status,
                    "warnings": item.warnings,
                }
            )
    return failures


def _load_business_classifier(models_dir: Path):
    model_dir = models_dir / "deberta_zeroshot"
    try:
        classifier = build_local_classifier(model_dir)
        LOGGER.info(
            "Business classifier loaded from local path %s (device=%s)",
            model_dir,
            classifier.loaded_device,
        )
        return classifier
    except Exception as exc:
        LOGGER.warning(
            "Failed to load local business classifier at %s (%s). Using safe fallback.",
            model_dir,
            exc,
        )
        fallback = SafeFallbackBusinessClassifier()
        fallback.load()
        return fallback


def _load_prompt_injection_classifier(models_dir: Path):
    model_dir = models_dir / "prompt_injection_model"
    try:
        classifier = build_local_prompt_injection_classifier(model_dir)
        LOGGER.info(
            "Prompt-injection classifier loaded from local path %s (device=%s)",
            model_dir,
            classifier.loaded_device,
        )
        return classifier
    except Exception as exc:
        LOGGER.warning(
            "Failed to load local prompt-injection classifier at %s (%s). Using safe fallback.",
            model_dir,
            exc,
        )
        fallback = SafeFallbackPromptInjectionClassifier()
        fallback.load()
        return fallback


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Local DLP scan for prompt + attachments.")
    parser.add_argument("--input_dir", default="input")
    parser.add_argument("--output_dir", default="output")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--policy", default="configs/policy.yml")
    parser.add_argument("--debug", action="store_true")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    _configure_logging(args.debug)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    models_dir = Path(args.models_dir)
    policy = load_policy(args.policy)
    business_classifier = _load_business_classifier(models_dir)
    prompt_injection_classifier = _load_prompt_injection_classifier(models_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    prompt_text = _safe_read_prompt(input_dir / "prompt.txt")
    extractions = extract_attachments(input_dir, policy)

    masker = GlinerPIIMasker(
        model_name_or_path=policy["pii"]["gliner_model"],
        labels=policy["pii"]["labels"],
        debug=args.debug,
    )
    LOGGER.info("PII backend: %s", masker.backend)

    masked_prompt = masker.mask_text(prompt_text)
    masked_prompt_text, _ = redact_secrets(masked_prompt["masked_text"])

    extraction_payload: List[dict] = [
        {
            "file": "prompt.txt",
            "file_type": "prompt",
            "status": "ok",
            "warnings": [],
            "chunks": [
                {
                    "file": "prompt.txt",
                    "location": "prompt:body",
                    "chunk_index": 0,
                    "text": masked_prompt_text,
                    "pii_spans": _sanitize_span_payload(masked_prompt),
                }
            ],
        }
    ]
    masked_chunk_records: List[Dict[str, Any]] = []

    for extracted in extractions:
        masked_chunks_payload: List[dict] = []
        for chunk in extracted.chunks:
            masked = masker.mask_text(chunk.text)
            redacted_text, _ = redact_secrets(masked["masked_text"])
            masked_chunk_records.append(
                {
                    "source": chunk.file,
                    "location": chunk.location,
                    "text": redacted_text,
                    "pii_spans": _sanitize_span_payload(masked),
                }
            )
            masked_chunks_payload.append(
                {
                    "file": chunk.file,
                    "location": chunk.location,
                    "chunk_index": chunk.chunk_index,
                    "text": redacted_text,
                    "pii_spans": _sanitize_span_payload(masked),
                }
            )

        extraction_payload.append(
            {
                "file": extracted.file,
                "file_type": extracted.file_type,
                "status": extracted.status,
                "warnings": extracted.warnings,
                "chunks": masked_chunks_payload,
            }
        )

    # PII counts (masked-safe)
    pii_prompt_item = {
        "pii_spans": masked_prompt["pii_spans"],
    }
    pii_counts_prompt = _summarize_pii([pii_prompt_item])
    pii_counts_chunks = _summarize_pii(
        [{"pii_spans": [span for span in item.get("pii_spans", [])]} for item in masked_chunk_records]
    )
    pii_type_counts: Dict[str, int] = defaultdict(int)
    for label, count in pii_counts_prompt.items():
        pii_type_counts[label] += count
    for label, count in pii_counts_chunks.items():
        pii_type_counts[label] += count
    pii_total = int(sum(pii_type_counts.values()))

    # Business classification runs on masked text only.
    masked_text_for_classifier_parts = [masked_prompt_text]
    masked_text_for_classifier_parts.extend(item["text"] for item in masked_chunk_records)
    masked_text_for_classifier = "\n\n".join(
        part for part in masked_text_for_classifier_parts if isinstance(part, str) and part
    )

    prompt_entity_scores = [span.score for span in masked_prompt["pii_spans"]]
    chunk_entity_scores = [
        span.get("score")
        for item in masked_chunk_records
        for span in item.get("pii_spans", [])
        if isinstance(span, dict)
    ]
    pii_score = estimate_pii_score(
        entity_scores=[*prompt_entity_scores, *chunk_entity_scores],
        pii_total=pii_total,
    )
    classification = business_classifier.analyze_text(
        masked_text=masked_text_for_classifier,
        pii_score=pii_score,
    )
    prompt_injection = prompt_injection_classifier.analyze_text(masked_text_for_classifier)
    prompt_attack_probability = float(prompt_injection["prompt_attack_probability"])
    business_probability = float(classification["business_probability"])
    risk_score = int(round(100.0 * max(business_probability, prompt_attack_probability)))
    action = risk_action_for_score(risk_score)

    extraction_failures = _collect_extraction_failures(extractions)

    (output_dir / "masked_prompt.txt").write_text(masked_prompt_text, encoding="utf-8")
    (output_dir / "extracted_attachments_masked.json").write_text(
        json.dumps(extraction_payload, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    scan_result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_dir": str(input_dir.resolve()),
        "models_dir": str(models_dir.resolve()),
        "policy_path": str(Path(args.policy).resolve()) if args.policy else None,
        "pii_backend": masker.backend,
        "risk_score": risk_score,
        "decision": action,
        "action": action,
        "pii_score": classification["pii_score"],
        "business_probability": business_probability,
        "prompt_attack_probability": prompt_attack_probability,
        "prompt_attack_label": prompt_injection["prompt_attack_label"],
        "aggregation_method": "max_business_prompt_attack",
        "top_label": classification["top_label"],
        "label_probabilities": classification["label_probabilities"],
        "metrics": {
            "pii_type_counts": dict(pii_type_counts),
            "pii_total": pii_total,
            "combined_risk_probability": max(business_probability, prompt_attack_probability),
            "files_scanned": len(extractions) + 1,
            "files_with_failures": len(extraction_failures),
        },
        "prompt_pii_spans": _sanitize_span_payload(masked_prompt),
        "file_statuses": [
            {"file": "prompt.txt", "file_type": "prompt", "status": "ok", "warnings": []}
        ]
        + [
            {"file": item.file, "file_type": item.file_type, "status": item.status, "warnings": item.warnings}
            for item in extractions
        ],
    }
    (output_dir / "scan_result.json").write_text(
        json.dumps(scan_result, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )

    print(
        f"Action={action} RiskScore={risk_score} "
        f"PII={classification['pii_score']:.3f} Biz={business_probability:.3f} "
        f"PromptAttack={prompt_attack_probability:.3f}"
    )


if __name__ == "__main__":
    main()
