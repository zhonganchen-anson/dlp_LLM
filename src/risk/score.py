"""Risk scoring and ALLOW/WARN/BLOCK decision logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List

from src.sensitive.domains import DomainHit
from src.sensitive.keywords import KeywordHit
from src.sensitive.secrets import SecretHit


@dataclass
class RiskResult:
    risk_score: float
    severity: str
    decision: str
    delib_max: float
    business_sensitive: bool
    reasons: List[str]
    evidence: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _severity_from_score(score: float, thresholds: Dict[str, float]) -> str:
    ordered = sorted(thresholds.items(), key=lambda item: item[1])
    chosen = ordered[0][0]
    for label, threshold in ordered:
        if score >= threshold:
            chosen = label
    return chosen


def score_risk(
    pii_type_counts: Dict[str, int],
    pii_total: int,
    secret_hits: Iterable[SecretHit],
    delib_scores: List[dict],
    keyword_hits: Iterable[KeywordHit],
    extraction_failures: List[dict],
    business_sensitive: bool,
    policy: Dict[str, Any],
    domain_hits: Iterable[DomainHit] | None = None,
) -> RiskResult:
    weights = policy["risk"]["weights"]
    warn_threshold = float(policy["risk"]["warn_threshold"])
    block_threshold = float(policy["risk"]["block_threshold"])
    min_secret_block_score = float(policy["risk"]["minimum_block_score_with_secret"])
    block_on_any_secret = bool(policy["risk"].get("block_on_any_secret", True))
    severity_thresholds = policy["risk"]["severity_thresholds"]

    secrets_list = list(secret_hits)
    keyword_list = list(keyword_hits)
    domain_list = list(domain_hits or [])
    delib_max = max((float(s["p_delib"]) for s in delib_scores), default=0.0)
    pii_types_present = sum(1 for count in pii_type_counts.values() if count > 0)
    domain_types_present = len({hit.domain for hit in domain_list})

    score = 0.0
    score += weights["pii_total"] * min(pii_total, 80)
    score += weights["pii_types"] * pii_types_present
    score += weights["secrets"] * len(secrets_list)
    score += weights["delib"] * delib_max
    score += weights["keywords"] * len(keyword_list)
    score += weights.get("domain_hits", 0.0) * min(len(domain_list), 40)
    score += weights.get("domain_types", 0.0) * domain_types_present
    score += weights["extraction_failures"] * len(extraction_failures)
    if business_sensitive:
        score += weights.get("business_sensitive_bonus", 0.0)
    if secrets_list:
        score = max(score, min_secret_block_score)
    score = float(min(100.0, round(score, 2)))

    severity = _severity_from_score(score, severity_thresholds)
    if block_on_any_secret and secrets_list:
        decision = "BLOCK"
    elif score >= block_threshold:
        decision = "BLOCK"
    elif score >= warn_threshold:
        decision = "WARN"
    else:
        decision = "ALLOW"

    top_delib = sorted(delib_scores, key=lambda item: item["p_delib"], reverse=True)[:3]
    top_keywords = [
        {"keyword": hit.keyword, "source": hit.source, "location": hit.location, "snippet": hit.snippet}
        for hit in keyword_list[:10]
    ]
    top_domains = [
        {
            "domain": hit.domain,
            "indicator": hit.indicator,
            "source": hit.source,
            "location": hit.location,
            "snippet": hit.snippet,
        }
        for hit in domain_list[:15]
    ]
    secret_types = sorted({hit.match_type for hit in secrets_list})

    reasons: List[str] = []
    if secrets_list:
        reasons.append(f"{len(secrets_list)} secret pattern hit(s)")
    if delib_max >= policy["sensitive"]["delib_threshold"]:
        reasons.append(f"high deliberative probability ({delib_max:.3f})")
    if keyword_list:
        reasons.append(f"{len(keyword_list)} sensitive keyword hit(s)")
    if domain_list:
        reasons.append(f"{len(domain_list)} domain signal hit(s) across {domain_types_present} domain(s)")
    if pii_total > 0:
        reasons.append(f"{pii_total} masked PII entity hit(s)")
    if extraction_failures:
        reasons.append(f"{len(extraction_failures)} extraction failure(s)")
    if not reasons:
        reasons.append("no high-risk indicators detected")

    evidence = {
        "top_deliberative_chunks": top_delib,
        "keyword_hits": top_keywords,
        "domain_hits": top_domains,
        "domain_counts": {
            domain: sum(1 for hit in domain_list if hit.domain == domain)
            for domain in sorted({hit.domain for hit in domain_list})
        },
        "secret_match_types": secret_types,
        "extraction_failures": extraction_failures,
    }

    return RiskResult(
        risk_score=score,
        severity=severity,
        decision=decision,
        delib_max=delib_max,
        business_sensitive=business_sensitive,
        reasons=reasons,
        evidence=evidence,
    )
