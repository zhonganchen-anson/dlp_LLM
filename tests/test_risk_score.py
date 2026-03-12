from src.risk.policy import DEFAULT_POLICY
from src.risk.score import score_risk
from src.sensitive.domains import DomainHit
from src.sensitive.keywords import KeywordHit
from src.sensitive.secrets import SecretHit


def test_risk_scoring_blocks_on_secret() -> None:
    policy = DEFAULT_POLICY
    risk = score_risk(
        pii_type_counts={"EMAIL": 1},
        pii_total=1,
        secret_hits=[SecretHit(match_type="private_key_block", source="prompt.txt", location="body")],
        delib_scores=[{"p_delib": 0.2, "source": "prompt", "location": "body", "snippet": "x"}],
        keyword_hits=[],
        extraction_failures=[],
        business_sensitive=False,
        policy=policy,
    )
    assert risk.decision == "BLOCK"
    assert risk.risk_score >= policy["risk"]["minimum_block_score_with_secret"]


def test_risk_scoring_warns_when_business_sensitive_without_secret() -> None:
    policy = DEFAULT_POLICY
    risk = score_risk(
        pii_type_counts={},
        pii_total=0,
        secret_hits=[],
        delib_scores=[{"p_delib": 0.95, "source": "prompt", "location": "body", "snippet": "pricing plan"}],
        keyword_hits=[
            KeywordHit(keyword="pricing", source="prompt.txt", location="prompt:body", snippet="pricing")
        ],
        extraction_failures=[],
        business_sensitive=True,
        policy=policy,
    )
    assert risk.decision in {"WARN", "BLOCK"}
    assert risk.risk_score > 0


def test_risk_scoring_includes_domain_evidence() -> None:
    policy = DEFAULT_POLICY
    risk = score_risk(
        pii_type_counts={},
        pii_total=0,
        secret_hits=[],
        delib_scores=[{"p_delib": 0.1, "source": "prompt", "location": "body", "snippet": "x"}],
        keyword_hits=[],
        extraction_failures=[],
        business_sensitive=True,
        policy=policy,
        domain_hits=[
            DomainHit(
                domain="cybersecurity",
                indicator="incident response",
                source="prompt.txt",
                location="prompt:body",
                snippet="incident response table",
            )
        ],
    )
    assert "domain_hits" in risk.evidence
    assert risk.evidence["domain_counts"]["cybersecurity"] == 1
    assert any("domain signal hit" in reason for reason in risk.reasons)
