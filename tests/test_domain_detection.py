from src.sensitive.domains import detect_domain_hits, summarize_domain_hits


def test_domain_detection_covers_requested_scenarios() -> None:
    chunks = [
        {
            "source": "prompt.txt",
            "location": "prompt:body",
            "text": (
                "Clinical note for patient includes diagnosis and treatment plan. "
                "Bank account number and routing number appeared in a transaction record. "
                "Attorney-client privileged contract is under legal hold. "
                "Data governance and retention schedule are part of records management. "
                "GDPR and HIPAA obligations apply to this privacy impact assessment. "
                "Incident response team reviewed security log entries and CVE findings. "
                "User-generated content moderation queue flagged contact info in a profile."
            ),
        }
    ]

    hits = detect_domain_hits(chunks)
    counts = summarize_domain_hits(hits)

    assert counts["healthcare"] > 0
    assert counts["finance"] > 0
    assert counts["legal"] > 0
    assert counts["enterprise_governance"] > 0
    assert counts["privacy_compliance"] > 0
    assert counts["cybersecurity"] > 0
    assert counts["content_moderation"] > 0
