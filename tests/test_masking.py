from src.pii.gliner_mask import GlinerPIIMasker


def test_placeholder_stability_for_repeated_entity() -> None:
    masker = GlinerPIIMasker(
        model_name_or_path="models/gliner",
        force_regex_fallback=True,
    )
    text = "Email jane.doe@example.com then jane.doe@example.com again."
    out = masker.mask_text(text)
    masked = out["masked_text"]
    spans = out["pii_spans"]

    assert "<EMAIL_1>" in masked
    assert masked.count("<EMAIL_1>") == 2
    assert len(spans) >= 2
    assert all(span.placeholder == "<EMAIL_1>" for span in spans)


def test_regex_fallback_detects_regulated_identifiers() -> None:
    masker = GlinerPIIMasker(
        model_name_or_path="models/gliner",
        force_regex_fallback=True,
    )
    text = (
        "Patient MRN: A12345 DOB: 1990-01-02 SSN: 123-45-6789 "
        "account number 123456789012 routing number 021000021 "
        "policy number P123456789 EIN: 12-3456789 "
        "passport number X1234567 driver's license D1234567 "
        "login from 10.12.34.56 mac aa:bb:cc:dd:ee:ff."
    )
    out = masker.mask_text(text)
    labels = {span.label for span in out["pii_spans"]}
    masked = out["masked_text"]

    assert {"MEDICAL_RECORD", "DOB", "SSN", "BANK_ACCOUNT", "ROUTING_NUMBER"}.issubset(labels)
    assert {"INSURANCE_ID", "TAX_ID", "PASSPORT", "DRIVER_LICENSE"}.issubset(labels)
    assert {"IP_ADDRESS", "MAC_ADDRESS"}.issubset(labels)
    assert "<SSN_1>" in masked
    assert "<BANK_ACCOUNT_1>" in masked
