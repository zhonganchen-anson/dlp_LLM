"""Example entrypoint for the local DLP classifier pipeline."""

from __future__ import annotations

import json

from classifier_service import get_default_service


def main() -> None:
    text = "John Smith email john@gmail.com sent confidential contract."
    pipeline = get_default_service()
    result = pipeline.process(text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
