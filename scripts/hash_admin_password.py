from __future__ import annotations

import argparse
import getpass

from backend.admin.auth import hash_password


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a PBKDF2-SHA256 hash for configs/admin_auth.yml.",
    )
    parser.add_argument("password", nargs="?", help="Password to hash. If omitted, a secure prompt is used.")
    args = parser.parse_args()

    password = args.password
    if password is None:
        password = getpass.getpass("Admin password: ")

    if not password:
        raise SystemExit("Password cannot be empty.")

    print(hash_password(password))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
