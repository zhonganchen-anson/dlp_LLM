from backend.admin.auth import AdminAuthStore, DEFAULT_ADMIN_AUTH_PATH


def test_default_admin_auth_file_authenticates_seed_account() -> None:
    store = AdminAuthStore(DEFAULT_ADMIN_AUTH_PATH)

    user = store.authenticate("ADMIN@example.com", "admin")

    assert user is not None
    assert user.email == "admin@example.com"
    assert store.authenticate("admin@example.com", "wrong-password") is None
