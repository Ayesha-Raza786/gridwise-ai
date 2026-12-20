"""
Module 7: Role-based authentication (manager / viewer).

Accounts come from Streamlit secrets or environment variables, never from the code:
    MANAGER_USER, MANAGER_PASSWORD, VIEWER_USER, VIEWER_PASSWORD
Passwords are compared in constant time. After 5 wrong attempts in a session the login is
locked for 60 seconds. This is a simple role-based login suitable for a pilot, not a replacement for
a proper identity provider (production use would add SSO / OAuth).

Roles
  manager: every page, CSV upload, tariff edits, audit report, audit log
  viewer : monitoring, forecast and anomalies, AI questions (read-only)
"""
from __future__ import annotations

import hmac
import time

ROLES = ("manager", "viewer")
PAGES_BY_ROLE = {
    "manager": ["Monitoring", "Forecast & anomalies", "Optimization & solar", "AI assistant", "Audit log"],
    "viewer": ["Monitoring", "Forecast & anomalies", "AI assistant"],
}
PERMISSIONS = {
    "manager": {"upload", "report", "edit_tariff", "view_log"},
    "viewer": set(),
}
MAX_ATTEMPTS = 5
LOCK_SECONDS = 60


def can(role: str, permission: str) -> bool:
    return permission in PERMISSIONS.get(role, set())


def configured_accounts(get_secret) -> dict[str, tuple[str, str]]:
    """Returns {username: (password, role)} from secrets. Skips roles with no password set."""
    accounts = {}
    for role in ROLES:
        pw = get_secret(f"{role.upper()}_PASSWORD")
        user = get_secret(f"{role.upper()}_USER") or role
        if pw:
            accounts[user] = (pw, role)
    return accounts


def check_credentials(username: str, password: str, accounts: dict) -> str | None:
    """Returns the role if valid, else None. Constant-time password comparison."""
    entry = accounts.get((username or "").strip())
    # Compare against a dummy value for unknown usernames so timing does not reveal valid usernames.
    dummy = "x" * 12
    stored, role = entry if entry else (dummy, None)
    ok = hmac.compare_digest(stored.encode(), (password or "").encode())
    return role if (ok and role) else None


def lockout_remaining(failed: int, last_fail_ts: float, now: float | None = None) -> int:
    """Seconds left on the lock, 0 if not locked."""
    now = time.time() if now is None else now
    if failed >= MAX_ATTEMPTS:
        left = LOCK_SECONDS - (now - last_fail_ts)
        return max(0, int(left) + (1 if left > 0 else 0))
    return 0