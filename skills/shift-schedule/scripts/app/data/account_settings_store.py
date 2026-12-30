"""Load-or-create helper for the account-level AccountSettings row."""
from __future__ import annotations


from sqlalchemy.orm import Session

from data.models import AccountSettings


def get_account_settings(db: Session, account_id: str) -> AccountSettings | None:
    return (
        db.query(AccountSettings)
        .filter(AccountSettings.account_id == account_id)
        .first()
    )
