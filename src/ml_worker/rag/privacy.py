from enum import StrEnum


class DatabaseClass(StrEnum):
    DEMO = "demo"
    REAL = "real"


class BillingTier(StrEnum):
    FREE = "free"
    PAID = "paid"


FREE_TIER_ON_REAL_DATABASE = "AI free tier must not be used on the real ledger"


def llm_privacy_block_reason(
    database_class: DatabaseClass, billing_tier: BillingTier
) -> str | None:
    match (database_class, billing_tier):
        case (DatabaseClass.REAL, BillingTier.FREE):
            return FREE_TIER_ON_REAL_DATABASE
        case (DatabaseClass.DEMO, BillingTier.FREE):
            return None
        case (DatabaseClass.DEMO, BillingTier.PAID):
            return None
        case (DatabaseClass.REAL, BillingTier.PAID):
            return None
    raise ValueError("unknown database class or billing tier")
