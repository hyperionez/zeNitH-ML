from enum import StrEnum


class DatabaseClass(StrEnum):
    DEMO = "demo"
    REAL = "real"


class BillingTier(StrEnum):
    FREE = "free"
    PAID = "paid"


FREE_TIER_ON_REAL_DATABASE = "AI free tier must not be used on the real ledger"
FREE_TIER_ON_REAL_OPT_IN_WARNING = (
    "Gemini free tier on the real ledger: owner opt-in, "
    "Google may review and train on the text sent"
)


def llm_privacy_block_reason(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    *,
    allow_free_tier_on_real: bool = False,
) -> str | None:
    _require_privacy_inputs(database_class, billing_tier, allow_free_tier_on_real)
    match (database_class, billing_tier):
        case (DatabaseClass.REAL, BillingTier.FREE):
            if allow_free_tier_on_real:
                return None
            return FREE_TIER_ON_REAL_DATABASE
        case (DatabaseClass.DEMO, BillingTier.FREE):
            return None
        case (DatabaseClass.DEMO, BillingTier.PAID):
            return None
        case (DatabaseClass.REAL, BillingTier.PAID):
            return None
    raise ValueError("unknown database class or billing tier")


def free_tier_on_real_opted_in(
    database_class: DatabaseClass,
    billing_tier: BillingTier,
    *,
    allow_free_tier_on_real: bool,
) -> bool:
    _require_privacy_inputs(database_class, billing_tier, allow_free_tier_on_real)
    return (
        allow_free_tier_on_real
        and database_class is DatabaseClass.REAL
        and billing_tier is BillingTier.FREE
    )


def _require_privacy_inputs(
    database_class: object, billing_tier: object, allow_free_tier_on_real: object
) -> None:
    known = isinstance(database_class, DatabaseClass) and isinstance(
        billing_tier, BillingTier
    )
    if not known:
        raise ValueError("unknown database class or billing tier")
    if not isinstance(allow_free_tier_on_real, bool):
        raise TypeError("allow_free_tier_on_real must be a bool")
