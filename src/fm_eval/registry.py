import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import IntEnum, StrEnum

from fm_eval import FmEvalError

MODEL_NAME_PATTERN = re.compile(r"^[a-z0-9_]{2,48}$")
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
ALLOWED_LICENSES = frozenset({"MIT", "Apache-2.0"})
CONTAMINATION_MARGIN = timedelta(days=30)
KRONOS_CODE_REPOSITORY = "shiyu-coder/Kronos"
KRONOS_CODE_REVISION = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
TTM_REVISION = "d6a79570cac0f33d526601cd3a0fc7c80a8f9a2f"
CHRONOS3_TINY_REVISION = "54f1ce6f9b179e4d276c025ba91ccb17c93df235"
CHRONOS3_MINI_REVISION = "beab35ff4ac40b6a0c1c814cc2911c87af64cc2f"
CHRONOS3_CUTOFF = date(2025, 1, 15)
KRONOS_CUTOFF = date(2024, 6, 30)
TTM_CUTOFF = date(2024, 12, 31)


class Pathway(StrEnum):
    LOG_RV = "log_rv"
    ENSEMBLE = "ensemble"
    RETURN_QUANTILES = "return_quantiles"
    OHLCV_PATHS = "ohlcv_paths"


class Tier(IntEnum):
    ONE = 1
    TWO = 2


class AdapterKind(StrEnum):
    TTM_R2 = "ttm_r2"
    CHRONOS3 = "chronos3"
    KRONOS = "kronos"
    TOTO2 = "toto2"
    CHRONOS2 = "chronos2"
    TIMESFM25 = "timesfm25"
    COMPOSITE = "composite"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    pathway: Pathway
    tier: Tier
    adapter: AdapterKind
    hf_repository: str
    hf_revision: str
    weights_license: str
    code_license: str
    cutoff_date: date | None
    context_length: int
    batch_size: int
    max_minutes: int
    tokenizer_repository: str | None = None
    tokenizer_revision: str | None = None
    code_repository: str | None = None
    code_revision: str | None = None
    covariates: bool = False
    quantile_diagnostic: bool = False
    components: tuple[str, ...] = ()
    parked: bool = False
    extra_revisions: tuple[str, ...] = field(default=())

    def revisions(self) -> tuple[str, ...]:
        values = [self.hf_revision]
        if self.tokenizer_revision is not None:
            values.append(self.tokenizer_revision)
        if self.code_revision is not None:
            values.append(self.code_revision)
        return tuple(values) + self.extra_revisions


MODEL_REGISTRY: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec(
            name="ttm_r2_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.ONE,
            adapter=AdapterKind.TTM_R2,
            hf_repository="ibm-granite/granite-timeseries-ttm-r2",
            hf_revision=TTM_REVISION,
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=TTM_CUTOFF,
            context_length=512,
            batch_size=64,
            max_minutes=15,
        ),
        ModelSpec(
            name="chronos3_tiny_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.ONE,
            adapter=AdapterKind.CHRONOS3,
            hf_repository="amazon/chronos-3-tiny",
            hf_revision=CHRONOS3_TINY_REVISION,
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=CHRONOS3_CUTOFF,
            context_length=512,
            batch_size=16,
            max_minutes=45,
        ),
        ModelSpec(
            name="chronos3_mini_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.ONE,
            adapter=AdapterKind.CHRONOS3,
            hf_repository="amazon/chronos-3-mini",
            hf_revision=CHRONOS3_MINI_REVISION,
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=CHRONOS3_CUTOFF,
            context_length=512,
            batch_size=16,
            max_minutes=60,
            quantile_diagnostic=True,
        ),
        ModelSpec(
            name="ens_har_ttm_r2",
            pathway=Pathway.ENSEMBLE,
            tier=Tier.ONE,
            adapter=AdapterKind.COMPOSITE,
            hf_repository="ibm-granite/granite-timeseries-ttm-r2",
            hf_revision=TTM_REVISION,
            weights_license="Apache-2.0",
            code_license="MIT",
            cutoff_date=TTM_CUTOFF,
            context_length=512,
            batch_size=64,
            max_minutes=15,
            components=("har_rv", "ttm_r2_zs"),
        ),
        ModelSpec(
            name="chronos3_mini_ret_zs",
            pathway=Pathway.RETURN_QUANTILES,
            tier=Tier.ONE,
            adapter=AdapterKind.CHRONOS3,
            hf_repository="amazon/chronos-3-mini",
            hf_revision=CHRONOS3_MINI_REVISION,
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=CHRONOS3_CUTOFF,
            context_length=512,
            batch_size=16,
            max_minutes=45,
        ),
        ModelSpec(
            name="kronos_small_zs",
            pathway=Pathway.OHLCV_PATHS,
            tier=Tier.ONE,
            adapter=AdapterKind.KRONOS,
            hf_repository="NeoQuasar/Kronos-small",
            hf_revision="901c26c1332695a2a8f243eb2f37243a37bea320",
            weights_license="MIT",
            code_license="MIT",
            cutoff_date=KRONOS_CUTOFF,
            context_length=512,
            batch_size=10,
            max_minutes=90,
            tokenizer_repository="NeoQuasar/Kronos-Tokenizer-base",
            tokenizer_revision="0e0117387f39004a9016484a186a908917e22426",
            code_repository=KRONOS_CODE_REPOSITORY,
            code_revision=KRONOS_CODE_REVISION,
        ),
        ModelSpec(
            name="kronos_mini_zs",
            pathway=Pathway.OHLCV_PATHS,
            tier=Tier.ONE,
            adapter=AdapterKind.KRONOS,
            hf_repository="NeoQuasar/Kronos-mini",
            hf_revision="f4e68697d9d5aed55cef5c96aabc3376bcad9f81",
            weights_license="MIT",
            code_license="MIT",
            cutoff_date=KRONOS_CUTOFF,
            context_length=2048,
            batch_size=10,
            max_minutes=90,
            tokenizer_repository="NeoQuasar/Kronos-Tokenizer-2k",
            tokenizer_revision="26966d0035065a0cae0ebad7af8ece35bc1fb51c",
            code_repository=KRONOS_CODE_REPOSITORY,
            code_revision=KRONOS_CODE_REVISION,
        ),
        ModelSpec(
            name="toto2_22m_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.TWO,
            adapter=AdapterKind.TOTO2,
            hf_repository="Datadog/Toto-2.0-22M",
            hf_revision="685e4ae3e2be8d8998025e53dd98e7fdcb296a89",
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=None,
            context_length=512,
            batch_size=16,
            max_minutes=45,
        ),
        ModelSpec(
            name="chronos3_mini_cov_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.TWO,
            adapter=AdapterKind.CHRONOS3,
            hf_repository="amazon/chronos-3-mini",
            hf_revision=CHRONOS3_MINI_REVISION,
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=CHRONOS3_CUTOFF,
            context_length=512,
            batch_size=16,
            max_minutes=60,
            covariates=True,
        ),
        ModelSpec(
            name="chronos2_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.TWO,
            adapter=AdapterKind.CHRONOS2,
            hf_repository="amazon/chronos-2",
            hf_revision="915ec4364a8c2ad819c5cbfaf17fb092943969b0",
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=date(2025, 9, 30),
            context_length=512,
            batch_size=8,
            max_minutes=90,
            parked=True,
        ),
        ModelSpec(
            name="timesfm25_zs",
            pathway=Pathway.LOG_RV,
            tier=Tier.TWO,
            adapter=AdapterKind.TIMESFM25,
            hf_repository="google/timesfm-2.5-200m-pytorch",
            hf_revision="1d952420fba87f3c6dee4f240de0f1a0fbc790e3",
            weights_license="Apache-2.0",
            code_license="Apache-2.0",
            cutoff_date=date(2025, 9, 30),
            context_length=512,
            batch_size=8,
            max_minutes=90,
            parked=True,
        ),
    )
}

RUN_ORDER = (
    "ttm_r2_zs",
    "ens_har_ttm_r2",
    "chronos3_tiny_zs",
    "chronos3_mini_zs",
    "chronos3_mini_cov_zs",
    "chronos3_mini_ret_zs",
    "toto2_22m_zs",
    "kronos_mini_zs",
    "kronos_small_zs",
    "chronos2_zs",
    "timesfm25_zs",
)


def validate_spec(spec: ModelSpec) -> None:
    if not MODEL_NAME_PATTERN.fullmatch(spec.name):
        raise FmEvalError(f"model name is not valid: {spec.name!r}")
    for license_name in (spec.weights_license, spec.code_license):
        if license_name not in ALLOWED_LICENSES:
            raise FmEvalError(
                f"{spec.name}: license {license_name!r} is not permissive"
            )
    for revision in spec.revisions():
        if not isinstance(revision, str) or not REVISION_PATTERN.fullmatch(revision):
            raise FmEvalError(
                f"{spec.name}: revision {revision!r} is not a pinned commit"
            )
    if spec.context_length < 1 or spec.batch_size < 1 or spec.max_minutes < 1:
        raise FmEvalError(f"{spec.name}: budget values must be positive")
    if spec.pathway is Pathway.ENSEMBLE and len(spec.components) != 2:
        raise FmEvalError(f"{spec.name}: ensemble needs two components")


def license_gate(spec: ModelSpec) -> bool:
    return (
        spec.weights_license in ALLOWED_LICENSES
        and spec.code_license in ALLOWED_LICENSES
    )


def revision_gate(spec: ModelSpec) -> bool:
    return all(
        isinstance(revision, str) and REVISION_PATTERN.fullmatch(revision) is not None
        for revision in spec.revisions()
    )


def verify_post_cutoff(spec: ModelSpec, first_test_day: date) -> bool:
    if spec.cutoff_date is None:
        return True
    return first_test_day > spec.cutoff_date + CONTAMINATION_MARGIN


def select_models(tier: str, names: list[str] | None) -> list[ModelSpec]:
    if names:
        unknown = [name for name in names if name not in MODEL_REGISTRY]
        if unknown:
            raise FmEvalError(f"unknown models: {', '.join(unknown)}")
        chosen = [MODEL_REGISTRY[name] for name in RUN_ORDER if name in names]
    elif tier == "1":
        chosen = [
            MODEL_REGISTRY[name]
            for name in RUN_ORDER
            if MODEL_REGISTRY[name].tier is Tier.ONE and not MODEL_REGISTRY[name].parked
        ]
    elif tier == "all":
        chosen = [
            MODEL_REGISTRY[name]
            for name in RUN_ORDER
            if not MODEL_REGISTRY[name].parked
        ]
    else:
        raise FmEvalError(f"tier must be 1 or all, got {tier!r}")
    for spec in chosen:
        validate_spec(spec)
    return chosen
