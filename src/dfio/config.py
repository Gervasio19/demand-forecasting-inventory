"""Project configuration: load ``configs/*.yaml`` and resolve paths.

All paths in the YAML file are relative to the repository root. They are resolved
to absolute paths here so the rest of the code never depends on the current
working directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from dfio.inventory.costs import CostParams

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_CONFIG: Path = REPO_ROOT / "configs" / "data.yaml"
DEFAULT_SEGMENT_CONFIG: Path = REPO_ROOT / "configs" / "segment.yaml"


@dataclass(frozen=True)
class DataConfig:
    """Resolved data configuration for Phase 1."""

    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    calendar_path: Path
    sell_prices_path: Path
    sales_path: Path
    store_id: str
    categories: tuple[str, ...]
    n_series: int
    n_days: int
    first_date: pd.Timestamp
    last_date: pd.Timestamp
    sales_long_path: Path
    validation_report_path: Path
    known_ahead_path: Path | None = None  # calendar and prices without sales; None = the sales table carries them
    known_days: int | None = None  # days in that table
    labels_until: int | None = None  # another store: labels and closures from sales up to this day only (D243, D248)

    @property
    def raw_files(self) -> dict[str, Path]:
        """Raw input files by logical name."""
        return {
            "calendar": self.calendar_path,
            "sell_prices": self.sell_prices_path,
            "sales": self.sales_path,
        }


def load_data_config(path: Path | str | None = None, root: Path | str | None = None) -> DataConfig:
    """Load the data config and resolve its relative paths against ``root``.

    Args:
        path: YAML file to read. Defaults to ``configs/data.yaml`` in the repo.
        root: Directory that relative paths are resolved against. Defaults to the
            repository root (tests point this at a temporary directory).
    """
    path = Path(path) if path is not None else DEFAULT_DATA_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    paths = raw["paths"]
    files = raw["raw_files"]
    raw_dir = root / paths["raw_dir"]
    interim_dir = root / paths["interim_dir"]
    expected = raw["expected"]

    return DataConfig(
        raw_dir=raw_dir,
        interim_dir=interim_dir,
        processed_dir=root / paths["processed_dir"],
        calendar_path=raw_dir / files["calendar"],
        sell_prices_path=raw_dir / files["sell_prices"],
        sales_path=raw_dir / files["sales"],
        store_id=str(raw["subset"]["store_id"]),
        categories=tuple(raw["subset"]["categories"]),
        n_series=int(expected["n_series"]),
        n_days=int(expected["n_days"]),
        first_date=pd.Timestamp(expected["first_date"]),
        last_date=pd.Timestamp(expected["last_date"]),
        sales_long_path=interim_dir / raw["outputs"]["sales_long"],
        validation_report_path=root / raw["outputs"]["validation_report"],
    )


@dataclass(frozen=True)
class SegmentConfig:
    """Resolved Phase 2 configuration (segmentation, stockout flags, EDA)."""

    item_segments_path: Path
    stockout_runs_path: Path
    closure_days_path: Path
    figures_dir: Path
    closure_max_ratio: float
    adi_cutoff: float
    cv2_cutoff: float
    ddof: int
    daily_min_nonzero: int
    daily_min_window: int
    weekly_min_nonzero: int
    weekly_min_window: int
    stockout_alpha: float
    stockout_lookback_days: int
    stockout_min_history_days: int
    max_stockout_days: int
    sensitivity_alphas: tuple[float, ...]
    abc_window_weeks: int
    abc_cuts: tuple[float, float]
    hac_maxlags: int
    pre_event_days: int


def load_segment_config(path: Path | str | None = None, root: Path | str | None = None) -> SegmentConfig:
    """Load ``configs/segment.yaml``; relative paths resolve against ``root`` (default: repo root)."""
    path = Path(path) if path is not None else DEFAULT_SEGMENT_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    out, sbc, so = raw["outputs"], raw["sbc"], raw["stockouts"]
    return SegmentConfig(
        item_segments_path=root / out["item_segments"],
        stockout_runs_path=root / out["stockout_runs"],
        closure_days_path=root / out["closure_days"],
        figures_dir=root / out["figures_dir"],
        closure_max_ratio=float(raw["closures"]["max_ratio_to_median"]),
        adi_cutoff=float(sbc["adi_cutoff"]),
        cv2_cutoff=float(sbc["cv2_cutoff"]),
        ddof=int(sbc["ddof"]),
        daily_min_nonzero=int(sbc["daily"]["min_nonzero"]),
        daily_min_window=int(sbc["daily"]["min_window"]),
        weekly_min_nonzero=int(sbc["weekly"]["min_nonzero"]),
        weekly_min_window=int(sbc["weekly"]["min_window"]),
        stockout_alpha=float(so["alpha"]),
        stockout_lookback_days=int(so["lookback_days"]),
        stockout_min_history_days=int(so["min_history_days"]),
        max_stockout_days=int(so["max_stockout_days"]),
        sensitivity_alphas=tuple(float(a) for a in so["sensitivity_alphas"]),
        abc_window_weeks=int(raw["abc"]["window_weeks"]),
        abc_cuts=tuple(float(c) for c in raw["abc"]["cuts"]),
        hac_maxlags=int(raw["uplift"]["hac_maxlags"]),
        pre_event_days=int(raw["uplift"]["pre_event_days"]),
    )


DEFAULT_BACKTEST_CONFIG: Path = REPO_ROOT / "configs" / "backtest.yaml"


def parse_day(label: str | int) -> int:
    """M5 day key ``d_123`` (or a plain int) -> 1-based day number."""
    if isinstance(label, int):
        return label
    if not isinstance(label, str) or not label.startswith("d_") or not label[2:].isdigit():
        raise ValueError(f"not an M5 day key: {label!r}")
    return int(label[2:])


@dataclass(frozen=True)
class WindowSpec:
    """Aggregate evaluation window: consecutive blocks of ``length`` days from origin + 1."""

    name: str
    length: int


@dataclass(frozen=True)
class ScenarioSpec:
    """Evaluation scenario: which forecasts (fit mask) and which extra exclusions."""

    name: str
    fit_mask: str
    exclude: tuple[str, ...]


@dataclass(frozen=True)
class BacktestConfig:
    """Resolved Phase 3 configuration (rolling-origin backtest)."""

    output_dir: Path
    first_origin: int  # 1-based M5 day numbers
    last_origin: int
    step_days: int
    horizon: int
    window: str
    holdout_start: int
    holdout_end: int
    quantiles: tuple[float, ...]
    windows: tuple[WindowSpec, ...]
    fit_masks: tuple[str, ...]
    primary_scenario: str
    scenarios: tuple[ScenarioSpec, ...]
    dispersion_window: int
    dispersion_clip: tuple[float, float]
    window_head: str
    window_params: dict
    default_models: tuple[str, ...]
    model_params: dict
    sensitivity_models: dict
    optional_models: tuple[str, ...]
    comparison_models: dict
    slices: tuple[str, ...]
    headline_levels: tuple[float, ...]


FIT_MASKS = ("base", "causal")
EXCLUSION_FLAGS = ("dormant_at_origin", "dormant_retro", "stockout_retro")


def load_backtest_config(path: Path | str | None = None, root: Path | str | None = None) -> BacktestConfig:
    """Load ``configs/backtest.yaml``; relative paths resolve against ``root`` (default: repo root)."""
    path = Path(path) if path is not None else DEFAULT_BACKTEST_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    sch, mask, dist, models = raw["schedule"], raw["masking"], raw["distribution"], raw["models"]

    quantiles = tuple(float(q) for q in raw["quantiles"])
    if list(quantiles) != sorted(set(quantiles)) or not all(0 < q < 1 for q in quantiles):
        raise ValueError(f"quantiles must be strictly increasing in (0, 1): {quantiles}")
    fit_masks = tuple(mask["fit_masks"])
    if not set(fit_masks) <= set(FIT_MASKS):
        raise ValueError(f"unknown fit mask in {fit_masks}; allowed {FIT_MASKS}")
    scenarios = tuple(
        ScenarioSpec(name, str(s["fit_mask"]), tuple(s.get("exclude", []))) for name, s in mask["scenarios"].items()
    )
    for s in scenarios:
        if s.fit_mask not in fit_masks or not set(s.exclude) <= set(EXCLUSION_FLAGS):
            raise ValueError(f"scenario {s.name}: invalid fit mask or exclusion {s}")
    if mask["primary"] not in {s.name for s in scenarios}:
        raise ValueError(f"primary scenario {mask['primary']!r} is not defined")
    windows = tuple(WindowSpec(str(w["name"]), int(w["length"])) for w in raw["windows"])
    horizon = int(sch["horizon"])
    for w in windows:
        if horizon % w.length:
            raise ValueError(f"window {w.name}: horizon {horizon} is not a multiple of {w.length}")

    return BacktestConfig(
        output_dir=root / raw["outputs"]["dir"],
        first_origin=parse_day(sch["first_origin"]),
        last_origin=parse_day(sch["last_origin"]),
        step_days=int(sch["step_days"]),
        horizon=horizon,
        window=str(sch["window"]),
        holdout_start=parse_day(raw["holdout"]["start"]),
        holdout_end=parse_day(raw["holdout"]["end"]),
        quantiles=quantiles,
        windows=windows,
        fit_masks=fit_masks,
        primary_scenario=str(mask["primary"]),
        scenarios=scenarios,
        dispersion_window=int(dist["dispersion_window"]),
        dispersion_clip=(float(dist["dispersion_clip"][0]), float(dist["dispersion_clip"][1])),
        window_head=str(dist.get("window_head", "nb1")),
        window_params=dict(dist.get("window_dispersion") or {}),
        default_models=tuple(models["default"]),
        model_params=dict(models.get("params", {})),
        sensitivity_models=dict(models.get("sensitivity", {})),
        optional_models=tuple(models.get("optional", [])),
        comparison_models=dict(models.get("comparison", {})),
        slices=tuple(raw["slices"]),
        headline_levels=tuple(float(q) for q in raw["headline_levels"]),
    )


DEFAULT_SIMULATION_CONFIG: Path = REPO_ROOT / "configs" / "simulation.yaml"


@dataclass(frozen=True)
class SimulationConfig:
    """Resolved Phase 4 configuration (policy, simulation and KPI settings, D76–D87)."""

    output_dir: Path
    first_review: int  # 1-based M5 day numbers; the order is placed on the next morning
    last_review: int
    review_period: int
    lead_time: int
    headline_level: float
    levels: tuple[float, ...]
    curve_only_levels: tuple[float, ...]
    drivers: tuple[str, ...]
    reference: str
    fit_mask: str
    n_jobs: int
    warmup_weeks: int
    warmup_sensitivity_weeks: int
    slices: tuple[str, ...]
    bootstrap_resamples: int
    bootstrap_seed: int
    bootstrap_confidence: float

    def __post_init__(self) -> None:
        if self.review_period < 1 or self.lead_time < 1:
            raise ValueError("review_period and lead_time must be >= 1 day")
        if self.last_review < self.first_review or (self.last_review - self.first_review) % self.review_period:
            raise ValueError("last_review - first_review must be a non-negative multiple of review_period")
        if not all(0 < q < 1 for q in self.all_levels) or len(set(self.all_levels)) != len(self.all_levels):
            raise ValueError(f"levels must be distinct and in (0, 1): {self.all_levels}")
        if self.headline_level not in self.levels:
            raise ValueError("headline_level must be one of levels")
        if self.reference not in self.drivers:
            raise ValueError("the reference driver must be one of the drivers")

    @property
    def all_levels(self) -> tuple[float, ...]:
        return tuple(sorted(self.levels + self.curve_only_levels))

    @property
    def protection(self) -> int:
        """Protection interval R + L in days."""
        return self.review_period + self.lead_time

    @property
    def reviews(self) -> tuple[int, ...]:
        return tuple(range(self.first_review, self.last_review + 1, self.review_period))

    @property
    def last_day(self) -> int:
        """Last simulated day (1-based)."""
        return self.last_review + self.protection


def load_simulation_config(path: Path | str | None = None, root: Path | str | None = None) -> SimulationConfig:
    """Load ``configs/simulation.yaml``; relative paths resolve against ``root`` (default: repo root)."""
    path = Path(path) if path is not None else DEFAULT_SIMULATION_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    sch, pol, fc, kpi, bs = raw["schedule"], raw["policy"], raw["forecast"], raw["kpis"], raw["bootstrap"]
    return SimulationConfig(
        output_dir=root / raw["outputs"]["dir"],
        first_review=parse_day(sch["first_review"]),
        last_review=parse_day(sch["last_review"]),
        review_period=int(pol["review_period"]),
        lead_time=int(pol["lead_time"]),
        headline_level=float(pol["headline_level"]),
        levels=tuple(float(q) for q in pol["levels"]),
        curve_only_levels=tuple(float(q) for q in pol.get("curve_only_levels", [])),
        drivers=tuple(fc["drivers"]),
        reference=str(fc["reference"]),
        fit_mask=str(fc["fit_mask"]),
        n_jobs=int(fc["n_jobs"]),
        warmup_weeks=int(kpi["warmup_weeks"]),
        warmup_sensitivity_weeks=int(kpi["warmup_sensitivity_weeks"]),
        slices=tuple(kpi["slices"]),
        bootstrap_resamples=int(bs["resamples"]),
        bootstrap_seed=int(bs["seed"]),
        bootstrap_confidence=float(bs["confidence"]),
    )


DEFAULT_LGBM_CONFIG: Path = REPO_ROOT / "configs" / "lgbm.yaml"


@dataclass(frozen=True)
class FrozenParams:
    """Hyperparameters selected on the tuning period (D103)."""

    params: dict  # LightGBM parameters
    rounds: tuple[int, int]  # boosting rounds of bucket 1 and bucket 2
    item_id: bool  # item_id used as a categorical feature


@dataclass(frozen=True)
class LgbmConfig:
    """Resolved Phase 5 configuration (D95–D109)."""

    anchor: int
    step_days: int
    train_weeks: int
    train_seed: int
    pseudo_days: int
    base_params: dict
    processes: int
    cache_dir: Path
    tuning_folds: tuple[int, ...]
    screen_folds: tuple[int, ...]
    n_configs: int
    n_finalists: int
    round_grid: tuple[int, ...]
    tuning_seed: int
    space: dict
    tuning_report: Path
    rehearsal_origins: tuple[int, ...]
    rehearsal_max_shortfall: float
    frozen: FrozenParams | None
    dormant_head: str = "base"  # window quantiles of dormant items: "base" (D102) or "hurdle" (D117), chosen by D119

    def cutoff(self, day: int) -> int:
        """Latest training cutoff ≤ ``day`` on the grid anchor + k · step (k may be negative)."""
        if (day - self.anchor) % 7:
            raise ValueError(f"d_{day} is not on the weekday of the cutoff grid (anchor d_{self.anchor})")
        return self.anchor + (day - self.anchor) // self.step_days * self.step_days


def load_lgbm_config(path: Path | str | None = None, root: Path | str | None = None) -> LgbmConfig:
    """Load ``configs/lgbm.yaml``; relative paths resolve against ``root`` (default: repo root)."""
    path = Path(path) if path is not None else DEFAULT_LGBM_CONFIG
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    tune, reh, frozen = raw["tuning"], raw["rehearsal"], raw.get("frozen")
    cfg = LgbmConfig(
        anchor=parse_day(raw["cutoffs"]["anchor"]),
        step_days=int(raw["cutoffs"]["step_days"]),
        train_weeks=int(raw["training"]["weeks"]),
        train_seed=int(raw["training"]["seed"]),
        pseudo_days=int(raw["residuals"]["pseudo_days"]),
        base_params=dict(raw["lightgbm"]),
        processes=int(raw["processes"]),
        cache_dir=root / raw["cache"]["dir"],
        tuning_folds=tuple(parse_day(d) for d in tune["folds"]),
        screen_folds=tuple(parse_day(d) for d in tune["screen_folds"]),
        n_configs=int(tune["n_configs"]),
        n_finalists=int(tune["n_finalists"]),
        round_grid=tuple(int(r) for r in tune["rounds"]),
        tuning_seed=int(tune["seed"]),
        space={k: list(v) for k, v in tune["space"].items()},
        tuning_report=root / tune["report"],
        rehearsal_origins=tuple(parse_day(d) for d in reh["origins"]),
        rehearsal_max_shortfall=float(reh["max_shortfall"]),
        frozen=None
        if frozen is None
        else FrozenParams(dict(frozen["params"]), tuple(int(r) for r in frozen["rounds"]), bool(frozen["item_id"])),
        dormant_head=str(raw.get("dormant_head", "base")),
    )
    if cfg.dormant_head not in ("base", "hurdle"):
        raise ValueError(f"dormant_head must be 'base' or 'hurdle', not {cfg.dormant_head!r}")
    if cfg.step_days % 7:
        raise ValueError("cutoffs must be whole weeks apart")
    if max(cfg.tuning_folds) + 28 > cfg.anchor or max(cfg.rehearsal_origins) + 28 > cfg.anchor:
        raise ValueError("tuning folds and rehearsal origins must end on or before the first backtest origin (D103)")
    if not set(cfg.screen_folds) <= set(cfg.tuning_folds):
        raise ValueError("screen_folds must be tuning folds")
    return cfg


DEFAULT_COST_CONFIG: Path = REPO_ROOT / "configs" / "costs.yaml"
DEFAULT_POLICY_CONFIG: Path = REPO_ROOT / "configs" / "policy.yaml"


@dataclass(frozen=True)
class CostConfig:
    """Hypothetical costs and their scenarios (D127, D133, D135, D141). All values are [H]."""

    base: CostParams
    sensitivity: tuple[str, ...]
    relative_change: float
    order_lines: tuple[float, ...]
    write_off_days: int
    write_off_shares: tuple[float, ...]

    @property
    def scenarios(self) -> dict[str, CostParams]:
        """The one-at-a-time scenarios of P2: ``margin-50%`` ... ``goodwill+50%``."""
        c = self.relative_change
        return {f"{p}{sign:+.0%}": self.base.scaled(p, 1 + sign) for p in self.sensitivity for sign in (-c, c)}


@dataclass(frozen=True)
class PolicyConfig:
    """Phase 6 policies (D128-D139)."""

    policy_dir: Path
    simulation_dir: Path
    regression_dir: Path
    primary: str
    reference: str
    uniform_tau: float
    tau_clip: tuple[float, float]
    fill_target: float
    fill_class: str
    max_change: float
    min_units: int
    coverage_levels: tuple[float, ...]
    coverage_flagged: tuple[float, ...]
    max_exceedance_ratio: float

    def __post_init__(self) -> None:
        if not 0 < self.tau_clip[0] <= self.tau_clip[1] < 1:
            raise ValueError(f"tau_clip must be increasing and inside (0, 1): {self.tau_clip}")
        if not 0 < self.fill_target < 1 or not 0 < self.uniform_tau < 1:
            raise ValueError("fill rate and tau targets must be in (0, 1)")
        if self.max_change < 0 or self.min_units < 1:
            raise ValueError("smoothing needs max_change >= 0 and min_units >= 1")


def load_cost_config(path: Path | str | None = None) -> CostConfig:
    with Path(path or DEFAULT_COST_CONFIG).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    sens, wo = raw["sensitivity"], raw["write_off"]
    return CostConfig(
        base=CostParams(**{k: float(v) for k, v in raw["base"].items()}),
        sensitivity=tuple(sens["parameters"]),
        relative_change=float(sens["relative_change"]),
        order_lines=tuple(float(k) for k in sens["order_line"]),
        write_off_days=int(wo["age_days"]),
        write_off_shares=tuple(float(w) for w in wo["shares"]),
    )


def load_policy_config(path: Path | str | None = None, root: Path | str | None = None) -> PolicyConfig:
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with Path(path or DEFAULT_POLICY_CONFIG).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    fill, smooth, tail = raw["fill_rate"], raw["smoothing"], raw["tail_coverage"]
    return PolicyConfig(
        policy_dir=root / raw["outputs"]["policy_dir"],
        simulation_dir=root / raw["outputs"]["simulation_dir"],
        regression_dir=root / raw["outputs"]["regression_dir"],
        primary=str(raw["drivers"]["primary"]),
        reference=str(raw["drivers"]["reference"]),
        uniform_tau=float(raw["uniform_tau"]),
        tau_clip=tuple(float(t) for t in raw["tau_clip"]),
        fill_target=float(fill["target"]),
        fill_class=str(fill["demand_class"]),
        max_change=float(smooth["max_change"]),
        min_units=int(smooth["min_units"]),
        coverage_levels=tuple(float(t) for t in tail["levels"]),
        coverage_flagged=tuple(float(t) for t in tail["flagged"]),
        max_exceedance_ratio=float(tail["max_exceedance_ratio"]),
    )


DEFAULT_STRESS_CONFIG: Path = REPO_ROOT / "configs" / "stress.yaml"
DEFAULT_ALLOCATION_CONFIG: Path = REPO_ROOT / "configs" / "allocation.yaml"


@dataclass(frozen=True)
class StressConfig:
    """Phase 7 scenarios (D157-D175). All scenario values are [H]."""

    output_dir: Path
    driver: str
    policies: tuple[str, ...]
    planners: tuple[str, ...]
    lead_days: tuple[int, ...]
    lead_probs: tuple[float, ...]
    n_seeds: int
    lead_seed: int
    department_sensitivity: bool
    shock_first: int  # 1-based M5 day numbers, inclusive
    shock_last: int
    shock_share: float
    shock_seed: int
    scenarios: dict[str, int]  # name -> sign of the shock
    windows: tuple[int, ...]
    known_until: int  # last day whose calendar and prices may be read
    write_off_shares: tuple[float, ...]
    criteria: dict[str, tuple[str, str]]  # name -> (A, B): cost of A minus cost of B
    resamples: int
    seed: int
    confidence: float
    worst_share: float
    coverage_levels: tuple[float, ...]
    n_jobs: int

    def __post_init__(self) -> None:
        if len(self.lead_days) != len(self.lead_probs) or abs(sum(self.lead_probs) - 1) > 1e-9 or min(self.lead_probs) < 0:
            raise ValueError("lead-time probabilities must be non-negative, one per lead time, and add up to 1")
        if list(self.lead_days) != sorted(set(self.lead_days)) or self.lead_days[0] < 1:
            raise ValueError("lead times must be positive and increasing")
        if len(self.windows) != len(self.lead_days):
            raise ValueError("every lead time needs its demand window")
        if self.shock_last < self.shock_first or not 0 <= self.shock_share <= 1:
            raise ValueError("invalid demand shock")
        if not set(self.scenarios.values()) <= {-1, 0, 1} or list(self.scenarios.values()).count(0) != 1:
            raise ValueError("scenarios need signs in {-1, 0, 1} and exactly one without a shock")
        if not {p for pair in self.criteria.values() for p in pair} <= set(self.policies):
            raise ValueError("a criterion names an unknown policy")

    @property
    def base_scenario(self) -> str:
        return next(name for name, sign in self.scenarios.items() if sign == 0)

    @property
    def n_worst(self) -> int:
        return max(1, round(self.worst_share * self.n_seeds))


def load_stress_config(path: Path | str | None = None, root: Path | str | None = None) -> StressConfig:
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with Path(path or DEFAULT_STRESS_CONFIG).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    lead, dem, bs = raw["lead_time"], raw["demand"], raw["bootstrap"]
    return StressConfig(
        output_dir=root / raw["outputs"]["dir"],
        driver=str(raw["driver"]),
        policies=tuple(raw["policies"]),
        planners=tuple(raw["planners"]),
        lead_days=tuple(int(x) for x in lead["days"]),
        lead_probs=tuple(float(x) for x in lead["probabilities"]),
        n_seeds=int(lead["seeds"]),
        lead_seed=int(lead["base_seed"]),
        department_sensitivity=bool(lead["department_sensitivity"]),
        shock_first=parse_day(dem["first_day"]),
        shock_last=parse_day(dem["last_day"]),
        shock_share=float(dem["share"]),
        shock_seed=int(dem["seed"]),
        scenarios={str(k): int(v) for k, v in dem["scenarios"].items()},
        windows=tuple(int(w) for w in raw["forecast"]["windows"]),
        known_until=parse_day(raw["forecast"]["known_until"]),
        write_off_shares=tuple(float(w) for w in raw["write_off_shares"]),
        criteria={str(k): (str(v[0]), str(v[1])) for k, v in raw["criteria"].items()},
        resamples=int(bs["resamples"]),
        seed=int(bs["seed"]),
        confidence=float(bs["confidence"]),
        worst_share=float(raw["worst_share"]),
        coverage_levels=tuple(float(t) for t in raw["coverage_levels"]),
        n_jobs=int(raw["n_jobs"]),
    )


@dataclass(frozen=True)
class AllocationConfig:
    """Phase 8: methods under a stock budget (D193-D205). Budgets and floors are [H]."""

    output_dir: Path
    regression_dir: Path
    budget_levels: tuple[float, ...]
    methods: tuple[str, ...]
    unconstrained: tuple[str, ...]
    long_windows: tuple[int, ...]
    short_windows: tuple[int, ...]
    min_fill: float
    abc_until: int  # last day used for the causal labels
    criterion: str
    criterion_policies: tuple[str, str]  # (A, B): cost of A minus cost of B
    practical_threshold: float
    zero_stock_min_demand: float
    n_jobs: int

    def __post_init__(self) -> None:
        if not self.budget_levels or not all(0 < b < 1 for b in self.budget_levels) or list(self.budget_levels) != sorted(set(self.budget_levels)):
            raise ValueError("budget levels must be increasing shares in (0, 1)")
        if len(self.long_windows) != len(self.short_windows) or any(a <= b for a, b in zip(self.long_windows, self.short_windows)):
            raise ValueError("every lead time needs a long and a shorter window")
        if not 0 < self.min_fill < 1:
            raise ValueError("the minimum fill rate must lie in (0, 1)")
        if not {*self.unconstrained, *self.criterion_policies} <= set(self.methods):
            raise ValueError("an unknown method is named")

    @property
    def windows(self) -> tuple[int, ...]:
        return tuple(sorted({*self.long_windows, *self.short_windows}))


def load_allocation_config(path: Path | str | None = None, root: Path | str | None = None) -> AllocationConfig:
    root = Path(root).resolve() if root is not None else REPO_ROOT
    with Path(path or DEFAULT_ALLOCATION_CONFIG).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return AllocationConfig(
        output_dir=root / raw["outputs"]["dir"],
        regression_dir=root / raw["outputs"]["regression_dir"],
        budget_levels=tuple(float(b) for b in raw["budget_levels"]),
        methods=tuple(str(m) for m in raw["methods"]),
        unconstrained=tuple(str(m) for m in raw["unconstrained"]),
        long_windows=tuple(int(w) for w in raw["windows"]["long"]),
        short_windows=tuple(int(w) for w in raw["windows"]["short"]),
        min_fill=float(raw["min_fill"]),
        abc_until=parse_day(raw["abc_labels_until"]),
        criterion=str(raw["criterion"]["name"]),
        criterion_policies=tuple(str(p) for p in raw["criterion"]["policies"]),
        practical_threshold=float(raw["practical_threshold"]),
        zero_stock_min_demand=float(raw["zero_stock_min_demand"]),
        n_jobs=int(raw["jobs"]),
    )
