"""Typed data models and exact arithmetic helpers for campaign evidence."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from typing import Literal

from pydantic import BaseModel, Field

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
SecondaryOperator = Literal["<=", ">="]
ObjectiveType = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]
SnapshotAuthority = Literal[
    "signed_reconciled",
    "final_reconciled",
    "standard",
    "open_review",
    "provisional_or_dashboard",
    "partial_window",
    "placeholder",
]


def usd_to_cents(value: str | int | float | Decimal) -> int:
    """Convert a USD amount to exact integer cents."""
    dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    return int((dec * Decimal(100)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def cents_to_decimal(cents: int) -> Decimal:
    """Convert integer cents to exact Decimal USD."""
    return (Decimal(cents) / Decimal(100)).quantize(Decimal("0.01"))


def round_display_decimal(value: Decimal, places: int = 2) -> float:
    """Round a Decimal for JSON display (ROUND_HALF_EVEN) without mutating exact state."""
    q = Decimal(10) ** -places
    return float(value.quantize(q, rounding=ROUND_HALF_EVEN))


class CampaignBrief(BaseModel):
    """Parsed campaign brief from dataset/campaign_briefs/*.md."""

    campaign_id: str
    brand: str
    title: str
    about: str
    primary_metric_desc: str
    qualifying_outcome_desc: str
    total_budget_usd: Decimal | None = None
    testing_allowance_usd: Decimal | None = None
    decision_deadline_desc: str = ""
    raw_markdown: str


class RequestRecord(BaseModel):
    """Normalized marketing request row."""

    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_cents: int
    budget_usd: Decimal
    objective: ObjectiveType
    success_event: str
    outcome_value_cents: int | None = None
    incentive_cost_cents: int = 0
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal


class ScopeRecord(BaseModel):
    """Placement and audience scope record with full delivery dimensions."""

    scope_id: str
    case_id: str | None = None
    country: str
    region: str | None = None
    audience: str
    platform: str
    channel: str
    device: str | None = None
    os: str | None = None
    language: str | None = None
    age_band: str | None = None
    eligible: int | None = None
    max_spend_cents: int | None = None
    is_peer_scope: bool = False

    @property
    def full_dimension_key(self) -> tuple[str | None, ...]:
        """Return full placement identity tuple (never keyed by region alone)."""
        return (
            self.country,
            self.region,
            self.audience,
            self.platform,
            self.channel,
            self.device,
            self.os,
            self.language,
            self.age_band,
        )

    def describe(self) -> str:
        """Human-readable description preserving all non-null delivery dimensions."""
        parts = [
            f"scope_id={self.scope_id}",
            f"country={self.country}",
            f"region={self.region or 'N/A'}",
            f"platform={self.platform}",
            f"channel={self.channel}",
            f"audience={self.audience}",
            f"device={self.device or 'N/A'}",
            f"os={self.os or 'N/A'}",
            f"language={self.language or 'N/A'}",
            f"age_band={self.age_band or 'N/A'}",
        ]
        return ", ".join(parts)


class AdRecord(BaseModel):
    """Creative catalog entry from ads.sqlite."""

    ad_id: str
    campaign_id: str
    ad_copy: str | None = None
    cta: str | None = None
    raw_media_path: str = ""
    media_paths: list[str] = Field(default_factory=list)
    ad_source: Literal["campaign", "peer"]
    brand: str


class DeliveryRecord(BaseModel):
    """Delivery segment report from delivery_report.sqlite."""

    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None = None
    video_starts: int | None = None
    spend_cents: int
    ad_id: str


class OutcomeReportRow(BaseModel):
    """Raw outcome or funnel snapshot row from outcome_reports.sqlite."""

    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None = None
    reported_on: str
    settles_on: str | None = None
    measurement_definition: str | None = None


class ClassifiedOutcomeSnapshot(BaseModel):
    """Outcome snapshot annotated with authority classification and cutoff status."""

    row: OutcomeReportRow
    authority: SnapshotAuthority
    authority_rank: int
    is_visible_at_cutoff: bool
    rejection_reason: str | None = None


class SecondaryReportRow(BaseModel):
    """Raw secondary metric snapshot row from secondary_reports.sqlite."""

    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None = None
    denominator: int
    window_days: int
    reported_on: str
    settles_on: str | None = None


class AdLimitRow(BaseModel):
    """Ad-specific spend or capacity limit row from ad_limits.sqlite."""

    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_cents: int | None = None
    remaining_capacity: int | None = None
    effective_on: str
    reported_on: str
    reason: str


class VideoSegmentRow(BaseModel):
    """Video playback segment engagement row from video_segment_metrics.sqlite."""

    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None = None
    reported_on: str


class AbTestRow(BaseModel):
    """Raw comparison arm-delivery membership row from ab_tests.sqlite."""

    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class RejectedRecord(BaseModel):
    """Provenance record for excluded, superseded, or post-cutoff data."""

    source_id: str
    record_type: str
    reason: str
    reported_on: str | None = None
    effective_on: str | None = None
    details: str | None = None


class ConstraintProvenance(BaseModel):
    """Provenance structure for every extracted operational or financial constraint."""

    source_id: str
    original_text: str
    normalized_value: str
    unit: str
    applicable_scope: str


class PrimaryMetricResult(BaseModel):
    """Reconstructed primary metric with provenance and state."""

    name: ObjectiveType
    value: Decimal | None = None
    unit: str
    status: MetricStatus
    spend_cents: int
    qualifying_outcomes: int | None = None
    source_id: str | None = None
    reported_on: str | None = None
    settles_on: str | None = None
    measurement_definition: str | None = None
    authority: SnapshotAuthority | None = None
    is_provisional: bool = False
    provenance_note: str = ""
    rejected_snapshots: list[RejectedRecord] = Field(default_factory=list)


class SecondaryMetricResult(BaseModel):
    """Reconstructed secondary guardrail metric with exact limit check."""

    name: str
    value: Decimal | None = None
    unit: str = "percent"
    status: MetricStatus
    operator: SecondaryOperator
    limit_pct: Decimal
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None
    window_days: int | None = None
    source_id: str | None = None
    reported_on: str | None = None
    settles_on: str | None = None
    provenance_note: str = ""
    rejected_snapshots: list[RejectedRecord] = Field(default_factory=list)


class ResolvedAdLimit(BaseModel):
    """Active limit at cutoff separated from visible future-effective revisions."""

    scope_id: str
    ad_id: str
    active_limit: AdLimitRow | None = None
    future_revisions: list[AdLimitRow] = Field(default_factory=list)
    rejected_limits: list[RejectedRecord] = Field(default_factory=list)


class DeliveryEvaluation(BaseModel):
    """Complete reconstructed evidence for one delivery at the case cutoff."""

    delivery: DeliveryRecord
    scope: ScopeRecord
    ad: AdRecord
    primary: PrimaryMetricResult
    secondary: SecondaryMetricResult
    funnel_snapshots: list[ClassifiedOutcomeSnapshot] = Field(default_factory=list)
    active_limit: AdLimitRow | None = None
    future_limits: list[AdLimitRow] = Field(default_factory=list)
    effective_max_spend_cents: int | None = None
    video_segments: list[VideoSegmentRow] = Field(default_factory=list)
    is_rollout_eligible_candidate: bool
    ineligibility_reasons: list[str] = Field(default_factory=list)
    rejected_records: list[RejectedRecord] = Field(default_factory=list)


class ComparisonArmSummary(BaseModel):
    """Audited arm evidence within an A/B comparison."""

    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    scope_ids: list[str]
    poolable: bool
    pooling_blockers: list[str] = Field(default_factory=list)
    pooled_spend_cents: int | None = None
    pooled_outcomes: int | None = None
    pooled_primary: PrimaryMetricResult | None = None
    pooled_secondary: SecondaryMetricResult | None = None
    per_delivery_metrics: list[DeliveryEvaluation] = Field(default_factory=list)
    assignment_notes: list[str] = Field(default_factory=list)


class ComparisonAudit(BaseModel):
    """Audited A/B comparison with pooling and confound analysis."""

    comparison_id: str
    reported_on: str
    is_visible_at_cutoff: bool
    arms: list[ComparisonArmSummary] = Field(default_factory=list)
    varied_elements: list[str] = Field(default_factory=list)
    held_fixed_elements: list[str] = Field(default_factory=list)
    confound_flags: list[str] = Field(default_factory=list)
    incomplete_evidence_flags: list[str] = Field(default_factory=list)
    precision_or_imbalance_notes: list[str] = Field(default_factory=list)
    is_confounded: bool = False
    is_clean_single_element_test: bool = True
    is_fully_settled: bool = True


class CaseEvidenceBundle(BaseModel):
    """Full typed evidence context for a single case at as_of."""

    request: RequestRecord
    brief: CampaignBrief
    scopes: list[ScopeRecord]
    deliveries: list[DeliveryEvaluation]
    peer_deliveries: list[DeliveryEvaluation] = Field(default_factory=list)
    explicitly_referenced_deliveries: list[DeliveryEvaluation] = Field(default_factory=list)
    explicitly_referenced_delivery_ids: list[str] = Field(default_factory=list)
    campaign_ads: list[AdRecord] = Field(default_factory=list)
    future_limits: list[AdLimitRow] = Field(default_factory=list)
    comparisons: list[ComparisonAudit] = Field(default_factory=list)
    rejected_comparisons: list[RejectedRecord] = Field(default_factory=list)
    audit_notes: list[str] = Field(default_factory=list)
