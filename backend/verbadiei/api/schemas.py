"""Pydantic v2 request and response schemas for the VerbaDiei local REST API (SPEC.md §8.3)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BudgetModeLiteral = Literal["new_per_day", "total_per_day", "minutes_per_day"]
GradingModeLiteral = Literal["2btn", "3btn", "4btn"]
RatingLiteral = Literal["again", "hard", "good", "easy"]
ContextLiteral = Literal["placement", "study"]
RankingLiteral = Literal["frequency", "keyness"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    catalog_cards: int


class SenseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    sense_id: str
    sense_order: int
    parent_gloss: str | None = None
    gloss: str
    example_sentence: str | None = None
    tags: list[str] = Field(default_factory=list)


class CardOut(BaseModel):
    card_id: str
    lemma: str
    display_word: str = ""
    pos: str
    etymology_num: int
    cluster_idx: int
    prevalence_z: float
    zipf: float
    importance: float
    ipa: str | None = None
    unlock_after_card_id: str | None = None
    senses: list[SenseOut] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    technical_domains: list[str] = Field(default_factory=list)
    notable_forms: list[str] = Field(default_factory=list)
    alt_spellings: list[str] = Field(default_factory=list)
    is_imputed: bool = False
    concreteness: float | None = None


class CardFrontOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    mode: Literal["word", "sentence"]
    word: str
    sentence: str | None = None
    pos_hint: str | None = None


class IntervalPreviewOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    rating: str
    due: datetime
    interval_seconds: float
    interval_days: float
    label: str


class PlacementProgressOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    items_seen: int
    theta_mean: float
    theta_sd: float
    sd_threshold: float
    converged: bool
    estimated_remaining: int = 0
    progress_fraction: float = 0.0
    needs_prior_setup: bool = False


class StudyProgressOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    budget_mode: str
    budget_target: int
    done_today: int
    new_done_today: int
    due_remaining: int
    new_remaining: int | None = None
    cards_remaining: int | None = None
    minutes_remaining: float | None = None
    extra_session: bool = False


class NextCardResponse(BaseModel):
    status: Literal["card", "pseudoword", "done_for_today"]
    context: ContextLiteral | None = None
    is_new: bool = False
    card: CardOut | None = None
    front: CardFrontOut | None = None
    grading_mode: str = "2btn"
    interval_previews: dict[str, IntervalPreviewOut] = Field(default_factory=dict)
    image_urls: list[str] = Field(default_factory=list)
    images_endpoint: str | None = None
    lure_id: str | None = None
    word: str | None = None
    placement_progress: PlacementProgressOut | None = None
    study_progress: StudyProgressOut | None = None
    can_keep_studying: bool = True
    can_undo: bool = False
    can_redo: bool = False
    needs_post_placement_setup: bool = False


class GradeCardRequest(BaseModel):
    kind: Literal["card"] = "card"
    card_id: str = Field(min_length=1)
    rating: RatingLiteral
    duration_ms: int = Field(default=0, ge=0)
    context: ContextLiteral | None = None

    @field_validator("rating", mode="before")
    @classmethod
    def _normalize_rating(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class GradePseudowordRequest(BaseModel):
    kind: Literal["pseudoword"]
    lure_id: str = Field(min_length=1)
    fooled: bool
    duration_ms: int = Field(default=0, ge=0)


GradeRequest = GradeCardRequest | GradePseudowordRequest


class GradeResponse(BaseModel):
    ok: bool = True
    kind: Literal["card", "pseudoword"]
    placement_complete: bool
    theta_mean: float
    theta_sd: float
    guess_g: float
    next_due: datetime | None = None


class RedoResponse(BaseModel):
    ok: bool = True
    redone: bool
    kind: Literal["card", "pseudoword"] | None = None
    card_id: str | None = None
    lure_id: str | None = None
    placement_complete: bool


class UndoResponse(BaseModel):
    ok: bool = True
    undone: bool
    kind: Literal["card", "pseudoword"] | None = None
    card_id: str | None = None
    lure_id: str | None = None
    placement_complete: bool


class RetakePlacementResponse(BaseModel):
    ok: bool = True
    placement_complete: bool


class PlacementPriorRequest(BaseModel):
    theta_guess: float | None = Field(default=None, ge=-3.0, le=1.5)


class PlacementPriorResponse(BaseModel):
    ok: bool = True
    theta_mean: float
    theta_sd: float
    placement_complete: bool


class PriorSampleBandOut(BaseModel):
    theta: float
    words: list[str] = Field(default_factory=list)


class PriorSamplesResponse(BaseModel):
    bands: list[PriorSampleBandOut] = Field(default_factory=list)


class ImageItemOut(BaseModel):
    index: int
    url: str
    source: str
    attribution: str


class CardImagesResponse(BaseModel):
    card_id: str
    images: list[ImageItemOut] = Field(default_factory=list)


class TopicSummaryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    topic: str
    card_count: int


class TopicsResponse(BaseModel):
    topics: list[TopicSummaryOut] = Field(default_factory=list)


class ImportPreviewJsonRequest(BaseModel):
    topic: str | None = None
    ranking: RankingLiteral = "frequency"
    target_coverage: float | None = Field(default=None, gt=0.0, le=100.0)
    max_words: int | None = Field(default=None, ge=1)


class CoveragePointOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    word_count: int
    coverage: float


class ImportCandidateOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    card_id: str
    lemma: str
    pos: str
    gloss: str
    prevalence_z: float
    p_know: float
    count_in_text: int
    keyness: float
    score: float


class ImportPreviewResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_name: str
    source_type: Literal["pdf", "epub", "txt", "topic"]
    current_coverage: float
    projected_coverage: float
    total_running_words: int
    unique_unknown_count: int
    coverage_curve: list[CoveragePointOut] = Field(default_factory=list)
    candidates: list[ImportCandidateOut] = Field(default_factory=list)


class ImportCommitItem(BaseModel):
    card_id: str = Field(min_length=1)
    rank_score: float


class ImportCommitRequest(BaseModel):
    name: str = Field(min_length=1)
    source_type: str = Field(min_length=1)
    items: list[ImportCommitItem] = Field(default_factory=list)
    stats: dict[str, Any] | None = None


class ImportCommitResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_id: str
    name: str
    source_type: str
    queued_count: int


class ImportSourceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    source_id: str
    name: str
    source_type: str
    created_at: str
    stats: dict[str, Any] = Field(default_factory=dict)
    queued_count: int
    introduced_count: int
    removed_count: int


class ImportSourcesResponse(BaseModel):
    sources: list[ImportSourceOut] = Field(default_factory=list)


class DeleteImportSourceResponse(BaseModel):
    ok: bool = True
    source_id: str
    removed_count: int


class TechnicalDomainOptionOut(BaseModel):
    id: str
    label: str
    description: str
    card_count: int = 0


class UserLevelProfileOut(BaseModel):
    theta_mean: float
    theta_sd: float
    placement_complete: bool
    tier_short: str
    tier_title: str
    tier_certs: str
    estimated_vocab_size: int
    native_percentile: float
    l2_percentile: float
    comparison_mode: Literal["native", "non_native"]
    comparison_headline: str


class RarestWordHighlightOut(BaseModel):
    card_id: str
    word: str
    pos: str
    gloss: str
    prevalence_z: float
    percent_known: float
    headline: str


class DailyHistoryPointOut(BaseModel):
    date: str
    reviews: int
    new_words: int
    accuracy: float
    estimated_vocab_size: int
    theta_mean: float


class SessionSummaryResponse(BaseModel):
    level: UserLevelProfileOut
    today_reviews: int
    today_new_words: int
    today_accuracy: float
    today_study_seconds: int
    streak_days: int
    days_active: int
    vocab_gain_today: int
    vocab_gain_week: int | None = None
    vocab_gain_month: int | None = None
    theta_gain_today: float
    theta_gain_week: float | None = None
    theta_gain_month: float | None = None
    rarest_word_today: RarestWordHighlightOut | None = None
    history: list[DailyHistoryPointOut] = Field(default_factory=list)


class SettingsOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    budget_mode: BudgetModeLiteral
    budget_target: int
    desired_retention: float
    grading_mode: GradingModeLiteral
    placement_pseudowords: bool
    allowed_technical_domains: list[str] = Field(default_factory=list)
    available_technical_domains: list[TechnicalDomainOptionOut] = Field(
        default_factory=list
    )
    post_placement_setup_done: bool = False
    level_profile: UserLevelProfileOut | None = None


class SettingsPatchRequest(BaseModel):
    budget_mode: BudgetModeLiteral | None = None
    budget_target: int | None = Field(default=None, ge=1)
    desired_retention: float | None = Field(default=None, ge=0.70, le=0.99)
    grading_mode: GradingModeLiteral | None = None
    placement_pseudowords: bool | None = None
    allowed_technical_domains: list[str] | None = None
    post_placement_setup_done: bool | None = None


class ImportBackupResponse(BaseModel):
    ok: bool = True
    restored: dict[str, int]


class ClearUserDataResponse(BaseModel):
    ok: bool = True


class ProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    profile_id: str
    name: str
    created_at: str
    review_count: int = 0
    placement_complete: bool = False
    last_active_at: str | None = None
    is_default: bool = False


class ProfilesResponse(BaseModel):
    profiles: list[ProfileOut] = Field(default_factory=list)
    default_profile_id: str


class CreateProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=48)


class UpdateProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=48)


class DeleteProfileResponse(BaseModel):
    ok: bool = True
    profile_id: str
    default_profile_id: str


class GlossLookupRequest(BaseModel):
    texts: list[str] = Field(default_factory=list, max_length=64)
    exclude_lemma: str | None = None


class LookupSenseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    gloss: str
    tags: list[str] = Field(default_factory=list)


class LookupPosGroupOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    pos: str
    ipa: str | None = None
    senses: list[LookupSenseOut] = Field(default_factory=list)


class LookupWordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    lemma: str
    display_word: str
    ipa: str | None = None
    prevalence_z: float
    entries: list[LookupPosGroupOut] = Field(default_factory=list)


class GlossLookupResponse(BaseModel):
    words: dict[str, LookupWordOut] = Field(default_factory=dict)


class WordLookupResponse(BaseModel):
    found: bool
    word: LookupWordOut | None = None


class DefinitionEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    pos: str
    ipa: str | None = None
    senses: list[str] = Field(default_factory=list)
    source: str
    attribution: str = ""


class DefinitionResponse(BaseModel):
    enabled: bool
    source: str
    lemma: str
    entries: list[DefinitionEntryOut] = Field(default_factory=list)
