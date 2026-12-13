export type BudgetMode = "new_per_day" | "total_per_day" | "minutes_per_day";
export type GradingMode = "2btn" | "3btn" | "4btn";
export type Rating = "again" | "hard" | "good" | "easy";
export type StudyContext = "placement" | "study";
export type RankingMode = "frequency" | "keyness";

export interface HealthResponse {
  status: "ok";
  catalog_cards: number;
}

export interface SenseOut {
  sense_id: string;
  sense_order: number;
  parent_gloss: string | null;
  gloss: string;
  example_sentence: string | null;
  tags: string[];
}

export interface CardOut {
  card_id: string;
  lemma: string;
  pos: string;
  etymology_num: number;
  cluster_idx: number;
  prevalence_z: number;
  zipf: number;
  importance: number;
  ipa: string | null;
  unlock_after_card_id: string | null;
  senses: SenseOut[];
  topics: string[];
}

export interface CardFrontOut {
  mode: "word" | "sentence";
  word: string;
  sentence: string | null;
}

export interface IntervalPreviewOut {
  rating: string;
  due: string;
  interval_seconds: number;
  interval_days: number;
  label: string;
}

export interface PlacementProgressOut {
  items_seen: number;
  theta_mean: number;
  theta_sd: number;
  sd_threshold: number;
  converged: boolean;
  estimated_remaining: number;
  progress_fraction: number;
  needs_prior_setup: boolean;
}

export interface StudyProgressOut {
  budget_mode: BudgetMode;
  budget_target: number;
  done_today: number;
  new_done_today: number;
  due_remaining: number;
  new_remaining: number | null;
  cards_remaining: number | null;
  minutes_remaining: number | null;
  extra_session: boolean;
}

export interface NextCardResponse {
  status: "card" | "pseudoword" | "done_for_today";
  context: StudyContext | null;
  is_new: boolean;
  card: CardOut | null;
  front: CardFrontOut | null;
  grading_mode: GradingMode;
  interval_previews: Record<string, IntervalPreviewOut>;
  image_urls: string[];
  images_endpoint: string | null;
  lure_id: string | null;
  word: string | null;
  placement_progress: PlacementProgressOut | null;
  study_progress: StudyProgressOut | null;
  can_keep_studying: boolean;
  can_undo: boolean;
  can_redo: boolean;
}

export interface GradeCardRequest {
  kind: "card";
  card_id: string;
  rating: Rating;
  duration_ms: number;
  context?: StudyContext | null;
}

export interface GradePseudowordRequest {
  kind: "pseudoword";
  lure_id: string;
  fooled: boolean;
  duration_ms: number;
}

export type GradeRequest = GradeCardRequest | GradePseudowordRequest;

export interface GradeResponse {
  ok: boolean;
  kind: "card" | "pseudoword";
  placement_complete: boolean;
  theta_mean: number;
  theta_sd: number;
  guess_g: number;
  next_due: string | null;
}

export interface RedoResponse {
  ok: boolean;
  redone: boolean;
  kind: "card" | "pseudoword" | null;
  card_id: string | null;
  lure_id: string | null;
  placement_complete: boolean;
}

export interface UndoResponse {
  ok: boolean;
  undone: boolean;
  kind: "card" | "pseudoword" | null;
  card_id: string | null;
  lure_id: string | null;
  placement_complete: boolean;
}

export interface RetakePlacementResponse {
  ok: boolean;
  placement_complete: boolean;
}

export interface PlacementPriorResponse {
  ok: boolean;
  theta_mean: number;
  theta_sd: number;
  placement_complete: boolean;
}

export interface PriorSampleBandOut {
  theta: number;
  words: string[];
}

export interface PriorSamplesResponse {
  bands: PriorSampleBandOut[];
}

export interface ImageItemOut {
  index: number;
  url: string;
  source: string;
  attribution: string;
}

export interface CardImagesResponse {
  card_id: string;
  images: ImageItemOut[];
}

export interface TopicSummaryOut {
  topic: string;
  card_count: number;
}

export interface TopicsResponse {
  topics: TopicSummaryOut[];
}

export interface CoveragePointOut {
  word_count: number;
  coverage: number;
}

export interface ImportCandidateOut {
  card_id: string;
  lemma: string;
  pos: string;
  gloss: string;
  prevalence_z: number;
  p_know: number;
  count_in_text: number;
  keyness: number;
  score: number;
}

export interface ImportPreviewResponse {
  source_name: string;
  source_type: "pdf" | "epub" | "txt" | "topic";
  current_coverage: number;
  projected_coverage: number;
  total_running_words: number;
  unique_unknown_count: number;
  coverage_curve: CoveragePointOut[];
  candidates: ImportCandidateOut[];
}

export interface ImportCommitItem {
  card_id: string;
  rank_score: number;
}

export interface ImportCommitRequest {
  name: string;
  source_type: string;
  items: ImportCommitItem[];
  stats?: Record<string, unknown> | null;
}

export interface ImportCommitResponse {
  source_id: string;
  name: string;
  source_type: string;
  queued_count: number;
}

export interface ImportSourceOut {
  source_id: string;
  name: string;
  source_type: string;
  created_at: string;
  stats: Record<string, unknown>;
  queued_count: number;
  introduced_count: number;
  removed_count: number;
}

export interface ImportSourcesResponse {
  sources: ImportSourceOut[];
}

export interface DeleteImportSourceResponse {
  ok: boolean;
  source_id: string;
  removed_count: number;
}

export interface SettingsOut {
  budget_mode: BudgetMode;
  budget_target: number;
  desired_retention: number;
  grading_mode: GradingMode;
  placement_pseudowords: boolean;
}

export type SettingsPatchRequest = Partial<SettingsOut>;

export interface ImportBackupResponse {
  ok: boolean;
  restored: Record<string, number>;
}
