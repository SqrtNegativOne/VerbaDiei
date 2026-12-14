import type {
  CardImagesResponse,
  ClearUserDataResponse,
  DeleteImportSourceResponse,
  DeleteProfileResponse,
  GlossLookupResponse,
  GradeRequest,
  GradeResponse,
  ImportBackupResponse,
  ImportCommitRequest,
  ImportCommitResponse,
  ImportPreviewResponse,
  ImportSourcesResponse,
  NextCardResponse,
  PlacementPriorResponse,
  PriorSamplesResponse,
  ProfileOut,
  ProfilesResponse,
  RankingMode,
  RedoResponse,
  RetakePlacementResponse,
  SessionSummaryResponse,
  SettingsOut,
  SettingsPatchRequest,
  TopicsResponse,
  UndoResponse,
  UserLevelProfileOut,
  WordLookupResponse,
} from "../types/api";

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

let activeProfileId: string | null = null;

export function setActiveProfileId(profileId: string | null): void {
  activeProfileId = profileId;
}

export function getActiveProfileId(): string | null {
  return activeProfileId;
}

function buildHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = {
    Accept: "application/json",
    ...extra,
  };
  if (activeProfileId) {
    headers["X-Profile-Id"] = activeProfileId;
  }
  return headers;
}

async function parseResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body?.detail)) {
        detail = body.detail
          .map((e: { msg?: string }) => e.msg || JSON.stringify(e))
          .join("; ");
      }
    } catch {
      // ignore non-json error bodies
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

// ---------------------------------------------------------------------------
// Profiles
// ---------------------------------------------------------------------------

export async function fetchProfiles(): Promise<ProfilesResponse> {
  const res = await fetch("/api/profiles", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<ProfilesResponse>(res);
}

export async function createProfile(name: string): Promise<ProfileOut> {
  const res = await fetch("/api/profiles", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ name }),
  });
  return parseResponse<ProfileOut>(res);
}

export async function renameProfile(
  profileId: string,
  name: string
): Promise<ProfileOut> {
  const res = await fetch(
    `/api/profiles/${encodeURIComponent(profileId)}`,
    {
      method: "PATCH",
      headers: {
        "Content-Type": "application/json",
        Accept: "application/json",
      },
      body: JSON.stringify({ name }),
    }
  );
  return parseResponse<ProfileOut>(res);
}

export async function deleteProfile(
  profileId: string
): Promise<DeleteProfileResponse> {
  const res = await fetch(
    `/api/profiles/${encodeURIComponent(profileId)}`,
    {
      method: "DELETE",
      headers: { Accept: "application/json" },
    }
  );
  return parseResponse<DeleteProfileResponse>(res);
}

// ---------------------------------------------------------------------------
// Study & Placement
// ---------------------------------------------------------------------------

export async function fetchNextCard(extra = false): Promise<NextCardResponse> {
  const query = extra ? "?extra=true" : "";
  const res = await fetch(`/api/next-card${query}`, {
    headers: buildHeaders(),
  });
  return parseResponse<NextCardResponse>(res);
}

export async function submitGrade(payload: GradeRequest): Promise<GradeResponse> {
  const res = await fetch("/api/grade", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseResponse<GradeResponse>(res);
}

export async function undoLastReview(): Promise<UndoResponse> {
  const res = await fetch("/api/undo", {
    method: "POST",
    headers: buildHeaders(),
  });
  return parseResponse<UndoResponse>(res);
}

export async function redoLastReview(): Promise<RedoResponse> {
  const res = await fetch("/api/redo", {
    method: "POST",
    headers: buildHeaders(),
  });
  return parseResponse<RedoResponse>(res);
}

export async function retakePlacement(): Promise<RetakePlacementResponse> {
  const res = await fetch("/api/placement/retake", {
    method: "POST",
    headers: buildHeaders(),
  });
  return parseResponse<RetakePlacementResponse>(res);
}

export async function fetchPriorSamples(): Promise<PriorSamplesResponse> {
  const res = await fetch("/api/placement/prior-samples", {
    headers: buildHeaders(),
  });
  return parseResponse<PriorSamplesResponse>(res);
}

export async function submitPlacementPrior(
  thetaGuess: number | null
): Promise<PlacementPriorResponse> {
  const res = await fetch("/api/placement/prior", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({ theta_guess: thetaGuess }),
  });
  return parseResponse<PlacementPriorResponse>(res);
}

// ---------------------------------------------------------------------------
// Inline Gloss Word Lookup
// ---------------------------------------------------------------------------

export async function lookupGlossWords(
  texts: string[],
  excludeLemma?: string | null,
  signal?: AbortSignal
): Promise<GlossLookupResponse> {
  const res = await fetch("/api/lookup/gloss-words", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      texts,
      exclude_lemma: excludeLemma ?? null,
    }),
    signal,
  });
  return parseResponse<GlossLookupResponse>(res);
}

export async function lookupSingleWord(
  word: string,
  signal?: AbortSignal
): Promise<WordLookupResponse> {
  const res = await fetch(
    `/api/lookup?word=${encodeURIComponent(word)}`,
    {
      headers: buildHeaders(),
      signal,
    }
  );
  return parseResponse<WordLookupResponse>(res);
}

// ---------------------------------------------------------------------------
// Images
// ---------------------------------------------------------------------------

export async function fetchCardImages(
  cardIdOrEndpoint: string,
  signal?: AbortSignal
): Promise<CardImagesResponse> {
  const url = cardIdOrEndpoint.startsWith("/api/")
    ? cardIdOrEndpoint
    : `/api/images/${encodeURIComponent(cardIdOrEndpoint)}`;
  const res = await fetch(url, {
    headers: buildHeaders(),
    signal,
  });
  return parseResponse<CardImagesResponse>(res);
}

// ---------------------------------------------------------------------------
// Settings, Stats & Data
// ---------------------------------------------------------------------------

export async function fetchSettings(): Promise<SettingsOut> {
  const res = await fetch("/api/settings", {
    headers: buildHeaders(),
  });
  return parseResponse<SettingsOut>(res);
}

export async function fetchLevelProfile(): Promise<UserLevelProfileOut> {
  const res = await fetch("/api/level", {
    headers: buildHeaders(),
  });
  return parseResponse<UserLevelProfileOut>(res);
}

export async function fetchSessionSummary(): Promise<SessionSummaryResponse> {
  const res = await fetch("/api/stats/session-summary", {
    headers: buildHeaders(),
  });
  return parseResponse<SessionSummaryResponse>(res);
}

export async function updateSettings(
  patch: SettingsPatchRequest
): Promise<SettingsOut> {
  const res = await fetch("/api/settings", {
    method: "PATCH",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(patch),
  });
  return parseResponse<SettingsOut>(res);
}

export async function exportUserData(): Promise<Record<string, unknown>> {
  const res = await fetch("/api/export", {
    headers: buildHeaders(),
  });
  return parseResponse<Record<string, unknown>>(res);
}

export async function importUserData(
  backup: Record<string, unknown>
): Promise<ImportBackupResponse> {
  const res = await fetch("/api/import-backup", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(backup),
  });
  return parseResponse<ImportBackupResponse>(res);
}

export async function clearUserData(): Promise<ClearUserDataResponse> {
  const res = await fetch("/api/user-data/clear", {
    method: "POST",
    headers: buildHeaders(),
  });
  return parseResponse<ClearUserDataResponse>(res);
}

// ---------------------------------------------------------------------------
// Imports
// ---------------------------------------------------------------------------

export async function fetchImportTopics(): Promise<TopicsResponse> {
  const res = await fetch("/api/import/topics", {
    headers: buildHeaders(),
  });
  return parseResponse<TopicsResponse>(res);
}

export async function previewDocumentImport(params: {
  file: File;
  ranking: RankingMode;
  targetCoverage?: number;
  maxWords?: number;
}): Promise<ImportPreviewResponse> {
  const form = new FormData();
  form.append("file", params.file);
  form.append("ranking", params.ranking);
  if (params.targetCoverage !== undefined) {
    form.append("target_coverage", String(params.targetCoverage));
  }
  if (params.maxWords !== undefined) {
    form.append("max_words", String(params.maxWords));
  }
  const headers: Record<string, string> = {};
  if (activeProfileId) {
    headers["X-Profile-Id"] = activeProfileId;
  }
  const res = await fetch("/api/import/preview", {
    method: "POST",
    headers,
    body: form,
  });
  return parseResponse<ImportPreviewResponse>(res);
}

export async function previewTopicImport(params: {
  topic: string;
  maxWords?: number;
}): Promise<ImportPreviewResponse> {
  const res = await fetch("/api/import/preview", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      topic: params.topic,
      max_words: params.maxWords ?? null,
    }),
  });
  return parseResponse<ImportPreviewResponse>(res);
}

export async function commitImport(
  payload: ImportCommitRequest
): Promise<ImportCommitResponse> {
  const res = await fetch("/api/import/commit", {
    method: "POST",
    headers: buildHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify(payload),
  });
  return parseResponse<ImportCommitResponse>(res);
}

export async function fetchImportSources(): Promise<ImportSourcesResponse> {
  const res = await fetch("/api/import/sources", {
    headers: buildHeaders(),
  });
  return parseResponse<ImportSourcesResponse>(res);
}

export async function deleteImportSource(
  sourceId: string
): Promise<DeleteImportSourceResponse> {
  const res = await fetch(
    `/api/import/sources/${encodeURIComponent(sourceId)}`,
    {
      method: "DELETE",
      headers: buildHeaders(),
    }
  );
  return parseResponse<DeleteImportSourceResponse>(res);
}
