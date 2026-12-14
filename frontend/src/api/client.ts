import type {
  CardImagesResponse,
  DeleteImportSourceResponse,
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
  RankingMode,
  RedoResponse,
  RetakePlacementResponse,
  SessionSummaryResponse,
  SettingsOut,
  SettingsPatchRequest,
  TopicsResponse,
  UndoResponse,
  UserLevelProfileOut,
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

export async function fetchNextCard(extra = false): Promise<NextCardResponse> {
  const query = extra ? "?extra=true" : "";
  const res = await fetch(`/api/next-card${query}`, {
    headers: { Accept: "application/json" },
  });
  return parseResponse<NextCardResponse>(res);
}

export async function submitGrade(payload: GradeRequest): Promise<GradeResponse> {
  const res = await fetch("/api/grade", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  return parseResponse<GradeResponse>(res);
}

export async function undoLastReview(): Promise<UndoResponse> {
  const res = await fetch("/api/undo", {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  return parseResponse<UndoResponse>(res);
}

export async function redoLastReview(): Promise<RedoResponse> {
  const res = await fetch("/api/redo", {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  return parseResponse<RedoResponse>(res);
}

export async function retakePlacement(): Promise<RetakePlacementResponse> {
  const res = await fetch("/api/placement/retake", {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  return parseResponse<RetakePlacementResponse>(res);
}

export async function fetchPriorSamples(): Promise<PriorSamplesResponse> {
  const res = await fetch("/api/placement/prior-samples", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<PriorSamplesResponse>(res);
}

export async function submitPlacementPrior(
  thetaGuess: number | null
): Promise<PlacementPriorResponse> {
  const res = await fetch("/api/placement/prior", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({ theta_guess: thetaGuess }),
  });
  return parseResponse<PlacementPriorResponse>(res);
}

export async function fetchCardImages(
  cardIdOrEndpoint: string,
  signal?: AbortSignal
): Promise<CardImagesResponse> {
  const url = cardIdOrEndpoint.startsWith("/api/")
    ? cardIdOrEndpoint
    : `/api/images/${encodeURIComponent(cardIdOrEndpoint)}`;
  const res = await fetch(url, {
    headers: { Accept: "application/json" },
    signal,
  });
  return parseResponse<CardImagesResponse>(res);
}

export async function fetchSettings(): Promise<SettingsOut> {
  const res = await fetch("/api/settings", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<SettingsOut>(res);
}

export async function fetchLevelProfile(): Promise<UserLevelProfileOut> {
  const res = await fetch("/api/level", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<UserLevelProfileOut>(res);
}

export async function fetchSessionSummary(): Promise<SessionSummaryResponse> {
  const res = await fetch("/api/stats/session-summary", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<SessionSummaryResponse>(res);
}

export async function updateSettings(
  patch: SettingsPatchRequest
): Promise<SettingsOut> {
  const res = await fetch("/api/settings", {
    method: "PATCH",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(patch),
  });
  return parseResponse<SettingsOut>(res);
}

export async function exportUserData(): Promise<Record<string, unknown>> {
  const res = await fetch("/api/export", {
    headers: { Accept: "application/json" },
  });
  return parseResponse<Record<string, unknown>>(res);
}

export async function importUserData(
  backup: Record<string, unknown>
): Promise<ImportBackupResponse> {
  const res = await fetch("/api/import-backup", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(backup),
  });
  return parseResponse<ImportBackupResponse>(res);
}

export async function fetchImportTopics(): Promise<TopicsResponse> {
  const res = await fetch("/api/import/topics", {
    headers: { Accept: "application/json" },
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
  const res = await fetch("/api/import/preview", {
    method: "POST",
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
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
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
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  return parseResponse<ImportCommitResponse>(res);
}

export async function fetchImportSources(): Promise<ImportSourcesResponse> {
  const res = await fetch("/api/import/sources", {
    headers: { Accept: "application/json" },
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
      headers: { Accept: "application/json" },
    }
  );
  return parseResponse<DeleteImportSourceResponse>(res);
}
