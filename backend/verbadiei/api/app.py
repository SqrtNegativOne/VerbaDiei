"""FastAPI application factory and local REST API routes (SPEC.md §8.3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from verbadiei.api.deps import (
    CatalogDBDep,
    ConfigDep,
    DefinitionServiceDep,
    ImageServiceDep,
    ImportServiceDep,
    ProfileManagerDep,
    StudyEngineDep,
    UserDBDep,
    create_runtime,
)
from verbadiei.api.schemas import (
    CardFrontOut,
    CardImagesResponse,
    CardOut,
    ClearUserDataResponse,
    CoveragePointOut,
    CreateProfileRequest,
    DefinitionEntryOut,
    DefinitionResponse,
    DeleteImportSourceResponse,
    DeleteProfileResponse,
    GlossLookupRequest,
    GlossLookupResponse,
    GradeCardRequest,
    GradePseudowordRequest,
    GradeRequest,
    GradeResponse,
    HealthResponse,
    ImageItemOut,
    ImportBackupResponse,
    ImportCandidateOut,
    ImportCommitRequest,
    ImportCommitResponse,
    ImportPreviewJsonRequest,
    ImportPreviewResponse,
    ImportSourceOut,
    ImportSourcesResponse,
    IntervalPreviewOut,
    LookupWordOut,
    NextCardResponse,
    PlacementPriorRequest,
    PlacementPriorResponse,
    PlacementProgressOut,
    PriorSampleBandOut,
    PriorSamplesResponse,
    ProfileOut,
    ProfilesResponse,
    RedoResponse,
    RetakePlacementResponse,
    SenseOut,
    SessionSummaryResponse,
    SettingsOut,
    SettingsPatchRequest,
    StudyProgressOut,
    TechnicalDomainOptionOut,
    TopicsResponse,
    TopicSummaryOut,
    UndoResponse,
    UpdateProfileRequest,
    UserLevelProfileOut,
    WordLookupResponse,
)
from verbadiei.config import AppConfig
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.backup import export_user_backup, import_user_backup
from verbadiei.engine.fsrs_replay import replay_all_cards
from verbadiei.engine.irt import posterior_mean, posterior_sd
from verbadiei.engine.scheduler import StudyEngine
from verbadiei.engine.stats import (
    compute_session_summary,
    compute_user_level_profile,
)
from verbadiei.services.lookup import analyze_gloss_words, lookup_single_word


def _project_root() -> Path:
    # backend/verbadiei/api/app.py -> repo root is 3 levels up
    return Path(__file__).resolve().parents[3]


def _parse_optional_float(raw: Any, field_name: str) -> float | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid float for {field_name}: {raw!r}"
        ) from exc


def _parse_optional_int(raw: Any, field_name: str) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Invalid integer for {field_name}: {raw!r}"
        ) from exc


def _compute_level_profile(
    catalog_db: CatalogDB,
    user_db: UserDB,
    study_engine: StudyEngine,
) -> UserLevelProfileOut:
    settings = user_db.get_settings()
    irt_state = study_engine.get_irt_state()
    fsrs_states = replay_all_cards(
        user_db.get_all_reviews(),
        desired_retention=settings.desired_retention,
    )
    return compute_user_level_profile(
        catalog_db,
        irt_state,
        fsrs_states,
        irt_config=study_engine.irt_config,
        desired_retention=settings.desired_retention,
    )


def _build_settings_out(
    catalog_db: CatalogDB,
    user_db: UserDB,
    study_engine: StudyEngine,
    settings: Any,
) -> SettingsOut:
    available_domains = [
        TechnicalDomainOptionOut(**d)
        for d in study_engine.get_available_technical_domains()
    ]
    level_profile = _compute_level_profile(catalog_db, user_db, study_engine)
    return SettingsOut(
        budget_mode=settings.budget_mode,
        budget_target=settings.budget_target,
        desired_retention=settings.desired_retention,
        grading_mode=settings.grading_mode,
        placement_pseudowords=settings.placement_pseudowords,
        allowed_technical_domains=list(settings.allowed_technical_domains),
        available_technical_domains=available_domains,
        post_placement_setup_done=settings.post_placement_setup_done,
        level_profile=level_profile,
    )


def create_app(config: AppConfig | None = None) -> FastAPI:
    """Create and configure the VerbaDiei FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        runtime = create_runtime(config)
        application.state.container = runtime
        try:
            yield
        finally:
            runtime.close()
            application.state.container = None

    application = FastAPI(
        title="VerbaDiei Local API",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.config = config
    application.state.container = None

    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    @application.get("/api/health", response_model=HealthResponse)
    def health(catalog_db: CatalogDBDep) -> HealthResponse:
        return HealthResponse(
            status="ok",
            catalog_cards=catalog_db.count_cards(),
        )

    # ------------------------------------------------------------------
    # User Profiles
    # ------------------------------------------------------------------

    @application.get("/api/profiles", response_model=ProfilesResponse)
    def list_profiles(profiles: ProfileManagerDep) -> ProfilesResponse:
        return ProfilesResponse(
            profiles=[ProfileOut.model_validate(p) for p in profiles.list_profiles()],
            default_profile_id=profiles.default_profile_id,
        )

    @application.post("/api/profiles", response_model=ProfileOut)
    def create_profile(
        payload: CreateProfileRequest,
        profiles: ProfileManagerDep,
    ) -> ProfileOut:
        try:
            created = profiles.create_profile(payload.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ProfileOut.model_validate(created)

    @application.patch("/api/profiles/{profile_id}", response_model=ProfileOut)
    def rename_profile(
        profile_id: str,
        payload: UpdateProfileRequest,
        profiles: ProfileManagerDep,
    ) -> ProfileOut:
        try:
            updated = profiles.rename_profile(profile_id, payload.name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ProfileOut.model_validate(updated)

    @application.delete(
        "/api/profiles/{profile_id}",
        response_model=DeleteProfileResponse,
    )
    def delete_profile(
        profile_id: str,
        profiles: ProfileManagerDep,
    ) -> DeleteProfileResponse:
        try:
            new_default = profiles.delete_profile(profile_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return DeleteProfileResponse(
            ok=True,
            profile_id=profile_id,
            default_profile_id=new_default,
        )

    # ------------------------------------------------------------------
    # Study & Placement Loop
    # ------------------------------------------------------------------

    @application.get("/api/next-card", response_model=NextCardResponse)
    def next_card(
        study_engine: StudyEngineDep,
        image_service: ImageServiceDep,
        extra: bool = Query(default=False),
    ) -> NextCardResponse:
        res = study_engine.get_next_card(extra=extra)

        card_out: CardOut | None = None
        image_urls: list[str] = []
        images_endpoint: str | None = None

        if res.card is not None:
            card_out = CardOut(
                card_id=res.card.card_id,
                lemma=res.card.lemma,
                display_word=res.card.display_text,
                pos=res.card.pos,
                etymology_num=res.card.etymology_num,
                cluster_idx=res.card.cluster_idx,
                prevalence_z=res.card.prevalence_z,
                zipf=res.card.zipf,
                importance=res.card.importance,
                ipa=res.card.ipa,
                unlock_after_card_id=res.card.unlock_after_card_id,
                senses=[SenseOut.model_validate(s) for s in res.senses],
                topics=list(res.topics),
                technical_domains=list(res.technical_domains),
                notable_forms=list(res.card.notable_forms),
                alt_spellings=list(res.card.alt_spellings),
                is_imputed=res.card.is_imputed,
                concreteness=res.card.concreteness,
            )
            cached_imgs = image_service.get_cached_images(res.card.card_id)
            image_urls = [img.url for img in cached_imgs]
            images_endpoint = f"/api/images/{quote(res.card.card_id, safe='')}"

        front_out = (
            CardFrontOut.model_validate(res.front) if res.front is not None else None
        )
        progress_out = (
            PlacementProgressOut.model_validate(res.placement_progress)
            if res.placement_progress is not None
            else None
        )
        study_progress_out = (
            StudyProgressOut.model_validate(res.study_progress)
            if res.study_progress is not None
            else None
        )
        interval_previews = {
            rating_key: IntervalPreviewOut.model_validate(preview)
            for rating_key, preview in res.interval_previews.items()
        }

        lure_id = res.lure.lure_id if res.lure is not None else None
        lure_word = res.lure.word if res.lure is not None else None

        return NextCardResponse(
            status=res.status,
            context=res.context,
            is_new=res.is_new,
            card=card_out,
            front=front_out,
            grading_mode=res.grading_mode,
            interval_previews=interval_previews,
            image_urls=image_urls,
            images_endpoint=images_endpoint,
            lure_id=lure_id,
            word=lure_word,
            placement_progress=progress_out,
            study_progress=study_progress_out,
            can_keep_studying=res.can_keep_studying,
            can_undo=study_engine.can_undo(),
            can_redo=study_engine.can_redo(),
            needs_post_placement_setup=res.needs_post_placement_setup,
        )

    @application.post("/api/grade", response_model=GradeResponse)
    def grade(
        payload: GradeRequest,
        catalog_db: CatalogDBDep,
        study_engine: StudyEngineDep,
    ) -> GradeResponse:
        try:
            if isinstance(payload, GradePseudowordRequest):
                if catalog_db.get_pseudoword(payload.lure_id) is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Unknown pseudoword lure: {payload.lure_id}",
                    )
                res = study_engine.grade_pseudoword(
                    payload.lure_id,
                    payload.fooled,
                    duration_ms=payload.duration_ms,
                )
            else:
                assert isinstance(payload, GradeCardRequest)
                if catalog_db.get_card(payload.card_id) is None:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Unknown card: {payload.card_id}",
                    )
                res = study_engine.grade_card(
                    payload.card_id,
                    payload.rating,
                    duration_ms=payload.duration_ms,
                    context=payload.context,
                )
        except HTTPException:
            raise
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return GradeResponse(
            ok=True,
            kind=res.kind,
            placement_complete=res.placement_complete,
            theta_mean=res.theta_mean,
            theta_sd=res.theta_sd,
            guess_g=res.guess_g,
            next_due=res.next_due,
        )

    @application.post("/api/undo", response_model=UndoResponse)
    def undo(study_engine: StudyEngineDep) -> UndoResponse:
        res = study_engine.undo_last()
        return UndoResponse(
            ok=True,
            undone=res.undone,
            kind=res.kind,
            card_id=res.card_id,
            lure_id=res.lure_id,
            placement_complete=res.placement_complete,
        )

    @application.post("/api/redo", response_model=RedoResponse)
    def redo(study_engine: StudyEngineDep) -> RedoResponse:
        try:
            res = study_engine.redo_last()
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return RedoResponse(
            ok=True,
            redone=res.redone,
            kind=res.kind,
            card_id=res.card_id,
            lure_id=res.lure_id,
            placement_complete=res.placement_complete,
        )

    @application.post("/api/placement/retake", response_model=RetakePlacementResponse)
    def retake_placement(study_engine: StudyEngineDep) -> RetakePlacementResponse:
        new_state = study_engine.retake_placement()
        return RetakePlacementResponse(
            ok=True,
            placement_complete=new_state.placement_complete,
        )

    @application.get("/api/placement/prior-samples", response_model=PriorSamplesResponse)
    def get_placement_prior_samples(
        study_engine: StudyEngineDep,
    ) -> PriorSamplesResponse:
        bands = study_engine.get_prior_sample_bands()
        return PriorSamplesResponse(bands=[PriorSampleBandOut(**b) for b in bands])

    @application.post("/api/placement/prior", response_model=PlacementPriorResponse)
    def set_placement_prior(
        payload: PlacementPriorRequest,
        study_engine: StudyEngineDep,
    ) -> PlacementPriorResponse:
        new_state = study_engine.set_placement_prior(payload.theta_guess)
        return PlacementPriorResponse(
            ok=True,
            theta_mean=posterior_mean(new_state),
            theta_sd=posterior_sd(new_state),
            placement_complete=new_state.placement_complete,
        )

    # ------------------------------------------------------------------
    # Inline Gloss Word Lookup
    # ------------------------------------------------------------------

    @application.post("/api/lookup/gloss-words", response_model=GlossLookupResponse)
    def lookup_gloss_words(
        payload: GlossLookupRequest,
        catalog_db: CatalogDBDep,
        study_engine: StudyEngineDep,
    ) -> GlossLookupResponse:
        irt_state = study_engine.get_irt_state()
        matches = analyze_gloss_words(
            catalog_db,
            payload.texts,
            exclude_lemma=payload.exclude_lemma,
            irt_state=irt_state,
            irt_config=study_engine.irt_config,
        )
        return GlossLookupResponse(
            words={
                tok: LookupWordOut.model_validate(entry)
                for tok, entry in matches.items()
            }
        )

    @application.get("/api/lookup", response_model=WordLookupResponse)
    def lookup_word(
        catalog_db: CatalogDBDep,
        word: str = Query(..., min_length=1, max_length=64),
    ) -> WordLookupResponse:
        entry = lookup_single_word(catalog_db, word)
        if entry is None:
            return WordLookupResponse(found=False, word=None)
        return WordLookupResponse(
            found=True,
            word=LookupWordOut.model_validate(entry),
        )

    @application.get("/api/definitions/{lemma}", response_model=DefinitionResponse)
    async def get_enriched_definition(
        lemma: str,
        catalog_db: CatalogDBDep,
        definition_service: DefinitionServiceDep,
        force_refresh: bool = Query(default=False),
    ) -> DefinitionResponse:
        clean_lemma = " ".join(lemma.strip().lower().split())
        if not clean_lemma:
            raise HTTPException(status_code=400, detail="Lemma must not be empty")

        if definition_service.enabled:
            enriched = await definition_service.get_or_fetch_definition(
                clean_lemma, force_refresh=force_refresh
            )
            if enriched:
                return DefinitionResponse(
                    enabled=True,
                    source="merriam_webster",
                    lemma=clean_lemma,
                    entries=[DefinitionEntryOut.model_validate(e) for e in enriched],
                )

        fallback = await asyncio.to_thread(lookup_single_word, catalog_db, clean_lemma)
        if fallback is not None:
            return DefinitionResponse(
                enabled=definition_service.enabled,
                source="catalog",
                lemma=fallback.lemma,
                entries=[
                    DefinitionEntryOut(
                        pos=group.pos,
                        ipa=group.ipa,
                        senses=[s.gloss for s in group.senses],
                        source="catalog",
                        attribution="Wiktionary (Kaikki)",
                    )
                    for group in fallback.entries
                ],
            )

        return DefinitionResponse(
            enabled=definition_service.enabled,
            source="none",
            lemma=clean_lemma,
            entries=[],
        )

    # ------------------------------------------------------------------
    # Background Images
    # ------------------------------------------------------------------

    @application.get("/api/images/{card_id}", response_model=CardImagesResponse)
    async def get_card_images(
        card_id: str,
        catalog_db: CatalogDBDep,
        image_service: ImageServiceDep,
        force_refresh: bool = Query(default=False),
    ) -> CardImagesResponse:
        card = await asyncio.to_thread(catalog_db.get_card, card_id)
        if card is None:
            raise HTTPException(status_code=404, detail=f"Unknown card: {card_id}")

        images = await image_service.get_or_fetch_images(
            card_id, force_refresh=force_refresh
        )
        return CardImagesResponse(
            card_id=card_id,
            images=[
                ImageItemOut(
                    index=img.index,
                    url=img.url,
                    source=img.source,
                    attribution=img.attribution,
                )
                for img in images
            ],
        )

    @application.get("/api/images/{card_id}/{index}")
    def get_card_image_file(
        card_id: str,
        index: int,
        image_service: ImageServiceDep,
    ) -> FileResponse:
        found = image_service.get_image_file(card_id, index)
        if found is None:
            raise HTTPException(
                status_code=404,
                detail=f"Cached image not found for card={card_id}, index={index}",
            )
        path, media_type = found
        if not path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Cached image file missing for card={card_id}, index={index}",
            )
        return FileResponse(
            path=path,
            media_type=media_type,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # ------------------------------------------------------------------
    # Book, PDF & Domain Import
    # ------------------------------------------------------------------

    @application.get("/api/import/topics", response_model=TopicsResponse)
    def list_import_topics(import_service: ImportServiceDep) -> TopicsResponse:
        topics = import_service.list_topics()
        return TopicsResponse(
            topics=[TopicSummaryOut.model_validate(t) for t in topics]
        )

    @application.post("/api/import/preview", response_model=ImportPreviewResponse)
    async def import_preview(
        request: Request,
        import_service: ImportServiceDep,
        study_engine: StudyEngineDep,
    ) -> ImportPreviewResponse:
        content_type = (request.headers.get("content-type") or "").lower()

        uploaded_file: UploadFile | None = None
        topic: str | None = None
        ranking: str = "frequency"
        target_coverage: float | None = None
        max_words: int | None = None

        if "application/json" in content_type:
            try:
                raw_body = await request.json()
            except ValueError as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid JSON body: {exc}"
                ) from exc
            try:
                parsed = ImportPreviewJsonRequest.model_validate(raw_body)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=exc.errors()) from exc
            topic = parsed.topic
            ranking = parsed.ranking
            target_coverage = parsed.target_coverage
            max_words = parsed.max_words
        else:
            form = await request.form()
            maybe_file = form.get("file")
            if isinstance(maybe_file, UploadFile):
                uploaded_file = maybe_file
            raw_topic = form.get("topic")
            if isinstance(raw_topic, str) and raw_topic.strip():
                topic = raw_topic.strip()
            raw_ranking = form.get("ranking")
            if isinstance(raw_ranking, str) and raw_ranking.strip():
                ranking = raw_ranking.strip().lower()
            target_coverage = _parse_optional_float(
                form.get("target_coverage"), "target_coverage"
            )
            max_words = _parse_optional_int(form.get("max_words"), "max_words")

            if ranking not in ("frequency", "keyness"):
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid ranking {ranking!r}; expected 'frequency' or 'keyness'",
                )
            if target_coverage is not None and not (0.0 < target_coverage <= 100.0):
                raise HTTPException(
                    status_code=422,
                    detail="target_coverage must be in (0, 1] or (1, 100]",
                )
            if max_words is not None and max_words < 1:
                raise HTTPException(
                    status_code=422,
                    detail="max_words must be >= 1",
                )

        try:
            if uploaded_file is not None:
                content = await uploaded_file.read()
                filename = uploaded_file.filename or "document.txt"
                preview = import_service.preview_document(
                    filename,
                    content,
                    p_know_fn=study_engine.get_p_know_map,
                    ranking=ranking,  # type: ignore[arg-type]
                    target_coverage=target_coverage,
                    max_words=max_words,
                )
            elif topic:
                preview = import_service.preview_topic(
                    topic,
                    p_know_fn=study_engine.get_p_know_map,
                    max_words=max_words,
                )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either an uploaded file or a topic.",
                )
        except HTTPException:
            raise
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return ImportPreviewResponse(
            source_name=preview.source_name,
            source_type=preview.source_type,
            current_coverage=preview.current_coverage,
            projected_coverage=preview.projected_coverage,
            total_running_words=preview.total_running_words,
            unique_unknown_count=preview.unique_unknown_count,
            coverage_curve=[
                CoveragePointOut.model_validate(pt) for pt in preview.coverage_curve
            ],
            candidates=[
                ImportCandidateOut.model_validate(c) for c in preview.candidates
            ],
        )

    @application.post("/api/import/commit", response_model=ImportCommitResponse)
    def import_commit(
        payload: ImportCommitRequest,
        import_service: ImportServiceDep,
    ) -> ImportCommitResponse:
        try:
            res = import_service.commit_import(
                name=payload.name,
                source_type=payload.source_type,
                items=[(item.card_id, item.rank_score) for item in payload.items],
                stats=payload.stats,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ImportCommitResponse.model_validate(res)

    @application.get("/api/import/sources", response_model=ImportSourcesResponse)
    def list_import_sources(
        import_service: ImportServiceDep,
    ) -> ImportSourcesResponse:
        sources = import_service.list_sources()
        return ImportSourcesResponse(
            sources=[ImportSourceOut.model_validate(s) for s in sources]
        )

    @application.delete(
        "/api/import/sources/{source_id}",
        response_model=DeleteImportSourceResponse,
    )
    def delete_import_source(
        source_id: str,
        user_db: UserDBDep,
        import_service: ImportServiceDep,
    ) -> DeleteImportSourceResponse:
        if user_db.get_import_source(source_id) is None:
            raise HTTPException(
                status_code=404, detail=f"Import source not found: {source_id}"
            )
        removed = import_service.clear_source(source_id)
        return DeleteImportSourceResponse(
            ok=True,
            source_id=source_id,
            removed_count=removed,
        )

    # ------------------------------------------------------------------
    # Level Profile & Session Summary
    # ------------------------------------------------------------------

    @application.get("/api/level", response_model=UserLevelProfileOut)
    def get_level_profile(
        catalog_db: CatalogDBDep,
        user_db: UserDBDep,
        study_engine: StudyEngineDep,
    ) -> UserLevelProfileOut:
        return _compute_level_profile(catalog_db, user_db, study_engine)

    @application.get("/api/stats/session-summary", response_model=SessionSummaryResponse)
    def get_session_summary(
        catalog_db: CatalogDBDep,
        user_db: UserDBDep,
        config_dep: ConfigDep,
    ) -> SessionSummaryResponse:
        return compute_session_summary(catalog_db, user_db, config_dep)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @application.get("/api/settings", response_model=SettingsOut)
    def get_settings(
        catalog_db: CatalogDBDep,
        user_db: UserDBDep,
        study_engine: StudyEngineDep,
    ) -> SettingsOut:
        return _build_settings_out(
            catalog_db, user_db, study_engine, user_db.get_settings()
        )

    @application.patch("/api/settings", response_model=SettingsOut)
    def patch_settings(
        payload: SettingsPatchRequest,
        catalog_db: CatalogDBDep,
        user_db: UserDBDep,
        study_engine: StudyEngineDep,
    ) -> SettingsOut:
        updates = payload.model_dump(exclude_none=True)
        try:
            updated = (
                user_db.update_settings(**updates)
                if updates
                else user_db.get_settings()
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _build_settings_out(catalog_db, user_db, study_engine, updated)

    # ------------------------------------------------------------------
    # JSON Backup Export / Import & Clear User Data
    # ------------------------------------------------------------------

    @application.get("/api/export")
    def export_backup(user_db: UserDBDep) -> JSONResponse:
        data = export_user_backup(user_db)
        return JSONResponse(content=data)

    @application.post("/api/import-backup", response_model=ImportBackupResponse)
    def import_backup(
        payload: dict[str, Any],
        user_db: UserDBDep,
    ) -> ImportBackupResponse:
        try:
            restored = import_user_backup(user_db, payload)
        except (ValueError, TypeError, KeyError, sqlite3.IntegrityError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ImportBackupResponse(ok=True, restored=restored)

    @application.post("/api/user-data/clear", response_model=ClearUserDataResponse)
    def clear_user_data(user_db: UserDBDep) -> ClearUserDataResponse:
        user_db.clear_all()
        return ClearUserDataResponse(ok=True)

    # ------------------------------------------------------------------
    # Optional Static Frontend SPA Serving (if frontend/dist is built)
    # ------------------------------------------------------------------

    dist_dir = _project_root() / "frontend" / "dist"
    index_html = dist_dir / "index.html"
    if dist_dir.is_dir() and index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found")
            resolved_root = dist_dir.resolve()
            candidate = (dist_dir / full_path).resolve()
            if (
                full_path
                and candidate.is_file()
                and resolved_root in candidate.parents
            ):
                return FileResponse(candidate)
            return FileResponse(index_html)

    return application


app = create_app()
