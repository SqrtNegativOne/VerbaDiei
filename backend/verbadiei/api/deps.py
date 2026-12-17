"""FastAPI dependency injection providers and runtime resource container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Query, Request

from verbadiei.config import AppConfig, load_config
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.scheduler import StudyEngine
from verbadiei.services.definitions import DefinitionEnrichmentService
from verbadiei.services.images import ImageService
from verbadiei.services.importer import ImportService
from verbadiei.services.profiles import ProfileManager


@dataclass
class AppRuntime:
    """App-scoped shared singletons + multi-profile registry attached to ``app.state``."""

    config: AppConfig
    catalog_db: CatalogDB
    image_service: ImageService
    definition_service: DefinitionEnrichmentService
    profile_manager: ProfileManager

    @property
    def user_db(self) -> UserDB:
        """Default profile UserDB (compatibility accessor for scripts/tests)."""
        return self.profile_manager.get_user_db()

    @property
    def study_engine(self) -> StudyEngine:
        """Default profile StudyEngine (compatibility accessor for scripts/tests)."""
        return self.profile_manager.get_study_engine()

    @property
    def import_service(self) -> ImportService:
        """Default profile ImportService (compatibility accessor for scripts/tests)."""
        return self.profile_manager.get_import_service()

    def close(self) -> None:
        """Close worker pools, all open profile UserDBs, and the shared CatalogDB cleanly."""
        try:
            self.image_service.close()
        finally:
            try:
                self.profile_manager.close()
            finally:
                self.catalog_db.close()


# Backwards-compatible alias
AppContainer = AppRuntime


def create_runtime(config: AppConfig | None = None) -> AppRuntime:
    """Instantiate app-scoped singletons, seeding a local catalog if absent."""
    cfg = config if config is not None else load_config()
    cfg.ensure_directories()

    if not cfg.catalog_db_path.exists():
        build_seed_catalog(cfg.catalog_db_path)

    catalog_db = CatalogDB(cfg.catalog_db_path, read_only=True)
    image_service = ImageService(catalog_db=catalog_db, config=cfg)
    definition_service = DefinitionEnrichmentService(config=cfg)
    profile_manager = ProfileManager(config=cfg, catalog_db=catalog_db)

    return AppRuntime(
        config=cfg,
        catalog_db=catalog_db,
        image_service=image_service,
        definition_service=definition_service,
        profile_manager=profile_manager,
    )


# Backwards-compatible alias
create_container = create_runtime


# ---------------------------------------------------------------------------
# FastAPI Dependency Providers (composable & overridable via dependency_overrides)
# ---------------------------------------------------------------------------


def get_runtime(request: Request) -> AppRuntime:
    runtime: AppRuntime | None = getattr(request.app.state, "container", None)
    if runtime is None:
        cfg: AppConfig | None = getattr(request.app.state, "config", None)
        runtime = create_runtime(cfg)
        request.app.state.container = runtime
    return runtime


RuntimeDep = Annotated[AppRuntime, Depends(get_runtime)]


def get_config(runtime: RuntimeDep) -> AppConfig:
    return runtime.config


def get_catalog_db(runtime: RuntimeDep) -> CatalogDB:
    return runtime.catalog_db


def get_image_service(runtime: RuntimeDep) -> ImageService:
    return runtime.image_service


def get_definition_service(runtime: RuntimeDep) -> DefinitionEnrichmentService:
    return runtime.definition_service


def get_profile_manager(runtime: RuntimeDep) -> ProfileManager:
    return runtime.profile_manager


ConfigDep = Annotated[AppConfig, Depends(get_config)]
CatalogDBDep = Annotated[CatalogDB, Depends(get_catalog_db)]
ImageServiceDep = Annotated[ImageService, Depends(get_image_service)]
DefinitionServiceDep = Annotated[
    DefinitionEnrichmentService, Depends(get_definition_service)
]
ProfileManagerDep = Annotated[ProfileManager, Depends(get_profile_manager)]


def get_active_profile_id(
    profiles: ProfileManagerDep,
    x_profile_id: Annotated[str | None, Header(alias="X-Profile-Id")] = None,
    profile: Annotated[str | None, Query()] = None,
) -> str:
    """Resolve the active user profile from ``X-Profile-Id`` header or ``?profile=``."""
    requested = x_profile_id if x_profile_id is not None else profile
    try:
        return profiles.resolve_profile_id(requested)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


ActiveProfileIdDep = Annotated[str, Depends(get_active_profile_id)]


def get_user_db(
    profile_id: ActiveProfileIdDep,
    profiles: ProfileManagerDep,
) -> UserDB:
    return profiles.get_user_db(profile_id)


def get_study_engine(
    profile_id: ActiveProfileIdDep,
    profiles: ProfileManagerDep,
) -> StudyEngine:
    return profiles.get_study_engine(profile_id)


def get_import_service(
    profile_id: ActiveProfileIdDep,
    profiles: ProfileManagerDep,
) -> ImportService:
    return profiles.get_import_service(profile_id)


UserDBDep = Annotated[UserDB, Depends(get_user_db)]
StudyEngineDep = Annotated[StudyEngine, Depends(get_study_engine)]
ImportServiceDep = Annotated[ImportService, Depends(get_import_service)]
