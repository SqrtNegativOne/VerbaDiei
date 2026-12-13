"""Dependency container wiring databases, study engine, and services."""

from __future__ import annotations

from dataclasses import dataclass

from verbadiei.config import AppConfig, load_config
from verbadiei.db.catalog_schema import CatalogDB
from verbadiei.db.seed_catalog import build_seed_catalog
from verbadiei.db.user_schema import UserDB
from verbadiei.engine.scheduler import StudyEngine
from verbadiei.services.images import ImageService
from verbadiei.services.importer import ImportService


@dataclass
class AppContainer:
    """Runtime dependency container attached to the FastAPI application."""

    config: AppConfig
    catalog_db: CatalogDB
    user_db: UserDB
    study_engine: StudyEngine
    image_service: ImageService
    import_service: ImportService

    def close(self) -> None:
        """Close underlying SQLite connections cleanly."""
        try:
            self.user_db.close()
        finally:
            self.catalog_db.close()


def create_container(config: AppConfig | None = None) -> AppContainer:
    """Instantiate the full runtime container, seeding a local catalog if absent."""
    cfg = config if config is not None else load_config()
    cfg.ensure_directories()

    if not cfg.catalog_db_path.exists():
        build_seed_catalog(cfg.catalog_db_path)

    catalog_db = CatalogDB(cfg.catalog_db_path, read_only=True)
    user_db = UserDB(cfg.user_db_path)
    study_engine = StudyEngine(catalog_db=catalog_db, user_db=user_db, config=cfg)
    image_service = ImageService(catalog_db=catalog_db, config=cfg)
    import_service = ImportService(catalog_db=catalog_db, user_db=user_db)

    return AppContainer(
        config=cfg,
        catalog_db=catalog_db,
        user_db=user_db,
        study_engine=study_engine,
        image_service=image_service,
        import_service=import_service,
    )
