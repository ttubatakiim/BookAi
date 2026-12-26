from fastapi import Depends

from api.dependencies.auth import get_session_service
from api.dependencies.catalog import get_catalog

from api.session_service import SessionService

from src.catalog_service import CatalogService
from src.library_service import LibraryService


def get_library_service(
    sessions: SessionService = Depends(get_session_service),
    catalog: CatalogService = Depends(get_catalog)
):

    return LibraryService(
        sessions.db,
        catalog
    )
