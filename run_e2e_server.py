from pathlib import Path
from tempfile import TemporaryDirectory

import uvicorn

from api.main import app
from api.dependencies.auth import get_session_service
from api.session_service import SessionService

from src.database import Database
from src.auth_service import AuthService


TEST_PASSWORD = "BookAI-E2E-Only-2026!"


def main():

    with TemporaryDirectory(
        prefix="bookai-e2e-"
    ) as temp:

        db = Database(
            Path(temp) / "e2e.db"
        )

        auth = AuthService(db)

        auth.bootstrap_admin(
            "e2eadmin",
            "E2E Administrator",
            TEST_PASSWORD
        )

        auth.register(
            "e2ereader",
            "E2E Reader",
            TEST_PASSWORD
        )

        auth.register(
            "e2estatus",
            "E2E Status Reader",
            TEST_PASSWORD
        )

        sessions = SessionService(auth)

        app.dependency_overrides[
            get_session_service
        ] = lambda: sessions

        print("BOOKAI E2E SERVER")
        print("Temporary test database:", db.path)

        try:

            uvicorn.run(
                app,
                host="127.0.0.1",
                port=8001
            )

        finally:

            app.dependency_overrides.pop(
                get_session_service,
                None
            )


if __name__ == "__main__":
    main()