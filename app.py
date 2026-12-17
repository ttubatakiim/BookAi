from pathlib import Path
import time

import streamlit as st

from src.auth_service import AuthService
from src.recommendation_service import RecommendationService
from src.book_metadata import BookMetadataService

from ui.auth_screen import render_auth
from ui.reader_screen import render_reader
from ui.admin_screen import render_admin


ROOT = Path(__file__).resolve().parent

SESSION_TIMEOUT = 30 * 60


st.set_page_config(
    page_title="BookAI",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource(show_spinner=False)
def load_auth():

    return AuthService()


@st.cache_resource(show_spinner=False)
def load_services():

    service = RecommendationService.from_reports(
        ROOT / "reports"
    )

    metadata = BookMetadataService.from_csv(
        ROOT / "data/raw/books.csv"
    )

    if not set(service.books) <= set(metadata.books.index):
        raise ValueError("Catalog alignment failed.")

    return service, metadata


def apply_style(name):

    path = ROOT / "assets" / f"{name}.css"

    if path.exists():

        css = path.read_text(encoding="utf-8-sig")

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )


def main():

    auth = load_auth()

    account_id = st.session_state.get(
        "account_id"
    )

    if account_id is None:

        apply_style("auth")
        render_auth(auth)
        return

    now = time.monotonic()

    last_activity = st.session_state.get(
        "last_activity", 0
    )

    if now - last_activity > SESSION_TIMEOUT:

        st.session_state.clear()
        st.rerun()

    try:

        account = auth.require_user(account_id)

    except PermissionError:

        st.session_state.clear()
        st.rerun()

    st.session_state["last_activity"] = now

    try:

        with st.spinner("Kütüphane hazırlanıyor..."):

            service, metadata = load_services()

    except Exception:

        st.error(
            "Veri veya eğitilmiş model dosyaları yüklenemedi."
        )

        st.stop()

    if account["role"] == "ADMIN":

        auth.require_admin(account["id"])

        apply_style("admin")

        render_admin(
            auth, account, service, metadata
        )

    elif account["role"] == "USER":

        apply_style("reader")

        render_reader(
            auth, account, service, metadata
        )

    else:

        st.session_state.clear()
        st.error("Geçersiz hesap rolü.")
        st.stop()


if __name__ == "__main__":
    main()
