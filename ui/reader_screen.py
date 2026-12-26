import streamlit as st
import html


def render_books(books, columns=5):

    if not books:
        st.info("Gösterilecek kitap bulunamadı.")
        return

    for offset in range(0, len(books), columns):

        grid = st.columns(columns, gap="medium")

        for col, book in zip(
            grid, books[offset:offset + columns]
        ):

            with col:

                image = book.get("image_url")

                if image:
                    st.image(image, width=130)
                else:
                    st.caption("Kapak mevcut değil")

                st.markdown(
                    "**" + book["title"] + "**"
                )

                st.caption(book["authors"])

                st.write(
                    f"★ {book['average_rating']:.2f}"
                )

                if book["publication_year"] is not None:
                    st.caption(
                        str(book["publication_year"])
                    )

                st.link_button(
                    "Kitabı incele",
                    book["goodreads_url"],
                    use_container_width=True
                )


def render_reader(auth, account, service, metadata):

    account = auth.require_user(account["id"])

    if account["role"] != "USER":
        st.error("Okuyucu hesabı gereklidir.")
        st.stop()

    brand, user_col, logout_col = st.columns(
        [5, 2, 1]
    )

    with brand:
        st.markdown(
            '<div class="bookai-brand">bookai.</div>',
            unsafe_allow_html=True
        )

    with user_col:
        st.write(account["display_name"])

    with logout_col:

        if st.button("Çıkış", key="reader_logout"):
            st.session_state.clear()
            st.rerun()

    page = st.radio(
        "Navigasyon",
        ["Keşfet", "Kitap Ara", "Kütüphanem", "Profilim"],
        horizontal=True,
        label_visibility="collapsed",
        key="reader_navigation"
    )

    st.divider()

    if page == "Keşfet":

        name = html.escape(
            account["display_name"]
        )

        st.markdown(f"""
        <div class="reader-hero">
            <p style="font-size:12px;letter-spacing:2px;">
                BOOKAI / KEŞFET
            </p>
            <h1>Merhaba, {name}.</h1>
            <p>Bir sonraki kitabınızı keşfedin.</p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Okumaya nereden başlamalı?")

        st.caption(
            "Yeni okuyucular için popüler kitap seçkisi."
        )

        unknown_id = int(service.users.max()) + 1

        result = service.recommend(
            unknown_id,
            model="adaptive_weighted_balanced",
            k=10
        )

        enriched = metadata.enrich_recommendations(
            result
        )

        render_books(enriched["books"])

    elif page == "Kitap Ara":

        st.title("Kitap kataloğu")

        query = st.text_input(
            "Kitap veya yazar ara",
            placeholder="Jane Austen, Harry Potter..."
        )

        if query.strip():

            books = metadata.search(
                query, limit=25
            )

            st.caption(
                f"{len(books)} sonuç"
            )

        else:

            books = metadata.popular_books(10)

            st.caption(
                "Goodreads puanlama sayısına göre "
                "popüler kitaplar."
            )

        render_books(books)

    elif page == "Kütüphanem":

        st.title("Kişisel kütüphanem")

        with auth.db.connect() as conn:

            rows = conn.execute(
                """
                SELECT book_id, status, is_favorite
                FROM library
                WHERE user_id = ?
                ORDER BY updated_at DESC
                """,
                (account["id"],)
            ).fetchall()

        if rows:

            books = metadata.get_books(
                [row["book_id"] for row in rows]
            )

            render_books(books)

        else:

            st.info(
                "Kütüphanenizde henüz kitap bulunmuyor. "
                "Kitap ekleme özelliği sonraki sürümde etkinleşecek."
            )

    elif page == "Profilim":

        st.title("Hesabım")

        st.write(
            "Ad:", account["display_name"]
        )

        st.write(
            "Kullanıcı adı:", account["username"]
        )

        st.write(
            "Üyelik tarihi:", account["created_at"]
        )

        with auth.db.connect() as conn:

            count = conn.execute(
                """
                SELECT COUNT(*) AS total
                FROM library
                WHERE user_id = ?
                """,
                (account["id"],)
            ).fetchone()["total"]

        st.metric(
            "Kütüphanemdeki kitaplar",
            count
        )
