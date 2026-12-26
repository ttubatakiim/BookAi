import time
import streamlit as st


def render_auth(auth):

    left, right = st.columns([1, 1], gap="large")

    with left:

        st.markdown(
            '<div class="bookai-brand">bookai.</div>',
            unsafe_allow_html=True
        )

        st.subheader("Kütüphanenize hoş geldiniz.")

        login_tab, register_tab = st.tabs([
            "Giriş yap",
            "Hesap oluştur"
        ])

        with login_tab:

            with st.form("login_form", clear_on_submit=True):

                username = st.text_input("Kullanıcı adı")

                password = st.text_input(
                    "Şifre", type="password"
                )

                submit = st.form_submit_button(
                    "Giriş yap",
                    type="primary",
                    use_container_width=True
                )

            if submit:

                now = time.monotonic()

                if now < st.session_state.get(
                    "login_block_until", 0
                ):

                    st.warning(
                        "Çok fazla başarısız deneme. "
                        "Bir dakika sonra tekrar deneyin."
                    )

                else:

                    account = auth.authenticate(
                        username, password
                    )

                    if account:

                        st.session_state.clear()

                        st.session_state["account_id"] = (
                            account["id"]
                        )

                        st.session_state["last_activity"] = now

                        st.rerun()

                    else:

                        failures = (
                            st.session_state.get(
                                "login_failures", 0
                            ) + 1
                        )

                        st.session_state[
                            "login_failures"
                        ] = failures

                        if failures >= 5:

                            st.session_state[
                                "login_block_until"
                            ] = now + 60

                            st.session_state[
                                "login_failures"
                            ] = 0

                        st.error(
                            "Kullanıcı adı veya şifre hatalı."
                        )

        with register_tab:

            with st.form(
                "register_form",
                clear_on_submit=True
            ):

                name = st.text_input("Adınız")

                username = st.text_input(
                    "Kullanıcı adı"
                )

                password = st.text_input(
                    "Şifre",
                    type="password",
                    help="En az 12 karakter."
                )

                confirm = st.text_input(
                    "Şifre tekrar",
                    type="password"
                )

                submit = st.form_submit_button(
                    "Hesap oluştur",
                    type="primary",
                    use_container_width=True
                )

            if submit:

                if password != confirm:

                    st.error("Şifreler eşleşmiyor.")

                else:

                    try:

                        account = auth.register(
                            username,
                            name,
                            password
                        )

                        st.session_state.clear()

                        st.session_state["account_id"] = (
                            account["id"]
                        )

                        st.session_state["last_activity"] = (
                            time.monotonic()
                        )

                        st.rerun()

                    except ValueError as exc:

                        st.error(str(exc))

    with right:

        st.markdown("""
        <div class="auth-editorial">
            <p style="letter-spacing:3px;font-size:12px;">
                BOOKAI / OKUMA KÜTÜPHANESİ
            </p>
            <h2>Her kitap,<br>yeni bir dünya.</h2>
            <p>
                Yeni kitaplar keşfedin,
                kişisel kütüphanenizi oluşturun
                ve okuma yolculuğunuzu takip edin.
            </p>
            <hr style="opacity:.3;margin:40px 0;">
            <p style="font-size:14px;">
                10.000 kitaplık keşif alanı
            </p>
        </div>
        """, unsafe_allow_html=True)
