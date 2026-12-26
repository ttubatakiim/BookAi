from pathlib import Path

import pandas as pd
import streamlit as st

from src.recommendation_service import MODEL_NAMES

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


def read_report(filename):

    path = REPORTS / filename

    if not path.exists():

        st.warning(f"Rapor bulunamadı: {filename}")
        return None

    return pd.read_csv(path)


def render_admin(auth, account, service, metadata):

    account = auth.require_admin(account["id"])

    with st.sidebar:

        st.title("BookAI Studio")

        st.caption(
            "Yönetim ve araştırma merkezi"
        )

        page = st.radio(
            "Yönetim",
            [
                "Genel Bakış",
                "Hesaplar",
                "Araştırma Kullanıcıları",
                "Kitap Kataloğu",
                "Model Yönetimi",
                "Model Laboratuvarı",
                "Deney Sonuçları",
                "Performans",
                "Sistem Testleri"
            ]
        )

        st.divider()

        st.write(account["display_name"])
        st.caption("Yönetici")

        if st.button("Oturumu kapat"):

            st.session_state.clear()
            st.rerun()

    if page == "Genel Bakış":

        st.title("Sistem genel bakış")

        with auth.db.connect() as conn:

            accounts = conn.execute(
                "SELECT COUNT(*) AS total FROM users"
            ).fetchone()["total"]

        a, b, c, d = st.columns(4)

        a.metric(
            "Araştırma kullanıcıları",
            f"{len(service.users):,}"
        )

        b.metric(
            "Kitap kataloğu",
            f"{len(metadata.books):,}"
        )

        c.metric("Uygulama hesapları", accounts)

        d.metric("Öneri modeli", len(MODEL_NAMES))

        st.subheader("Nihai algoritma karşılaştırması")

        data = read_report(
            "final_verification_results.csv"
        )

        if data is not None:

            st.bar_chart(
                data.set_index("model")[
                    ["ndcg@10"]
                ]
            )

            st.dataframe(
                data,
                hide_index=True,
                use_container_width=True
            )

    elif page == "Hesaplar":

        st.title("Uygulama hesapları")

        auth.require_admin(account["id"])

        with auth.db.connect() as conn:

            data = pd.read_sql_query(
                """
                SELECT id, username, display_name,
                       role, is_active, created_at
                FROM users
                ORDER BY id
                """,
                conn
            )

        st.dataframe(
            data,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Şifre ve şifre özeti bilgileri gösterilmez."
        )

    elif page == "Araştırma Kullanıcıları":

        st.title("Goodbooks-10k kullanıcıları")

        st.caption(
            "Araştırma profilleri, uygulama "
            "hesaplarından bağımsızdır."
        )

        user_id = int(st.number_input(
            "Araştırma kullanıcı ID",
            min_value=int(service.users.min()),
            max_value=int(service.users.max()),
            value=1
        ))

        profile = service.user_profile(user_id)

        st.json(profile)

        history = service.user_history(user_id)

        st.dataframe(
            metadata.enrich_history(history),
            hide_index=True,
            use_container_width=True
        )

    elif page == "Kitap Kataloğu":

        st.title("Katalog yönetimi")

        query = st.text_input(
            "Kitap veya yazar ara"
        )

        if query.strip():

            records = metadata.search(
                query, limit=100
            )

            st.dataframe(
                pd.DataFrame(records),
                hide_index=True,
                use_container_width=True
            )

        else:

            st.dataframe(
                metadata.books[
                    [
                        "book_id", "title", "authors",
                        "average_rating", "ratings_count"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

    elif page == "Model Yönetimi":

        st.title("Model yönetimi")

        current = auth.db.get_setting(
            "default_model",
            "adaptive_weighted_balanced"
        )

        st.write(
            "Kayıtlı varsayılan model:",
            MODEL_NAMES.get(current, current)
        )

        options = list(MODEL_NAMES)

        if current not in options:
            current = "adaptive_weighted_balanced"

        selected = st.selectbox(
            "Varsayılan model",
            options,
            index=options.index(current),
            format_func=lambda x: MODEL_NAMES[x]
        )

        if st.button("Ayarı kaydet", type="primary"):

            auth.require_admin(account["id"])

            with auth.db.connect() as conn:

                conn.execute(
                    """
                    UPDATE settings
                    SET value=?, updated_at=CURRENT_TIMESTAMP
                    WHERE key='default_model'
                    """,
                    (selected,)
                )

            st.success("Model tercihi kaydedildi.")

        st.caption(
            "Bu ayar akademik deneyleri değiştirmez. "
            "Yeni kullanıcı kişiselleştirmesi etkinleştirildiğinde "
            "okuyucu önerilerine bağlanacaktır."
        )

    elif page == "Model Laboratuvarı":

        st.title("Model Laboratuvarı")

        user_id = int(st.number_input(
            "Araştırma kullanıcı ID",
            min_value=int(service.users.min()),
            max_value=int(service.users.max()),
            value=1
        ))

        if st.button(
            "Modelleri karşılaştır",
            type="primary"
        ):

            results = service.compare_models(user_id)

            st.session_state["admin_comparison"] = (
                user_id, results
            )

        saved = st.session_state.get(
            "admin_comparison"
        )

        if saved and saved[0] == user_id:

            results = saved[1]

            summary = []

            for result in results:

                summary.append({
                    "Model": result["requested_model"],
                    "CF": result["cf_weight"],
                    "ALS": result["als_weight"],
                    "Gecikme (ms)": result["latency_ms"]
                })

            st.dataframe(
                pd.DataFrame(summary),
                hide_index=True,
                use_container_width=True
            )

            for result in results:

                with st.expander(
                    MODEL_NAMES[result["requested_model"]]
                ):

                    books = metadata.enrich_recommendations(
                        result
                    )["books"]

                    st.dataframe(
                        pd.DataFrame(books)[
                            [
                                "rank",
                                "title",
                                "authors",
                                "average_rating"
                            ]
                        ],
                        hide_index=True
                    )

        st.caption(
            "Anlık ölçümler kontrollü performans "
            "deneyi yerine geçmez."
        )

    elif page == "Deney Sonuçları":

        st.title("Akademik deneyler")

        files = {
            "Nihai karşılaştırma":
                "final_verification_results.csv",
            "İstatistiksel analiz":
                "final_statistical_analysis.csv",
            "Kullanıcı grupları":
                "final_statistical_groups.csv",
            "Hiperparametre optimizasyonu":
                "als_hyperparameter_results.csv"
        }

        selected = st.selectbox(
            "Deney raporu",
            list(files)
        )

        data = read_report(files[selected])

        if data is not None:

            st.dataframe(
                data,
                hide_index=True,
                use_container_width=True
            )

    elif page == "Performans":

        st.title("Performans ve kaynak analizi")

        perf = read_report(
            "performance_benchmark_summary.csv"
        )

        if perf is not None:

            st.bar_chart(
                perf.set_index("model")[
                    ["mean_latency_ms", "p95_latency_ms"]
                ]
            )

            st.dataframe(
                perf,
                hide_index=True,
                use_container_width=True
            )

        resources = read_report(
            "performance_benchmark_resources.csv"
        )

        if resources is not None:

            st.dataframe(
                resources,
                hide_index=True,
                use_container_width=True
            )

        st.caption(
            "RSS değerleri anlık süreç belleği ölçümleridir."
        )

    elif page == "Sistem Testleri":

        st.title("Yazılım doğrulama")

        a, b, c = st.columns(3)

        a.metric("Birim testleri", "130/130")
        b.metric("Servis regresyonu", "702/702")
        c.metric("Veri doğrulaması", "30/30")

        st.caption("Son doğrulanmış test çalıştırmaları")

        for filename in [
            "final_verification_checks.csv",
            "recommendation_service_verification.csv"
        ]:

            data = read_report(filename)

            if data is not None:

                st.dataframe(
                    data,
                    hide_index=True,
                    use_container_width=True
                )
