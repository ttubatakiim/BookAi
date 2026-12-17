from pathlib import Path

import pandas as pd
import streamlit as st

from src.book_metadata import BookMetadataService
from src.recommendation_service import (
    RecommendationService,
    MODEL_NAMES,
    DEFAULT_MODEL
)


ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="BookAI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid #80808033;
}
[data-testid="stMetric"] {
    border: 1px solid #80808033;
    border-radius: 12px;
    padding: 16px;
}
.stButton button {
    border-radius: 9px;
    min-height: 42px;
}
h1, h2, h3 {
    letter-spacing: -0.5px;
}
</style>
""", unsafe_allow_html=True)


SHORT_NAMES = {
    "cosine_cf": "Cosine CF",
    "implicit_als": "Implicit ALS",
    "adaptive_hybrid": "Adaptive Hybrid",
    "weighted_hybrid": "Weighted Hybrid",
    "adaptive_weighted_balanced": "Balanced",
    "adaptive_weighted_optimized": "Optimized",
    "popularity": "Popülerlik"
}


DESCRIPTIONS = {
    "cosine_cf":
        "Benzer kullanıcıların olumlu puanlamalarına dayanır.",
    "implicit_als":
        "Kullanıcı ve kitapların gizli faktörlerini kullanır.",
    "adaptive_hybrid":
        "Etkileşim sayısına göre CF veya ALS seçer.",
    "weighted_hybrid":
        "CF ve ALS sıralamalarını sabit ağırlıklarla birleştirir.",
    "adaptive_weighted_balanced":
        "Az etkileşimli kullanıcılar için CF ağırlığını artırır.",
    "adaptive_weighted_optimized":
        "Validation sonuçlarına göre seçilmiş adaptif ağırlıkları kullanır."
}


@st.cache_resource(show_spinner=False)
def load_services():

    recommendation = RecommendationService.from_reports(
        reports_dir=REPORTS
    )

    metadata = BookMetadataService.from_csv(
        ROOT / "data/raw/books.csv"
    )

    if not set(recommendation.books) <= set(
        metadata.books.index
    ):
        raise ValueError("Kitap katalogları eşleşmiyor.")

    return recommendation, metadata


@st.cache_data(show_spinner=False)
def load_report(filename):

    path = REPORTS / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


def format_number(value):

    return f"{int(value):,}".replace(",", ".")


def model_label(model):

    return SHORT_NAMES.get(model, model)


def render_book(book, show_rank=True):

    with st.container(border=True):

        if show_rank and "rank" in book:
            st.caption(f"#{book['rank']} · Öneri")

        image_col, info_col = st.columns(
            [1, 2]
        )

        with image_col:

            image = book.get("image_url")

            if image:

                try:
                    st.image(image, width=100)
                except Exception:
                    st.caption("Kapak mevcut değil")

            else:
                st.caption("📕 Kapak mevcut değil")

        with info_col:

            st.markdown(
                "**" + book["title"] + "**"
            )

            st.caption(book["authors"])

            st.write(
                f"⭐ {book['average_rating']:.2f} / 5"
            )

            year = book.get("publication_year")

            if year is not None:
                st.caption(f"Yayın yılı: {year}")

            st.caption(
                format_number(
                    book["ratings_count"]
                ) + " puanlama"
            )

        st.link_button(
            "Goodreads'de incele",
            book["goodreads_url"],
            use_container_width=True
        )


def render_books(books, columns=2, show_rank=True):

    if not books:

        st.info("Gösterilecek kitap bulunamadı.")
        return

    for offset in range(
        0, len(books), columns
    ):

        grid = st.columns(columns)

        for col, book in zip(
            grid,
            books[offset:offset + columns]
        ):

            with col:

                render_book(
                    book,
                    show_rank=show_rank
                )


def render_weights(result):

    cf = result["cf_weight"]
    als = result["als_weight"]

    if cf is None:

        st.info(
            "Bu kullanıcı için eğitim geçmişi bulunmuyor. "
            "Popülerlik tabanlı öneriler gösteriliyor."
        )

        return

    left, right = st.columns(2)

    left.metric(
        "Cosine CF ağırlığı",
        f"%{cf * 100:.0f}"
    )

    right.metric(
        "Implicit ALS ağırlığı",
        f"%{als * 100:.0f}"
    )

    st.progress(float(cf))

    st.caption(
        "Çubuk, sıralama birleştirmesinde kullanılan "
        "CF ağırlığını gösterir."
    )


try:

    with st.spinner(
        "BookAI öneri motoru hazırlanıyor..."
    ):

        service, metadata = load_services()

except Exception as exc:

    st.error(
        "BookAI başlatılamadı. Veri dosyalarını ve "
        "eğitilmiş ALS faktörlerini kontrol edin."
    )

    st.exception(exc)
    st.stop()


# Sidebar

with st.sidebar:

    st.title("📚 BookAI")

    st.caption(
        "Akıllı Kitap Öneri Sistemi"
    )

    st.divider()

    page = st.radio(
        "Menü",
        [
            "Keşfet",
            "Kitap Ara",
            "Profilim",
            "Model Laboratuvarı",
            "Akademik Bulgular",
            "Proje Hakkında"
        ]
    )

    st.divider()

    mode = st.radio(
        "Kullanıcı türü",
        [
            "Mevcut kullanıcı",
            "Yeni kullanıcı"
        ]
    )

    if mode == "Mevcut kullanıcı":

        user_id = int(
            st.number_input(
                "Kullanıcı ID",
                min_value=int(service.users.min()),
                max_value=int(service.users.max()),
                value=1,
                step=1
            )
        )

        if user_id not in service.user_index:
            st.warning("Kullanıcı katalogda bulunamadı.")

    else:

        user_id = int(service.users.max()) + 1

    profile = service.user_profile(user_id)

    st.metric(
        "Eğitim etkileşimi",
        profile["interaction_count"]
    )

    st.caption(
        "Kullanıcı grubu: " + profile["group"]
    )

    st.divider()

    st.caption("BookAI · Araştırma prototipi")

    st.link_button(
        "GitHub",
        "https://github.com/ttubatakiim/BookAi",
        use_container_width=True
    )


# Discover

if page == "Keşfet":

    st.title("Bir sonraki kitabınızı keşfedin.")

    st.caption(
        "İşbirlikçi filtreleme ve matris faktörizasyonu "
        "destekli kişiselleştirilmiş kitap önerileri."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Kitap kataloğu",
        format_number(len(metadata.books))
    )

    b.metric(
        "Kullanıcı",
        format_number(len(service.users))
    )

    c.metric("Öneri modeli", len(MODEL_NAMES))

    st.divider()

    options = list(MODEL_NAMES)

    model = st.selectbox(
        "Öneri algoritması",
        options,
        index=options.index(DEFAULT_MODEL),
        format_func=lambda x: MODEL_NAMES[x]
    )

    st.caption(DESCRIPTIONS[model])

    result = service.recommend(
        user_id,
        model=model,
        k=10
    )

    result = metadata.enrich_recommendations(
        result
    )

    a, b, c = st.columns(3)

    a.metric(
        "Etkileşim sayısı",
        result["interaction_count"]
    )

    b.metric(
        "Öneri sayısı",
        len(result["books"])
    )

    c.metric(
        "Hesaplama süresi",
        f"{result['latency_ms']:.2f} ms"
    )

    with st.expander(
        "Model nasıl karar verdi?"
    ):

        st.write(
            "Seçilen algoritma:",
            MODEL_NAMES[model]
        )

        st.write(
            "Uygulanan yöntem:",
            model_label(
                result["effective_model"]
            )
        )

        render_weights(result)

    st.subheader("Sizin için seçilen kitaplar")

    st.caption(
        "Sıralama öneri motoruna aittir. "
        "Yıldız puanları genel Goodreads değerlendirmeleridir."
    )

    render_books(result["books"])


# Book Search

elif page == "Kitap Ara":

    st.title("Kitap kataloğu")

    query = st.text_input(
        "Kitap adı veya yazar",
        placeholder="Örn. Jane Austen, Harry Potter"
    )

    if query.strip():

        results = metadata.search(
            query, limit=20
        )

        st.caption(
            f"{len(results)} sonuç gösteriliyor."
        )

    else:

        st.subheader("Popüler kitaplar")

        st.caption(
            "Goodreads puanlama sayısına göre sıralanmıştır."
        )

        results = metadata.popular_books(
            limit=10
        )

    render_books(
        results,
        show_rank=False
    )


# User Profile

elif page == "Profilim":

    st.title("Kullanıcı profili")

    st.caption(f"Kullanıcı ID: {user_id}")

    if not profile["known_user"]:

        st.info(
            "Yeni kullanıcı modundasınız. "
            "Henüz eğitim etkileşim geçmişi yok."
        )

    else:

        a, b, c, d = st.columns(4)

        a.metric(
            "Etkileşim",
            profile["interaction_count"]
        )

        average = profile["average_rating"]

        b.metric(
            "Ortalama puan",
            f"{average:.2f}" if average is not None else "-"
        )

        c.metric(
            "Olumlu puanlama",
            profile["positive_ratings"]
        )

        d.metric(
            "Grup",
            profile["group"]
        )

        history = service.user_history(
            user_id
        )

        if not history.empty:

            st.subheader("Puanlama dağılımı")

            counts = (
                history.rating.value_counts()
                .reindex([1, 2, 3, 4, 5], fill_value=0)
                .sort_index()
            )

            st.bar_chart(counts)

            st.subheader("Kitap geçmişi")

            enriched = metadata.enrich_history(
                history
            )

            st.dataframe(
                enriched[
                    [
                        "title",
                        "authors",
                        "rating",
                        "average_rating"
                    ]
                ].rename(columns={
                    "title": "Kitap",
                    "authors": "Yazar",
                    "rating": "Kullanıcı puanı",
                    "average_rating": "Goodreads puanı"
                }),
                hide_index=True,
                use_container_width=True
            )

        st.caption(
            "Yalnızca eğitim kümesindeki etkileşimler gösterilir."
        )


# Model Laboratory

elif page == "Model Laboratuvarı":

    st.title("Model Laboratuvarı")

    st.caption(
        "Aynı kullanıcı için altı algoritmanın "
        "anlık önerilerini karşılaştırın."
    )

    if st.button(
        "Altı modeli karşılaştır",
        type="primary"
    ):

        with st.spinner("Öneriler hesaplanıyor..."):

            results = service.compare_models(
                user_id, k=10
            )

            results = [
                metadata.enrich_recommendations(r)
                for r in results
            ]

        st.session_state["comparison"] = {
            "user_id": user_id,
            "results": results
        }

    cached = st.session_state.get(
        "comparison"
    )

    if cached and cached["user_id"] == user_id:

        results = cached["results"]

        summary = []

        for result in results:

            summary.append({
                "Model":
                    model_label(
                        result["requested_model"]
                    ),
                "Uygulanan yöntem":
                    model_label(
                        result["effective_model"]
                    ),
                "CF ağırlığı":
                    result["cf_weight"],
                "ALS ağırlığı":
                    result["als_weight"],
                "Gecikme (ms)":
                    round(result["latency_ms"], 3)
            })

        summary = pd.DataFrame(summary)

        st.dataframe(
            summary,
            hide_index=True,
            use_container_width=True
        )

        st.bar_chart(
            summary.set_index("Model")[
                "Gecikme (ms)"
            ]
        )

        tabs = st.tabs([
            model_label(
                r["requested_model"]
            )
            for r in results
        ])

        for tab, result in zip(
            tabs, results
        ):

            with tab:

                render_weights(result)

                render_books(
                    result["books"]
                )

        st.caption(
            "Bu süreler tekil canlı servis ölçümleridir; "
            "kontrollü benchmark sonuçları değildir."
        )

    else:

        st.info(
            "Karşılaştırmayı başlatmak için butona tıklayın."
        )


# Academic Results

elif page == "Akademik Bulgular":

    st.title("Akademik deney sonuçları")

    st.caption(
        "Goodbooks-10k üzerinde gerçekleştirilen "
        "doğrulanmış çevrimdışı değerlendirmeler."
    )

    a, b, c, d = st.columns(4)

    a.metric("Test kullanıcısı", "53.344")
    b.metric("Model varyantı", "12")
    c.metric("En iyi NDCG@10", "0.304261")
    d.metric("Veri doğrulaması", "30/30")

    accuracy_tab, stats_tab, perf_tab, verify_tab = st.tabs([
        "Doğruluk",
        "İstatistiksel analiz",
        "Performans",
        "Yazılım doğrulama"
    ])

    with accuracy_tab:

        result = load_report(
            "final_verification_results.csv"
        )

        if result is not None:

            result = result.copy()

            result["model"] = result.model.map(
                model_label
            )

            st.subheader("Top-10 doğruluk metrikleri")

            st.bar_chart(
                result.set_index("model")[
                    [
                        "precision@10",
                        "recall@10",
                        "ndcg@10"
                    ]
                ]
            )

            st.dataframe(
                result[
                    [
                        "model",
                        "precision@10",
                        "recall@10",
                        "ndcg@10",
                        "catalog_coverage"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

            st.subheader("Katalog kapsamı")

            coverage = result.set_index("model")[
                "catalog_coverage"
            ] * 100

            st.bar_chart(coverage)

        else:

            st.warning("Sonuç dosyası bulunamadı.")

    with stats_tab:

        stats = load_report(
            "final_statistical_ndcg.csv"
        )

        if stats is not None:

            st.subheader(
                "Optimized modelinin NDCG farkları"
            )

            st.dataframe(
                stats[
                    [
                        "comparator",
                        "mean_difference",
                        "ci95_lower",
                        "ci95_upper",
                        "paired_t_pvalue_holm",
                        "cohen_dz"
                    ]
                ],
                hide_index=True,
                use_container_width=True
            )

            st.info(
                "Beş genel NDCG karşılaştırması Holm düzeltmesi "
                "sonrasında anlamlıdır. Balanced ile farkın "
                "pratik etki büyüklüğü çok küçüktür."
            )

            st.caption(
                "Sıfır görünen p-değerleri sayısal "
                "gösterim sınırından kaynaklanabilir."
            )

        else:

            st.warning("İstatistik dosyası bulunamadı.")

    with perf_tab:

        perf = load_report(
            "performance_benchmark_summary.csv"
        )

        if perf is not None:

            perf = perf.copy()

            perf["model"] = perf.model.map(
                model_label
            )

            st.subheader("Gecikme ölçümleri (ms)")

            st.bar_chart(
                perf.set_index("model")[
                    [
                        "mean_latency_ms",
                        "median_latency_ms",
                        "p95_latency_ms"
                    ]
                ]
            )

            st.dataframe(
                perf,
                hide_index=True,
                use_container_width=True
            )

            st.caption(
                "256 kullanıcı, 3 tekrar, CPU tabanlı "
                "ölçüm. Ağ ve arayüz gecikmeleri hariçtir."
            )

        resources = load_report(
            "performance_benchmark_resources.csv"
        )

        if resources is not None:

            r = resources.iloc[0]

            a, b, c = st.columns(3)

            a.metric(
                "Son RSS",
                f"{r['final_rss_mb']:.2f} MiB"
            )

            b.metric(
                "ALS faktör dosyası",
                f"{r['als_factor_file_mb']:.2f} MiB"
            )

            c.metric(
                "CSR matris",
                f"{r['csr_matrix_mb']:.2f} MiB"
            )

            st.caption(
                "RSS anlık süreç belleğidir, tepe bellek değildir."
            )

    with verify_tab:

        a, b, c = st.columns(3)

        a.metric("Birim testi", "96/96")
        b.metric("Servis regresyonu", "702/702")
        c.metric("Doğrulanan öneri", "3.200.640")

        checks = load_report(
            "final_verification_checks.csv"
        )

        if checks is not None:

            st.dataframe(
                checks,
                hide_index=True,
                use_container_width=True
            )

        regression = load_report(
            "recommendation_service_verification.csv"
        )

        if regression is not None:

            st.subheader(
                "Canlı servis sıralama regresyonu"
            )

            st.dataframe(
                regression,
                hide_index=True,
                use_container_width=True
            )


# About

elif page == "Proje Hakkında":

    st.title("BookAI hakkında")

    st.write(
        "BookAI, kullanıcıların kitap puanlama geçmişlerinden "
        "yararlanarak kişiselleştirilmiş öneriler üreten "
        "akademik bir araştırma prototipidir."
    )

    st.subheader("Kullanılan algoritmalar")

    for model, description in DESCRIPTIONS.items():

        with st.expander(MODEL_NAMES[model]):

            st.write(description)

    st.subheader("Sistem mimarisi")

    st.code(
        "Streamlit Interface\n"
        "        |\n"
        "RecommendationService + BookMetadataService\n"
        "        |\n"
        "Cosine CF / Implicit ALS / Weighted RRF\n"
        "        |\n"
        "Goodbooks-10k + Pretrained ALS Factors",
        language="text"
    )

    st.subheader("Değerlendirme protokolü")

    st.write(
        "Kullanıcı bazında eğitim, doğrulama ve test ayrımı; "
        "4 ve üzeri puanların ilgili kabul edilmesi; "
        "Precision@10, Recall@10 ve NDCG@10 ölçümleri."
    )

    st.subheader("Araştırmanın sınırlılıkları")

    st.write(
        "- Veri seti sınırlı bir kitap kataloğunu temsil eder.\n"
        "- Test kümesi önceki keşifsel deneylerde incelenmiştir.\n"
        "- Düşük etkileşimli test kullanıcılarının sayısı azdır.\n"
        "- Gerçek yeni kullanıcı başarısı deneysel olarak ölçülmemiştir.\n"
        "- Kapak görselleri harici bağlantılara bağlıdır."
    )

    st.subheader("Kaynak kod ve veri seti")

    st.link_button(
        "BookAI GitHub",
        "https://github.com/ttubatakiim/BookAi"
    )

    st.link_button(
        "Goodbooks-10k",
        "https://github.com/zygmuntz/goodbooks-10k"
    )


st.divider()

st.caption(
    "BookAI · Tuba Takım · 2026 · Akademik araştırma prototipi"
)
