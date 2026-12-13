import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. KONFIGURASI HALAMAN & GAYA VISUAL F1
# ==========================================
st.set_page_config(
    page_title="F1 Sentiment Intelligence Dashboard",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .metric-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-left: 4px solid #E10600;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .tweet-pos {
        background-color: rgba(34, 197, 94, 0.10);
        border-left: 4px solid #22C55E;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .tweet-neg {
        background-color: rgba(239, 68, 68, 0.10);
        border-left: 4px solid #EF4444;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    .tweet-neu {
        background-color: rgba(148, 163, 184, 0.12);
        border-left: 4px solid #94A3B8;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SENTIMENT_COLORS = {
    "Positif": "#22C55E",
    "Netral": "#94A3B8",
    "Negatif": "#EF4444",
}

# ==========================================
# 2. KAMUS PEMBALAP, ASPEK PERFORMA & KEBIJAKAN
# ==========================================
DRIVER_PATTERNS = {
    "Max Verstappen": r"\b(verstappen|max verstappen|super max|mv1|mv33)\b",
    "Lewis Hamilton": r"\b(hamilton|lewis|lh44)\b",
    "Charles Leclerc": r"\b(leclerc|charles|il predestinato|cl16)\b",
    "Lando Norris": r"\b(norris|lando|ln4)\b",
    "Oscar Piastri": r"\b(piastri|oscar|op81)\b",
    "George Russell": r"\b(russell|george russell|gr63)\b",
    "Kimi Antonelli": r"\b(antonelli|kimi antonelli)\b",
    "Carlos Sainz": r"\b(sainz|carlos sainz|smooth operator|cs55)\b",
    "Fernando Alonso": r"\b(alonso|fernando|el plan|fa14)\b",
    "Alex Albon": r"\b(albon|alex albon)\b",
    "Yuki Tsunoda": r"\b(tsunoda|yuki)\b",
    "Liam Lawson": r"\b(lawson|liam lawson)\b",
    "Pierre Gasly": r"\b(gasly|pierre gasly)\b",
    "Esteban Ocon": r"\b(ocon|esteban ocon)\b",
    "Oliver Bearman": r"\b(bearman|ollie bearman)\b",
    "Lance Stroll": r"\b(stroll|lance stroll)\b",
    "Nico Hulkenberg": r"\b(hulkenberg|hülkenberg|hulk)\b",
    "Isack Hadjar": r"\b(hadjar|isack hadjar)\b",
    "Gabriel Bortoleto": r"\b(bortoleto|gabriel bortoleto)\b",
    "Franco Colapinto": r"\b(colapinto|franco colapinto)\b",
    "Jack Doohan": r"\b(doohan|jack doohan)\b",
    "Sergio Perez": r"\b(perez|pérez|checo)\b",
}

DRIVER_ASPECT_PATTERNS = {
    "Performa & Pace Lintasan": r"\b(pace|fast|quick|overtake|overtaking|pass|pole|quali|qualifying|podium|win|won|victory|masterclass|drive|driving|lap|sector|dominant|dominance|comeback|brilliant|slow|struggling|off pace|spin|spun|mistake|error)\b",
    "Insiden, Tabrakan & Penalti": r"\b(crash|crashed|collision|contact|penalty|penalties|steward|stewards|investigation|track limits|unsafe|divebomb|pushed off|blocking|disqualified|dsq|black flag|fine)\b",
    "Strategi, Mobil & Reliabilitas": r"\b(strategy|pit stop|pitstop|pit|tyre|tire|undercut|overcut|team order|swap|box|car|engine|dnf|reliability|gearbox|brake|setup|upgrade|aero|floor|chassis)\b",
    "Team Radio, Sikap & Umum": r"\b(radio|complaining|whining|swearing|interview|press|respect|class|sportsmanship|attitude|fan|fans|contract|seat|transfer|move|ferrari|mercedes|red bull|mclaren)\b",
}

POLICY_PATTERNS = {
    "FIA, Steward & Penalti": r"\b(fia|steward|stewards|penalty|penalties|track limits|investigation|inconsistent|bias|fine|swearing|ban|mohammed ben sulayem|ben sulayem|race director|disqualified|dsq)\b",
    "Regulasi Teknis & Mesin": r"\b(regulation|regulations|regs|2026|active aero|v10|v8|hybrid|engine|power unit|flexi|flexible wing|technical directive|td|floor|ground effect|porpoising|drs|weight|minimum weight|cost cap|budget cap)\b",
    "Format Balapan & Kalender": r"\b(sprint|sprint race|calendar|schedule|street circuit|monaco|las vegas|miami|imola|spa|points system|qualifying format|reverse grid|24 races)\b",
    "Strategi Tim, Pit Stop & Team Order": r"\b(strategy|pit stop|pitstop|pit lane|team order|team orders|papaya rules|undercut|tyre|tire|pirelli|compound|safety car|vsc)\b",
    "Keselamatan, Cuaca & Red Flag": r"\b(safety|red flag|wet|rain|spray|visibility|halo|barrier|marshal|marshals|medical car|crash|dangerous)\b",
}

STOPWORDS_EN_ID = {
    "the", "and", "for", "that", "this", "with", "are", "was", "have", "from", "not",
    "but", "you", "they", "his", "her", "just", "all", "about", "what", "when", "will",
    "can", "out", "who", "how", "more", "than", "their", "been", "has", "had", "into",
    "http", "https", "user", "f1", "formula", "formula1", "race", "racing", "dan", "yang",
    "ini", "itu", "untuk", "dari", "dengan", "tidak", "ada", "bisa", "jadi", "akan",
    "its", "it's", "dont", "don't", "really", "very", "too", "only", "still", "even",
}


# ==========================================
# 3. DATASET CONTOH (FALLBACK JIKA BELUM UPLOAD)
# ==========================================
def get_demo_dataset() -> pd.DataFrame:
    samples = [
        ("What an incredible drive by Max Verstappen in the rain, pure masterclass and unreal pace!", "Positif"),
        ("Verstappen divebombed into turn 1 again and FIA stewards did nothing, so inconsistent!", "Negatif"),
        ("Max Verstappen sets fastest lap in FP2 ahead of qualifying.", "Netral"),
        ("Lewis Hamilton's move to Ferrari is already bringing massive energy, brilliant overtaking today!", "Positif"),
        ("Hamilton is really struggling with the car setup and brake balance this weekend.", "Negatif"),
        ("Lewis Hamilton finished P5 after a two-stop strategy.", "Netral"),
        ("Charles Leclerc put that Ferrari on pole with a phenomenal qualifying lap!", "Positif"),
        ("Ferrari ruined Charles Leclerc's race again with a terrible pit stop strategy and late box call.", "Negatif"),
        ("Leclerc speaks to the press after testing new floor upgrades.", "Netral"),
        ("Lando Norris showed great racecraft and pace to win comfortably for McLaren.", "Positif"),
        ("Norris bottled another race start and lost positions before turn 1.", "Negatif"),
        ("McLaren papaya rules and team orders between Lando Norris and Oscar Piastri are frustrating fans.", "Negatif"),
        ("Oscar Piastri is ice cold under pressure, what a clinical overtake around the outside!", "Positif"),
        ("Piastri had an off pace weekend and picked up a track limits penalty.", "Negatif"),
        ("George Russell maximized every point with a super consistent drive for Mercedes.", "Positif"),
        ("George Russell complaining on team radio again after minor contact.", "Negatif"),
        ("Kimi Antonelli looks impressively fast for a rookie, huge potential in qualifying!", "Positif"),
        ("Carlos Sainz is such a smart driver, great strategy call and smooth overtake.", "Positif"),
        ("Fernando Alonso still has elite racecraft and defensive driving at his age, absolute legend!", "Positif"),
        ("Aston Martin upgrades failed again, Alonso is stuck in a slow car with zero pace.", "Negatif"),
        ("Bring back V10 engines! These 2026 active aero regulations sound overly complicated and terrible.", "Negatif"),
        ("Excited to see how the 2026 technical regulations shake up the grid and allow closer racing.", "Positif"),
        ("FIA just published an updated technical directive on flexible wing deflection.", "Netral"),
        ("The FIA swearing ban and heavy driver fines are ridiculous, let drivers show emotion on team radio!", "Negatif"),
        ("Stewards need permanent officials because these penalty decisions are completely inconsistent every weekend.", "Negatif"),
        ("Sprint race format actually gave us great wheel-to-wheel action this Saturday!", "Positif"),
        ("Too many street circuits on the calendar, Monaco and Las Vegas feel boring compared to Spa.", "Negatif"),
        ("Pirelli wet tyres have terrible visibility issues and every rain session ends in a red flag.", "Negatif"),
        ("The halo safety regulation once again proved why it is the best decision FIA ever made.", "Positif"),
        ("FIA confirmed the 2026 calendar schedule with 24 races.", "Netral"),
        ("Yuki Tsunoda delivered a mega qualifying lap and strong points finish!", "Positif"),
        ("Red Bull pit stop crew with another 1.9 second stop, flawless execution.", "Positif"),
        ("Cost cap regulations have genuinely brought the midfield closer together over the last two seasons.", "Positif"),
        ("Safety car timing completely ruined Alex Albon's undercut strategy today.", "Negatif"),
        ("Oliver Bearman scored points with a mature and clean drive under pressure!", "Positif"),
    ]
    return pd.DataFrame(samples, columns=["teks", "sentimen"])


# ==========================================
# 4. FUNGSI NORMALISASI & EKSTRAKSI ENTITAS
# ==========================================
def normalize_sentiment_label(val) -> str:
    s = str(val).strip().lower()
    if s in {"2", "pos", "positive", "positif"}:
        return "Positif"
    if s in {"0", "neg", "negative", "negatif"}:
        return "Negatif"
    return "Netral"


def detect_matches(text: str, pattern_dict: dict) -> list:
    low = str(text).lower()
    found = [name for name, pat in pattern_dict.items() if re.search(pat, low)]
    return found


@st.cache_data(show_spinner=False)
def prepare_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()

    # Deteksi otomatis kolom teks
    text_col = next(
        (c for c in ["teks", "text", "tweet", "komentar", "content", "teks_transformer"] if c in df.columns),
        df.columns[0],
    )
    # Deteksi otomatis kolom sentimen/label
    sent_col = next(
        (c for c in ["sentimen", "sentiment", "label_asli", "prediksi", "label"] if c in df.columns),
        None,
    )

    df["teks"] = df[text_col].astype(str).fillna("")
    if sent_col is not None:
        df["sentimen"] = df[sent_col].apply(normalize_sentiment_label)
    else:
        df["sentimen"] = df["teks"].apply(lambda t: lexicon_predict(t)[0])

    df["pembalap_list"] = df["teks"].apply(lambda t: detect_matches(t, DRIVER_PATTERNS))
    df["aspek_pembalap_list"] = df["teks"].apply(lambda t: detect_matches(t, DRIVER_ASPECT_PATTERNS))
    df["kebijakan_list"] = df["teks"].apply(lambda t: detect_matches(t, POLICY_PATTERNS))
    df["ada_pembalap"] = df["pembalap_list"].apply(lambda x: len(x) > 0)
    df["ada_kebijakan"] = df["kebijakan_list"].apply(lambda x: len(x) > 0)
    return df


def extract_top_keywords(texts, top_n=12):
    counter = Counter()
    for t in texts:
        tokens = re.findall(r"[a-zA-Z]{3,}", str(t).lower())
        counter.update(w for w in tokens if w not in STOPWORDS_EN_ID)
    return pd.DataFrame(counter.most_common(top_n), columns=["Kata Kunci", "Frekuensi"])

def get_ngrams(texts, n=2, top_n=10):
    c = Counter()
    for t in texts:
        w = [x for x in re.findall(r"[a-zA-Z]{2,}", re.sub(r"http\S+|@\w+", "", str(t).lower())) if x not in STOPWORDS_EN_ID]
        c.update(" ".join(w[i:i+n]) for i in range(len(w) - n + 1))
    return pd.DataFrame(c.most_common(top_n), columns=["Frasa", "Frekuensi"])

# ==========================================
# 5. MODEL PREDIKSI REAL-TIME (OPSIONAL HF + FALLBACK)
# ==========================================
POS_WORDS = {
    "great", "amazing", "incredible", "masterclass", "brilliant", "phenomenal", "win", "won",
    "dominant", "fast", "best", "love", "excited", "flawless", "mega", "impressive", "clean",
    "smooth", "legend", "clinical", "strong", "smart", "good", "bagus", "keren", "hebat", "mantap",
}
NEG_WORDS = {
    "terrible", "horrible", "bad", "worst", "boring", "inconsistent", "ridiculous", "ruined",
    "bottled", "slow", "struggling", "failed", "crash", "crashed", "penalty", "ban", "fine",
    "frustrating", "complaining", "whining", "bias", "unfair", "disaster", "buruk", "parah", "kecewa",
}


def lexicon_predict(text: str):
    tokens = re.findall(r"[a-zA-Z]+", str(text).lower())
    pos_hits = sum(1 for w in tokens if w in POS_WORDS)
    neg_hits = sum(1 for w in tokens if w in NEG_WORDS)
    if pos_hits > neg_hits:
        conf = min(0.95, 0.58 + 0.12 * (pos_hits - neg_hits))
        return "Positif", conf
    if neg_hits > pos_hits:
        conf = min(0.95, 0.58 + 0.12 * (neg_hits - pos_hits))
        return "Negatif", conf
    return "Netral", 0.62


@st.cache_resource(show_spinner=False)
def load_local_transformer(model_dir: str):
    if not os.path.isdir(model_dir):
        return None, None
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.eval()
        return tokenizer, model
    except Exception:
        return None, None


def predict_sentiment_live(text: str, model_dir: str = "./saved_twitter_roberta"):
    tokenizer, model = load_local_transformer(model_dir)
    if tokenizer is not None and model is not None:
        import torch

        cleaned = re.sub(r"http\S+|www\.\S+", "http", text)
        cleaned = re.sub(r"@\w+", "@user", cleaned)
        inputs = tokenizer(cleaned, return_tensors="pt", truncation=True, max_length=160)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1).squeeze().numpy()
        pred_id = int(np.argmax(probs))
        id_map = {0: "Negatif", 1: "Netral", 2: "Positif"}
        return id_map.get(pred_id, "Netral"), float(probs[pred_id]), "Twitter-RoBERTa (Fine-Tuned)"
    label, conf = lexicon_predict(text)
    return label, conf, "F1 Lexicon Classifier (Mode Ringan Cloud)"


# ==========================================
# 6. SIDEBAR: SUMBER DATA & FILTER GLOBAL
# ==========================================
with st.sidebar:
    st.title("🏎️ F1 Sentiment Hub")
    st.caption("Analisis Sentimen Pembalap, Performa & Kebijakan Formula 1")

    uploaded_file = st.file_uploader(
        "Upload Dataset CSV (dari Colab)",
        type=["csv"],
        help="CSV minimal memiliki kolom teks (misal 'teks') dan sentimen ('sentimen' / 'label').",
    )

    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        data_source_label = f"File Unggahan ({uploaded_file.name})"
    elif os.path.exists("dataset_f1_2025_label.csv"):
        raw_df = pd.read_csv("dataset_f1_2025_label.csv")
        data_source_label = "dataset_f1_2025_label.csv (Lokal)"
    else:
        raw_df = get_demo_dataset()
        data_source_label = "Dataset Demo F1 (Upload CSV untuk data penuh)"

    df_full = prepare_dataframe(raw_df)
    st.info(f"**Sumber Data:** {data_source_label}\n\nTotal baris: **{len(df_full):,}**")

    st.markdown("---")
    selected_sentiments = st.multiselect(
        "Filter Sentimen Global",
        options=["Positif", "Netral", "Negatif"],
        default=["Positif", "Netral", "Negatif"],
    )

df = df_full[df_full["sentimen"].isin(selected_sentiments)].copy()

# ==========================================
# 7. HEADER UTAMA & TAB NAVIGASI
# ==========================================
st.title("Dashboard Analisis Sentimen Formula 1")
st.markdown(
    "Pemantauan opini publik secara menyeluruh terhadap **performa & sentimen per pembalap F1** "
    "serta **respons publik terhadap kebijakan FIA, regulasi teknis, dan strategi balapan**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Ringkasan Eksekutif",
        "🏁 Highlight per Pembalap",
        "⚖️ Sentimen Kebijakan & Regulasi",
        "🤖 Prediksi Real-Time",
    ]
)


# ==========================================
# TAB 1: RINGKASAN EKSEKUTIF
# ==========================================
with tab1:
    total = len(df)
    pos_cnt = int((df["sentimen"] == "Positif").sum())
    neu_cnt = int((df["sentimen"] == "Netral").sum())
    neg_cnt = int((df["sentimen"] == "Negatif").sum())
    net_score = ((pos_cnt - neg_cnt) / total * 100) if total > 0 else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Opini / Tweet", f"{total:,}")
    c2.metric("Sentimen Positif", f"{pos_cnt:,}", f"{(pos_cnt/total*100):.1f}%" if total else "0%")
    c3.metric("Sentimen Netral", f"{neu_cnt:,}", f"{(neu_cnt/total*100):.1f}%" if total else "0%")
    c4.metric("Sentimen Negatif", f"{neg_cnt:,}", f"-{(neg_cnt/total*100):.1f}%" if total else "0%")
    c5.metric("Net Sentiment Score", f"{net_score:+.1f}%", help="(%Positif - %Negatif)")

    col_left, col_right = st.columns([1, 1.3])
    with col_left:
        st.subheader("Proporsi Sentimen Publik F1")
        sent_counts = df["sentimen"].value_counts().reindex(["Positif", "Netral", "Negatif"], fill_value=0).reset_index()
        sent_counts.columns = ["Sentimen", "Jumlah"]
        fig_donut = px.pie(
            sent_counts,
            names="Sentimen",
            values="Jumlah",
            hole=0.52,
            color="Sentimen",
            color_discrete_map=SENTIMENT_COLORS,
        )
        fig_donut.update_layout(margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_donut, use_container_width=True)

    with col_right:
        st.subheader("Perbandingan Fokus Diskusi (Pembalap vs Kebijakan)")
        scope_rows = [
            {
                "Kategori": "Diskusi Pembalap F1",
                "Positif": int(((df["ada_pembalap"]) & (df["sentimen"] == "Positif")).sum()),
                "Netral": int(((df["ada_pembalap"]) & (df["sentimen"] == "Netral")).sum()),
                "Negatif": int(((df["ada_pembalap"]) & (df["sentimen"] == "Negatif")).sum()),
            },
            {
                "Kategori": "Kebijakan, FIA & Strategi",
                "Positif": int(((df["ada_kebijakan"]) & (df["sentimen"] == "Positif")).sum()),
                "Netral": int(((df["ada_kebijakan"]) & (df["sentimen"] == "Netral")).sum()),
                "Negatif": int(((df["ada_kebijakan"]) & (df["sentimen"] == "Negatif")).sum()),
            },
        ]
        scope_df = pd.DataFrame(scope_rows).melt(id_vars="Kategori", var_name="Sentimen", value_name="Jumlah")
        fig_scope = px.bar(
            scope_df,
            x="Kategori",
            y="Jumlah",
            color="Sentimen",
            barmode="group",
            color_discrete_map=SENTIMENT_COLORS,
            text_auto=True,
        )
        fig_scope.update_layout(margin=dict(t=20, b=20, l=10, r=10))
        st.plotly_chart(fig_scope, use_container_width=True)

    st.markdown("---")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.subheader("Kata Kunci Pemicu Sentimen Positif")
        kw_pos = extract_top_keywords(df[df["sentimen"] == "Positif"]["teks"], top_n=10)
        if not kw_pos.empty:
            fig_kwp = px.bar(kw_pos, x="Frekuensi", y="Kata Kunci", orientation="h", color_discrete_sequence=["#22C55E"])
            fig_kwp.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=10, b=10))
            st.plotly_chart(fig_kwp, use_container_width=True)
        else:
            st.info("Belum ada data sentimen positif pada filter saat ini.")

    with k2:
        st.subheader("Kata Kunci Pemicu Sentimen Netral")
        kw_pos = extract_top_keywords(df[df["sentimen"] == "Netral"]["teks"], top_n=10)
        if not kw_pos.empty:
            fig_kwp = px.bar(kw_pos, x="Frekuensi", y="Kata Kunci", orientation="h", color_discrete_sequence=["#5D6A62"])
            fig_kwp.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=10, b=10))
            st.plotly_chart(fig_kwp, use_container_width=True)
        else:
            st.info("Belum ada data sentimen netral pada filter saat ini.")

    with k3:
        st.subheader("Kata Kunci Pemicu Sentimen Negatif")
        kw_neg = extract_top_keywords(df[df["sentimen"] == "Negatif"]["teks"], top_n=10)
        if not kw_neg.empty:
            fig_kwn = px.bar(kw_neg, x="Frekuensi", y="Kata Kunci", orientation="h", color_discrete_sequence=["#EF4444"])
            fig_kwn.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=10, b=10))
            st.plotly_chart(fig_kwn, use_container_width=True)
        else:
            st.info("Belum ada data sentimen negatif pada filter saat ini.")

    st.markdown("---")
    n_opt = st.radio("Orde N-Gram:", ["Bigram (2 Kata)", "Trigram (3 Kata)"], horizontal=True)
    n_val = 2 if "Bigram" in n_opt else 3

    for col, (sent, color) in zip(st.columns(3), SENTIMENT_COLORS.items()):
        with col:
            st.subheader(f"{n_opt.split()[0]} {sent}")
            df_ng = get_ngrams(df[df["sentimen"] == sent]["teks"], n=n_val)
            if not df_ng.empty:
                fig = px.bar(df_ng, x="Frekuensi", y="Frasa", orientation="h", color_discrete_sequence=[color])
                fig.update_layout(yaxis=dict(autorange="reversed"), margin=dict(t=10, b=10))
                st.plotly_chart(fig, use_container_width=True)

    st.subheader("Perbandingan Bigram Ketiga Sentimen")
    top_bi = get_ngrams(df["teks"], n=2, top_n=12)["Frasa"].tolist()
    if top_bi:
        sent_maps = {s: dict(get_ngrams(df[df["sentimen"] == s]["teks"], 2, 1000).values) for s in SENTIMENT_COLORS}
        rows = [{"Bigram": b, "Sentimen": s, "Frekuensi": sent_maps[s].get(b, 0)} for b in top_bi for s in SENTIMENT_COLORS]
        fig_bi = px.bar(pd.DataFrame(rows), y="Bigram", x="Frekuensi", color="Sentimen", orientation="h", barmode="stack", color_discrete_map=SENTIMENT_COLORS)
        fig_bi.update_layout(yaxis=dict(autorange="reversed"), height=420)
        st.plotly_chart(fig_bi, use_container_width=True)
# ==========================================
# TAB 2: HIGHLIGHT SENTIMEN PER PEMBALAP
# ==========================================
with tab2:
    st.subheader("Papan Peringkat Sentimen Pembalap F1")

    driver_exploded = df[df["ada_pembalap"]].explode("pembalap_list").rename(columns={"pembalap_list": "Pembalap"})

    if driver_exploded.empty:
        st.warning("Tidak ada nama pembalap yang terdeteksi pada filter data saat ini.")
    else:
        drv_summary = (
            driver_exploded.groupby(["Pembalap", "sentimen"]).size().unstack(fill_value=0)
        )
        for col in ["Positif", "Netral", "Negatif"]:
            if col not in drv_summary.columns:
                drv_summary[col] = 0
        drv_summary["Total"] = drv_summary["Positif"] + drv_summary["Netral"] + drv_summary["Negatif"]
        drv_summary["% Positif"] = (drv_summary["Positif"] / drv_summary["Total"] * 100).round(1)
        drv_summary["% Negatif"] = (drv_summary["Negatif"] / drv_summary["Total"] * 100).round(1)
        drv_summary["Net Score (%)"] = ((drv_summary["Positif"] - drv_summary["Negatif"]) / drv_summary["Total"] * 100).round(1)
        drv_summary = drv_summary.sort_values(by="Total", ascending=False).reset_index()

        # Stacked Horizontal Bar Chart per Pembalap
        drv_long = drv_summary.head(15).melt(
            id_vars="Pembalap", value_vars=["Positif", "Netral", "Negatif"], var_name="Sentimen", value_name="Jumlah"
        )
        fig_drv = px.bar(
            drv_long,
            y="Pembalap",
            x="Jumlah",
            color="Sentimen",
            orientation="h",
            color_discrete_map=SENTIMENT_COLORS,
            title="Distribusi Sentimen per Pembalap (Top 15 Paling Banyak Dibicarakan)",
        )
        fig_drv.update_layout(yaxis=dict(autorange="reversed"), height=460)
        st.plotly_chart(fig_drv, use_container_width=True)

        with st.expander("Lihat Tabel Lengkap Statistik Semua Pembalap"):
            st.dataframe(
                drv_summary[["Pembalap", "Total", "Positif", "Netral", "Negatif", "% Positif", "% Negatif", "Net Score (%)"]],
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("---")
        st.subheader("🔎 Deep-Dive & Highlight per Pembalap")

        driver_options = drv_summary["Pembalap"].tolist()
        selected_driver = st.selectbox("Pilih Pembalap untuk Dianalisis Secara Detail:", driver_options)

        df_drv = driver_exploded[driver_exploded["Pembalap"] == selected_driver].copy()
        d_total = len(df_drv)
        d_pos = int((df_drv["sentimen"] == "Positif").sum())
        d_neu = int((df_drv["sentimen"] == "Netral").sum())
        d_neg = int((df_drv["sentimen"] == "Negatif").sum())
        d_net = (d_pos - d_neg) / d_total * 100 if d_total else 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Sebutan", f"{d_total:,}")
        m2.metric("Ujaran Positif", f"{d_pos:,}", f"{d_pos/d_total*100:.1f}%")
        m3.metric("Ujaran Netral", f"{d_neu:,}", f"{d_neu/d_total*100:.1f}%")
        m4.metric("Ujaran Negatif", f"{d_neg:,}", f"-{d_neg/d_total*100:.1f}%")
        m5.metric("Net Sentiment", f"{d_net:+.1f}%")

        # Breakdown Aspek Pembalap (Performa, Insiden, Strategi, Umum)
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.markdown(f"**Sentimen {selected_driver} Berdasarkan Aspek Pembahasan**")
            asp_exp = df_drv.copy()
            asp_exp["aspek_pembalap_list"] = asp_exp["aspek_pembalap_list"].apply(
                lambda x: x if len(x) > 0 else ["Opini Umum Lainnya"]
            )
            asp_exp = asp_exp.explode("aspek_pembalap_list").rename(columns={"aspek_pembalap_list": "Aspek"})
            asp_grp = asp_exp.groupby(["Aspek", "sentimen"]).size().reset_index(name="Jumlah")

            fig_asp = px.bar(
                asp_grp,
                x="Aspek",
                y="Jumlah",
                color="sentimen",
                barmode="group",
                color_discrete_map=SENTIMENT_COLORS,
                text_auto=True,
            )
            fig_asp.update_layout(xaxis_title="", margin=dict(t=15, b=20))
            st.plotly_chart(fig_asp, use_container_width=True)

        with col_b:
            st.markdown(f"**Proporsi Sentimen {selected_driver}**")
            d_pie = pd.DataFrame(
                {"Sentimen": ["Positif", "Netral", "Negatif"], "Jumlah": [d_pos, d_neu, d_neg]}
            )
            fig_dpie = px.pie(
                d_pie, names="Sentimen", values="Jumlah", hole=0.5, color="Sentimen", color_discrete_map=SENTIMENT_COLORS
            )
            fig_dpie.update_layout(margin=dict(t=15, b=20))
            st.plotly_chart(fig_dpie, use_container_width=True)

        # Highlight Ujaran Positif & Ujaran Negatif
        st.markdown(f"### 💬 Highlight Ujaran Publik tentang {selected_driver}")
        max_show = st.slider("Jumlah contoh ujaran yang ditampilkan per kategori:", 3, 20, 6, key="drv_slider")

        col_pos, col_neg = st.columns(2)
        with col_pos:
            st.markdown("#### ✅ Ujaran Positif (Apresiasi & Performa)")
            pos_tweets = df_drv[df_drv["sentimen"] == "Positif"]["teks"].drop_duplicates().head(max_show)
            if len(pos_tweets) == 0:
                st.caption("Tidak ada ujaran positif untuk pembalap ini pada filter saat ini.")
            for txt in pos_tweets:
                st.markdown(f'<div class="tweet-pos">🟢 {txt}</div>', unsafe_allow_html=True)

        with col_neg:
            st.markdown("#### ❌ Ujaran Negatif (Kritik, Insiden & Keluhan)")
            neg_tweets = df_drv[df_drv["sentimen"] == "Negatif"]["teks"].drop_duplicates().head(max_show)
            if len(neg_tweets) == 0:
                st.caption("Tidak ada ujaran negatif untuk pembalap ini pada filter saat ini.")
            for txt in neg_tweets:
                st.markdown(f'<div class="tweet-neg">🔴 {txt}</div>', unsafe_allow_html=True)

        with st.expander(f"Lihat Seluruh Tweet tentang {selected_driver} ({d_total} baris)"):
            st.dataframe(df_drv[["teks", "sentimen"]], use_container_width=True, hide_index=True)

        # Perbandingan Head-to-Head 2 Pembalap
        if len(driver_options) >= 2:
            st.markdown("---")
            st.subheader("⚔️ Perbandingan Head-to-Head Antar Pembalap")
            h1, h2 = st.columns(2)
            drv_a = h1.selectbox("Pembalap A", driver_options, index=0, key="h2h_a")
            drv_b = h2.selectbox("Pembalap B", driver_options, index=1, key="h2h_b")

            comp_df = drv_summary[drv_summary["Pembalap"].isin([drv_a, drv_b])].copy()
            comp_long = comp_df.melt(
                id_vars="Pembalap", value_vars=["% Positif", "% Negatif", "Net Score (%)"], var_name="Metrik", value_name="Nilai (%)"
            )
            fig_h2h = px.bar(
                comp_long, x="Metrik", y="Nilai (%)", color="Pembalap", barmode="group", text_auto=True
            )
            st.plotly_chart(fig_h2h, use_container_width=True)


# ==========================================
# TAB 3: SENTIMEN KEBIJAKAN, REGULASI & EKOSISTEM
# ==========================================
with tab3:
    st.subheader("⚖️ Analisis Sentimen Terhadap Kebijakan, Regulasi FIA & Strategi Balapan")

    pol_exploded = df[df["ada_kebijakan"]].explode("kebijakan_list").rename(columns={"kebijakan_list": "Topik Kebijakan"})

    if pol_exploded.empty:
        st.warning("Tidak ada topik kebijakan/regulasi yang terdeteksi pada filter saat ini.")
    else:
        pol_summary = pol_exploded.groupby(["Topik Kebijakan", "sentimen"]).size().unstack(fill_value=0)
        for col in ["Positif", "Netral", "Negatif"]:
            if col not in pol_summary.columns:
                pol_summary[col] = 0
        pol_summary["Total"] = pol_summary["Positif"] + pol_summary["Netral"] + pol_summary["Negatif"]
        pol_summary["% Negatif"] = (pol_summary["Negatif"] / pol_summary["Total"] * 100).round(1)
        pol_summary["% Positif"] = (pol_summary["Positif"] / pol_summary["Total"] * 100).round(1)
        pol_summary["Net Score (%)"] = ((pol_summary["Positif"] - pol_summary["Negatif"]) / pol_summary["Total"] * 100).round(1)
        pol_summary = pol_summary.sort_values(by="Total", ascending=False).reset_index()

        # Visualisasi Sentimen per Kebijakan
        pol_long = pol_summary.melt(
            id_vars="Topik Kebijakan", value_vars=["Positif", "Netral", "Negatif"], var_name="Sentimen", value_name="Jumlah"
        )
        fig_pol = px.bar(
            pol_long,
            y="Topik Kebijakan",
            x="Jumlah",
            color="Sentimen",
            orientation="h",
            barmode="stack",
            color_discrete_map=SENTIMENT_COLORS,
            title="Distribusi Sentimen Publik per Kategori Kebijakan & Operasional F1",
        )
        fig_pol.update_layout(yaxis=dict(autorange="reversed"), height=380)
        st.plotly_chart(fig_pol, use_container_width=True)

        st.dataframe(
            pol_summary[["Topik Kebijakan", "Total", "Positif", "Netral", "Negatif", "% Positif", "% Negatif", "Net Score (%)"]],
            use_container_width=True,
            hide_index=True,
        )

        # Detail per Kebijakan + Rekomendasi Otomatis
        st.markdown("---")
        selected_policy = st.selectbox("Pilih Topik Kebijakan untuk Melihat Sorotan Ujaran:", pol_summary["Topik Kebijakan"].tolist())
        df_pol = pol_exploded[pol_exploded["Topik Kebijakan"] == selected_policy]

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown(f"#### ❌ Kritik / Sentimen Negatif ({selected_policy})")
            for txt in df_pol[df_pol["sentimen"] == "Negatif"]["teks"].drop_duplicates().head(6):
                st.markdown(f'<div class="tweet-neg">🔴 {txt}</div>', unsafe_allow_html=True)

        with p_col2:
            st.markdown(f"#### ✅ Dukungan / Sentimen Positif ({selected_policy})")
            for txt in df_pol[df_pol["sentimen"] == "Positif"]["teks"].drop_duplicates().head(6):
                st.markdown(f'<div class="tweet-pos">🟢 {txt}</div>', unsafe_allow_html=True)

        # Highlight Rekomendasi Strategis Berbasis Topik Paling Negatif
        st.markdown("---")
        worst_policy = pol_summary.sort_values(by="% Negatif", ascending=False).iloc[0]
        st.markdown("### 🎯 Ringkasan Rekomendasi Strategis untuk Stakeholder")
        st.warning(
            f"**Prioritas Intervensi Utama:** Topik **{worst_policy['Topik Kebijakan']}** mencatat proporsi sentimen negatif tertinggi "
            f"sebesar **{worst_policy['% Negatif']}%** (Net Score: **{worst_policy['Net Score (%)']:+.1f}%**)."
        )
        rec_table = pd.DataFrame(
            [
                ("FIA (Regulator)", "FIA, Steward & Penalti / Regulasi Teknis", "Merilis ringkasan pertimbangan steward secara real-time dan menyederhanakan komunikasi regulasi baru."),
                ("FOM (Penyelenggara)", "Format Balapan & Kalender", "Mengevaluasi rasio sirkuit jalan raya vs. sirkuit klasik dan format Sprint berdasarkan skor sentimen penggemar."),
                ("Tim Konstruktor", "Strategi Tim, Pit Stop & Team Order", "Menerapkan komunikasi klarifikasi strategi berbasis data dalam 1–2 jam pasca-balapan."),
                ("Pembalap & GPDA", "Insiden Lintasan & Aturan Balapan", "Menjadikan pola keluhan penggemar sebagai bahan masukan resmi GPDA kepada FIA terkait kejelasan racing guidelines."),
            ],
            columns=["Stakeholder", "Fokus Isu", "Rekomendasi Strategis"],
        )
        st.table(rec_table)


# ==========================================
# TAB 4: PREDIKSI SENTIMEN REAL-TIME
# ==========================================
with tab4:
    st.subheader("🤖 Uji Prediksi Sentimen & Deteksi Entitas F1 Secara Real-Time")
    st.caption(
        "Jika folder model `./saved_twitter_roberta` tersedia di direktori aplikasi, prediksi otomatis memakai model fine-tuned Anda. "
        "Jika tidak, aplikasi otomatis memakai F1 Lexicon Classifier agar tetap ringan di Streamlit Cloud."
    )

    sample_input = st.text_area(
        "Masukkan teks opini / tweet tentang pembalap atau kebijakan F1:",
        value="Unbelievable drive by Leclerc in qualifying, but FIA stewards ruined the race with inconsistent track limits penalties!",
        height=110,
    )

    if st.button("Analisis Sentimen Sekarang", type="primary"):
        if sample_input.strip():
            pred_label, pred_conf, engine_used = predict_sentiment_live(sample_input)
            detected_drivers = detect_matches(sample_input, DRIVER_PATTERNS)
            detected_aspects = detect_matches(sample_input, DRIVER_ASPECT_PATTERNS)
            detected_policies = detect_matches(sample_input, POLICY_PATTERNS)

            r1, r2, r3 = st.columns(3)
            r1.metric("Prediksi Sentimen", pred_label)
            r2.metric("Confidence Score", f"{pred_conf*100:.1f}%")
            r3.metric("Engine Model", engine_used)

            st.markdown(f"**Pembalap Terdeteksi:** {', '.join(detected_drivers) if detected_drivers else 'Tidak ada pembalap spesifik'}")
            st.markdown(f"**Aspek Pembalap:** {', '.join(detected_aspects) if detected_aspects else 'Umum'}")
            st.markdown(f"**Topik Kebijakan / Regulasi:** {', '.join(detected_policies) if detected_policies else 'Tidak ada topik kebijakan spesifik'}")
        else:
            st.warning("Silakan masukkan teks terlebih dahulu.")