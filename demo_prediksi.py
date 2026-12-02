# demo_prediksi.py
# ============================================================
# Interface Demonstrasi Estimasi Harga Laptop (Streamlit)
# Jalankan dari folder utama proyek:
#   streamlit run demo_prediksi.py
# ============================================================

from __future__ import annotations

import json
import warnings
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

ROOT        = Path(__file__).resolve().parent
DATA_DIR    = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results" / "modeling"

MODEL_FILES = {
    "Random Forest":              RESULTS_DIR / "models" / "random_forest.joblib",
    "Multiple Linear Regression": RESULTS_DIR / "models" / "multiple_linear_regression.joblib",
    "Decision Tree":              RESULTS_DIR / "models" / "decision_tree.joblib",
}

PRESETS = {
    "pelajar": {
        "label": "Pelajar",
        "CPU_Brand": "Intel Core", "CPU_Class": "Core i3",
        "CPU_Cores": 4, "CPU_Threads": 8,
        "RAM_GB": 8, "RAM_Type": "DDR4", "Storage_GB": 512,
        "GPU_Type": "Integrated", "GPU_Brand": "Intel",
        "GPU_Model": "UHD Graphics", "VRAM_GB": 4,
        "Screen_Size": 15.6, "Aspect_Ratio_Label": "16:9 (1.78)",
        "Touchscreen": False, "OS": "Windows 11", "Warranty": "1 Year Warranty",
    },
    "kerja": {
        "label": "Laptop Kerja",
        "CPU_Brand": "Intel Core", "CPU_Class": "Core i5",
        "CPU_Cores": 10, "CPU_Threads": 12,
        "RAM_GB": 16, "RAM_Type": "LPDDR5", "Storage_GB": 512,
        "GPU_Type": "Integrated", "GPU_Brand": "Intel",
        "GPU_Model": "Iris Xe", "VRAM_GB": 4,
        "Screen_Size": 14.0, "Aspect_Ratio_Label": "16:10 (1.60)",
        "Touchscreen": False, "OS": "Windows 11", "Warranty": "1 Year Warranty",
    },
    "gaming": {
        "label": "Gaming",
        "CPU_Brand": "AMD Ryzen", "CPU_Class": "Ryzen 7",
        "CPU_Cores": 8, "CPU_Threads": 16,
        "RAM_GB": 16, "RAM_Type": "DDR4", "Storage_GB": 1024,
        "GPU_Type": "Dedicated", "GPU_Brand": "NVIDIA",
        "GPU_Model": "RTX 3050", "VRAM_GB": 4,
        "Screen_Size": 15.6, "Aspect_Ratio_Label": "16:9 (1.78)",
        "Touchscreen": False, "OS": "Windows 11", "Warranty": "1 Year Warranty",
    },
    "flagship": {
        "label": "Flagship",
        "CPU_Brand": "Other", "CPU_Class": "Core Ultra 9",
        "CPU_Cores": 16, "CPU_Threads": 22,
        "RAM_GB": 32, "RAM_Type": "LPDDR5X", "Storage_GB": 2048,
        "GPU_Type": "Dedicated", "GPU_Brand": "NVIDIA",
        "GPU_Model": "RTX 4070", "VRAM_GB": 8,
        "Screen_Size": 16.0, "Aspect_Ratio_Label": "16:10 (1.60)",
        "Touchscreen": False, "OS": "Windows 11", "Warranty": "1 Year Warranty",
    },
}

ASPECT_RATIOS = {
    "16:9 (1.78)": 16 / 9,
    "16:10 (1.60)": 1.6,
    "3:2 (1.50)": 1.5,
    "4:3 (1.33)": 4 / 3,
}

PASTEL_COLORS = {
    "Random Forest":              "#88BEDB",  # soft pastel blue
    "Multiple Linear Regression": "#BEB4E6",  # soft pastel lavender
    "Decision Tree":              "#F2B8A8",  # soft pastel peach
}

st.set_page_config(
    page_title="Estimasi Harga Laptop",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Soft Pastel Styling (Set = Lavender Cream, Hasil = Mint Sage) ─────────────
st.markdown(
    """
    <style>
    .stApp {
        background-color: #FAF8F5;
        color: #2E3440;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1220px;
    }
    .pastel-header {
        background: linear-gradient(135deg, #F2EEF9 0%, #EAF4EF 100%);
        border: 1px solid #DFD7EE;
        border-radius: 16px;
        padding: 16px 22px;
        margin-bottom: 16px;
    }
    .pastel-header h1 {
        color: #2A2F3D;
        font-size: 1.6rem;
        margin: 0 0 4px 0;
    }
    .pastel-header p {
        color: #5A6072;
        margin: 0;
        font-size: 0.92rem;
    }

    /* Panel Kiri: SET SPESIFIKASI (Soft Lavender) */
    .st-key-panel_set {
        background-color: #F4F0FA;
        border: 1.5px solid #DDD3EE !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
    }
    .badge-set {
        display: inline-block;
        background-color: #E3DAF4;
        color: #4A3B73;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 6px;
    }

    /* Panel Kanan: HASIL ESTIMASI (Soft Mint) */
    .st-key-panel_hasil {
        background-color: #EDF6F1;
        border: 1.5px solid #C6E2D3 !important;
        border-radius: 16px !important;
        padding: 18px 20px !important;
    }
    .badge-hasil {
        display: inline-block;
        background-color: #D2ECDF;
        color: #235943;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 4px 10px;
        border-radius: 999px;
        margin-bottom: 6px;
    }

    /* Tombol Preset Belum Dipilih + Hover Jelas */
    .st-key-panel_set div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF;
        border: 1.5px solid #D5CBE8;
        color: #3B3F4F;
        border-radius: 10px;
        font-weight: 500;
        transition: all 0.16s ease;
    }
    .st-key-panel_set div.stButton > button[kind="secondary"]:hover {
        background-color: #E5DCF7;
        border-color: #8E7DBE;
        color: #2D2352;
        transform: translateY(-1px);
        box-shadow: 0 3px 10px rgba(142, 125, 190, 0.18);
    }

    /* Tombol Preset Sedang Dipilih (Aktif) */
    .st-key-panel_set div.stButton > button[kind="primary"] {
        background-color: #8472BA;
        border: 1.5px solid #6E5CA5;
        color: #FFFFFF;
        border-radius: 10px;
        font-weight: 700;
        box-shadow: 0 3px 10px rgba(132, 114, 186, 0.28);
        transition: all 0.16s ease;
    }
    .st-key-panel_set div.stButton > button[kind="primary"]:hover {
        background-color: #7462AA;
        border-color: #5D4B94;
        color: #FFFFFF;
    }

    /* Tombol Utama CTA: Jalankan Demo Prediksi (Soft Sage Teal) */
    .st-key-cta_run div.stButton > button[kind="primary"] {
        background-color: #5FA389 !important;
        border: 1.5px solid #4E9178 !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.2rem !important;
        box-shadow: 0 3px 10px rgba(95, 163, 137, 0.24) !important;
        transition: all 0.16s ease !important;
    }
    .st-key-cta_run div.stButton > button[kind="primary"]:hover {
        background-color: #4D8F76 !important;
        border-color: #3E7B64 !important;
        transform: translateY(-1px);
    }

    /* Placeholder & Kartu Hasil di Panel Kanan */
    .pastel-placeholder {
        background-color: #FFFFFF;
        border: 1.5px dashed #BBDCCF;
        border-radius: 14px;
        padding: 46px 24px;
        text-align: center;
        color: #4F5D57;
        margin-top: 8px;
    }
    .pastel-placeholder h3 {
        color: #295241;
        margin-bottom: 8px;
        font-size: 1.12rem;
    }
    .result-card-main {
        background-color: #FFFFFF;
        border: 1px solid #C6E2D3;
        border-left: 5px solid #5FA389;
        border-radius: 12px;
        padding: 15px 17px;
        margin-bottom: 10px;
    }
    .result-card-range {
        background-color: #FBF6F0;
        border: 1px solid #EED6C8;
        border-left: 5px solid #E2A38C;
        border-radius: 12px;
        padding: 15px 17px;
        margin-bottom: 10px;
    }
    .result-card-note {
        background-color: #FFFFFF;
        border: 1px solid #D2E8DC;
        border-radius: 12px;
        padding: 12px 16px;
        margin-top: 8px;
        color: #495751;
        font-size: 0.88rem;
    }
    .card-label {
        font-size: 0.82rem;
        color: #5B6662;
        font-weight: 600;
        margin-bottom: 4px;
    }
    .card-value {
        font-size: 1.45rem;
        color: #232C28;
        font-weight: 700;
        margin: 0;
    }
    .card-sub {
        font-size: 0.81rem;
        color: #5E6B66;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(val: float) -> str:
    sign = "-" if val < 0 else ""
    return f"{sign}INR {abs(val):,.0f}".replace(",", ".")


def fmt_idr(val_inr: float, rate: float = 190.0) -> str:
    val = val_inr * rate
    sign = "-" if val < 0 else ""
    return f"{sign}Rp {abs(val):,.0f}".replace(",", ".")


@st.cache_data
def load_reference_data():
    df_feat  = pd.read_csv(DATA_DIR / "laptop_features.csv")
    clean_p  = DATA_DIR / "laptop_clean.csv"
    df_clean = pd.read_csv(clean_p) if clean_p.exists() else None
    with open(DATA_DIR / "feature_lists.json", encoding="utf-8") as fh:
        flist = json.load(fh)
    eval_p   = RESULTS_DIR / "model_evaluation.csv"
    df_eval  = pd.read_csv(eval_p) if eval_p.exists() else None
    return df_feat, df_clean, flist, df_eval


@st.cache_resource
def load_models():
    models = {}
    for name, path in MODEL_FILES.items():
        if path.exists():
            models[name] = joblib.load(path)
    return models


def get_options(df: pd.DataFrame, col: str, fallback: list) -> list:
    if col in df.columns:
        vals = sorted(df[col].dropna().astype(str).unique().tolist())
        return vals if vals else fallback
    return fallback


def segmen_harga(price_inr: float, series_price: pd.Series) -> str:
    q25, q50, q75 = series_price.quantile([0.25, 0.50, 0.75])
    if price_inr <= q25:
        return "Q1 (Entry-Level / Termurah)"
    if price_inr <= q50:
        return "Q2 (Menengah Bawah)"
    if price_inr <= q75:
        return "Q3 (Menengah Atas)"
    return "Q4 (Flagship / Termahal)"


def find_similar_laptops(df_feat: pd.DataFrame, df_clean: pd.DataFrame | None,
                         row_in: dict, top_k: int = 3) -> pd.DataFrame:
    df = df_feat.copy()
    if df_clean is not None and "Model" in df_clean.columns and len(df_clean) == len(df):
        df.insert(0, "Nama Laptop", df_clean["Model"])

    score = (
        (df["RAM_GB"] - row_in["RAM_GB"]).abs() / 8.0
        + (df["Storage_GB"] - row_in["Storage_GB"]).abs() / 512.0
        + (df["CPU_Cores"].fillna(8) - row_in["CPU_Cores"]).abs() / 4.0
        + (df["GPU_Type"].astype(str) != str(row_in["GPU_Type"])).astype(float) * 2.0
        + (df["CPU_Class"].astype(str) != str(row_in["CPU_Class"])).astype(float) * 1.5
        + (df["GPU_Model"].astype(str) != str(row_in["GPU_Model"])).astype(float) * 1.5
    )
    df["_jarak"] = score
    cols = [c for c in ["Nama Laptop", "CPU_Class", "RAM_GB", "Storage_GB",
                        "GPU_Model", "Price"] if c in df.columns]
    return df.sort_values("_jarak").head(top_k)[cols].reset_index(drop=True)


def fill_preset(preset_key: str):
    data = PRESETS[preset_key]
    for k, v in data.items():
        if k != "label":
            st.session_state[f"in_{k}"] = v
    st.session_state["active_preset"] = preset_key
    st.session_state["preset_notice"] = f"Contoh '{data['label']}' dipilih. Klik tombol Jalankan Demo Prediksi."
    st.session_state["show_result"] = False


def on_spec_change():
    st.session_state["active_preset"] = None
    st.session_state["preset_notice"] = "Spesifikasi diubah manual. Klik tombol Jalankan Demo Prediksi."
    st.session_state["show_result"] = False


def init_state():
    if "in_CPU_Brand" not in st.session_state:
        fill_preset("kerja")
        st.session_state["active_preset"] = "kerja"
        st.session_state["preset_notice"] = ""
        st.session_state["show_result"] = False


# ── Load data & model ─────────────────────────────────────────────────────────
try:
    df_feat, df_clean, flist, df_eval = load_reference_data()
    models = load_models()
except Exception as e:
    st.error(f"Gagal memuat data atau model: {e}")
    st.stop()

if not models:
    st.error("File model .joblib tidak ditemukan di results/modeling/models/. Jalankan python src/modeling.py terlebih dahulu.")
    st.stop()

FEATURES = flist["numeric"] + flist["categorical"]
available_models = [k for k in MODEL_FILES if k in models]

init_state()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="pastel-header">
        <h1>Demo Estimasi Harga Laptop</h1>
       
    """,
    unsafe_allow_html=True,
)

# ── Layout 2 Kolom Sejajar ────────────────────────────────────────────────────
col_left, col_right = st.columns([1.05, 1.15], gap="large")

with col_left:
    with st.container(border=True, key="panel_set"):
        st.markdown('<span class="badge-set">PENGATURAN SPESIFIKASI</span>', unsafe_allow_html=True)
        st.subheader("1. Pilih Contoh Cepat")

        p_cols = st.columns(4)
        active_key = st.session_state.get("active_preset")
        for col, (pkey, pinfo) in zip(p_cols, PRESETS.items()):
            with col:
                is_selected = (active_key == pkey)
                st.button(
                    pinfo["label"],
                    key=f"btn_{pkey}",
                    type="primary" if is_selected else "secondary",
                    on_click=fill_preset,
                    args=(pkey,),
                    width="stretch",
                )

        if st.session_state.get("preset_notice"):
            st.info(st.session_state["preset_notice"])

        st.subheader("2. Spesifikasi Utama")
        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            cpu_classes = get_options(df_feat, "CPU_Class", ["Core i3", "Core i5", "Core i7", "Ryzen 5", "Ryzen 7"])
            if st.session_state["in_CPU_Class"] not in cpu_classes:
                st.session_state["in_CPU_Class"] = cpu_classes[0]
            cpu_class = st.selectbox("Prosesor", cpu_classes, key="in_CPU_Class", on_change=on_spec_change)

            ram_gb = st.selectbox("RAM (GB)", [4, 8, 12, 16, 18, 32, 36, 48, 64], key="in_RAM_GB", on_change=on_spec_change)

            gpu_types = get_options(df_feat, "GPU_Type", ["Integrated", "Dedicated", "Unknown"])
            if st.session_state["in_GPU_Type"] not in gpu_types:
                st.session_state["in_GPU_Type"] = gpu_types[0]
            gpu_type = st.selectbox("Tipe GPU", gpu_types, key="in_GPU_Type", on_change=on_spec_change)

        with r1_c2:
            storage_gb = st.selectbox("Storage (GB)", [128, 256, 512, 1024, 2048, 4096], key="in_Storage_GB", on_change=on_spec_change)

            gpu_models = get_options(df_feat, "GPU_Model", ["Iris Xe", "UHD Graphics", "RTX 3050", "RTX 4060"])
            if st.session_state["in_GPU_Model"] not in gpu_models:
                st.session_state["in_GPU_Model"] = gpu_models[0]
            gpu_model = st.selectbox("Model GPU", gpu_models, key="in_GPU_Model", on_change=on_spec_change)

            os_list = get_options(df_feat, "OS", ["Windows 11", "Windows 10", "macOS", "DOS"])
            if st.session_state["in_OS"] not in os_list:
                st.session_state["in_OS"] = os_list[0]
            os_val = st.selectbox("Sistem Operasi", os_list, key="in_OS", on_change=on_spec_change)

        with st.expander("Detail Spesifikasi Lainnya (Opsional)", expanded=False):
            d1, d2 = st.columns(2)
            with d1:
                cpu_brands = get_options(df_feat, "CPU_Brand", ["Intel Core", "AMD Ryzen", "Apple"])
                if st.session_state["in_CPU_Brand"] not in cpu_brands:
                    st.session_state["in_CPU_Brand"] = cpu_brands[0]
                cpu_brand = st.selectbox("Merek CPU", cpu_brands, key="in_CPU_Brand", on_change=on_spec_change)
                cpu_cores = st.select_slider("Jumlah Core", options=[2, 4, 5, 6, 8, 10, 11, 12, 14, 16, 20, 24], key="in_CPU_Cores", on_change=on_spec_change)
                cpu_threads = st.select_slider("Jumlah Thread", options=[2, 4, 5, 6, 8, 12, 14, 16, 18, 20, 22, 24, 28, 32], key="in_CPU_Threads", on_change=on_spec_change)
                ram_types = get_options(df_feat, "RAM_Type", ["DDR4", "DDR5", "LPDDR5"])
                if st.session_state["in_RAM_Type"] not in ram_types:
                    st.session_state["in_RAM_Type"] = ram_types[0]
                ram_type = st.selectbox("Tipe RAM", ram_types, key="in_RAM_Type", on_change=on_spec_change)

            with d2:
                gpu_brands = get_options(df_feat, "GPU_Brand", ["NVIDIA", "Intel", "AMD", "Apple"])
                if st.session_state["in_GPU_Brand"] not in gpu_brands:
                    st.session_state["in_GPU_Brand"] = gpu_brands[0]
                gpu_brand = st.selectbox("Merek GPU", gpu_brands, key="in_GPU_Brand", on_change=on_spec_change)
                if gpu_type == "Dedicated":
                    vram_gb = st.selectbox("VRAM (GB)", [2, 4, 6, 8, 12, 16], key="in_VRAM_GB", on_change=on_spec_change)
                else:
                    vram_gb = np.nan
                screen_size = st.slider("Ukuran Layar (inci)", 11.6, 18.0, step=0.1, key="in_Screen_Size", on_change=on_spec_change)
                ar_keys = list(ASPECT_RATIOS.keys())
                if st.session_state["in_Aspect_Ratio_Label"] not in ar_keys:
                    st.session_state["in_Aspect_Ratio_Label"] = ar_keys[0]
                ar_label = st.selectbox("Rasio Layar", ar_keys, key="in_Aspect_Ratio_Label", on_change=on_spec_change)
                aspect_ratio = ASPECT_RATIOS[ar_label]
                touchscreen = int(st.checkbox("Layar Sentuh", key="in_Touchscreen", on_change=on_spec_change))
                warr_list = get_options(df_feat, "Warranty", ["1 Year Warranty", "2 Year Warranty", "3 Year Warranty", "Unknown"])
                if st.session_state["in_Warranty"] not in warr_list:
                    st.session_state["in_Warranty"] = warr_list[0]
                warranty = st.selectbox("Garansi", warr_list, key="in_Warranty", on_change=on_spec_change)

        st.subheader("3. Pilih Algoritma & Jalankan")
        selected_models = st.multiselect(
            "Pilih 1 algoritma atau lebih untuk dibandingkan",
            options=available_models,
            default=available_models,
        )
        show_idr = st.checkbox("Tampilkan perkiraan kurs Rupiah (1 INR = Rp 190)", value=False)

        with st.container(key="cta_run"):
            if st.button("Jalankan Demo Prediksi", key="btn_run", type="primary", width="stretch"):
                if not selected_models:
                    st.warning("Pilih minimal satu algoritma terlebih dahulu.")
                    st.session_state["show_result"] = False
                else:
                    st.session_state["show_result"] = True
                    st.session_state["preset_notice"] = ""

# ── Panel Kanan: HASIL ESTIMASI (Mint Pastel) ─────────────────────────────────
with col_right:
    with st.container(border=True, key="panel_hasil"):
        st.markdown('<span class="badge-hasil">HASIL ESTIMASI</span>', unsafe_allow_html=True)
        st.subheader("Hasil Estimasi Harga")

        if not st.session_state.get("show_result", False):
            st.markdown(
                """
                <div class="pastel-placeholder">
                    <h3>Menunggu Tombol Demo Dijalankan</h3>
                    <p>Pilih contoh laptop di panel kiri (warna ungu lembut), lalu klik tombol hijau <b>Jalankan Demo Prediksi</b> untuk melihat hasil estimasi di sini.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not selected_models:
            st.warning("Pilih minimal satu algoritma di panel kiri.")
        else:
            input_dict = {
                "RAM_GB": float(ram_gb),
                "Storage_GB": float(storage_gb),
                "CPU_Cores": float(cpu_cores),
                "CPU_Threads": float(cpu_threads),
                "VRAM_GB": float(vram_gb) if not pd.isna(vram_gb) else np.nan,
                "Screen_Size": float(screen_size),
                "Touchscreen": int(touchscreen),
                "Aspect_Ratio": float(aspect_ratio),
                "RAM_Type": ram_type,
                "CPU_Brand": cpu_brand,
                "CPU_Class": cpu_class,
                "GPU_Brand": gpu_brand,
                "GPU_Model": gpu_model,
                "GPU_Type": gpu_type,
                "OS": os_val,
                "Warranty": warranty,
            }
            X_input = pd.DataFrame([input_dict])[FEATURES]

            preds = {name: float(models[name].predict(X_input)[0]) for name in selected_models}
            primary_name = "Random Forest" if "Random Forest" in preds else selected_models[0]
            primary_pred = preds[primary_name]

            mae_val = 16068.0
            if df_eval is not None and primary_name in df_eval["Model"].values:
                mae_val = float(df_eval.loc[df_eval["Model"] == primary_name, "Test_MAE"].iloc[0])

            low_est   = max(0.0, primary_pred - mae_val)
            high_est  = primary_pred + mae_val
            seg_label = segmen_harga(primary_pred, df_feat["Price"])

            c_res1, c_res2 = st.columns(2)
            with c_res1:
                idr_line = f"<div class='card-sub'>Perkiraan: {fmt_idr(primary_pred)}</div>" if show_idr else "<div class='card-sub'>Mata uang asli dataset (INR)</div>"
                st.markdown(
                    f"""
                    <div class="result-card-main">
                        <div class="card-label">Estimasi ({primary_name})</div>
                        <p class="card-value">{fmt_inr(primary_pred)}</p>
                        {idr_line}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_res2:
                st.markdown(
                    f"""
                    <div class="result-card-range">
                        <div class="card-label">Rentang Estimasi (+/- MAE)</div>
                        <p class="card-value">{fmt_inr(low_est)} - {fmt_inr(high_est)}</p>
                        <div class="card-sub">Segmen: {seg_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if len(selected_models) > 1:
                st.markdown("**Perbandingan Algoritma yang Dipilih**")
                comp_rows = []
                for name in selected_models:
                    p = preds[name]
                    r2_str = "-"
                    if df_eval is not None and name in df_eval["Model"].values:
                        r2_str = f"{float(df_eval.loc[df_eval['Model'] == name, 'Test_R2'].iloc[0]):.4f}"
                    row = {
                        "Algoritma": name + (" (Terbaik)" if name == "Random Forest" else ""),
                        "Nama": name,
                        "Estimasi Harga": fmt_inr(p),
                        "Nilai_INR": round(p, 0),
                        "R2 Uji": r2_str,
                    }
                    if show_idr:
                        row["Perkiraan IDR"] = fmt_idr(p)
                    comp_rows.append(row)

                comp_df = pd.DataFrame(comp_rows)

                chart = (
                    alt.Chart(comp_df)
                    .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8)
                    .encode(
                        x=alt.X("Nama:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Nilai_INR:Q", title="Estimasi (INR)"),
                        color=alt.Color(
                            "Nama:N",
                            scale=alt.Scale(
                                domain=list(PASTEL_COLORS.keys()),
                                range=list(PASTEL_COLORS.values()),
                            ),
                            legend=None,
                        ),
                        tooltip=["Nama", "Estimasi Harga", "R2 Uji"],
                    )
                    .properties(height=210)
                )
                st.altair_chart(chart, width="stretch")

                show_cols = [c for c in comp_df.columns if c not in ("Nilai_INR", "Nama")]
                st.dataframe(comp_df[show_cols], hide_index=True, width="stretch")
            else:
                st.markdown(
                    """
                    <div class="result-card-note">
                        Mode satu algoritma aktif. Pilih lebih dari satu algoritma di panel kiri untuk membandingkan hasil prediksi antar-model.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with st.expander("Lihat 3 Laptop Mirip di Dataset", expanded=False):
                similar_df = find_similar_laptops(df_feat, df_clean, input_dict, top_k=3)
                if "Price" in similar_df.columns:
                    similar_df["Harga Asli"] = similar_df["Price"].apply(fmt_inr)
                    similar_df = similar_df.drop(columns=["Price"])
                st.dataframe(similar_df, hide_index=True, width="stretch")
