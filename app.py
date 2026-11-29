"""Aplikasi klasifikasi investasi sesuai laporan Categorical Naive Bayes.

Jalankan dari root repository: streamlit run app.py
Fungsi pengolahan dapat diimpor tanpa menjalankan antarmuka.
"""
from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import platform
import re
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import streamlit as st
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "investasi.csv"
FEATURES = ["Umur", "Status", "Penghasilan", "Hutang_Konsumtif"]
TARGET = "Investasi"
LABELS = ["Tidak", "Ya"]
CATEGORIES = {
    "Umur": ["Muda", "Paruh Baya", "Tua"],
    "Status": ["Lajang", "Menikah"],
    "Penghasilan": ["Tinggi", "Sedang", "Rendah"],
    "Hutang_Konsumtif": ["Ya", "Tidak"],
}
NAMES = {**{f: f for f in FEATURES}, "Hutang_Konsumtif": "Hutang konsumtif"}
ALPHA, N_SPLITS, SEED = 1.0, 5, 42
EXAMPLE = dict(zip(FEATURES, ["Paruh Baya", "Menikah", "Rendah", "Tidak"]))
PAGES = ["Ringkasan", "Data & Model", "Prediksi & Perhitungan", "Evaluasi Model", "36 Kombinasi", "Unduh Hasil"]
MAX_CSV_BYTES, MAX_ROWS = 5 * 1024 * 1024, 25000


class DataError(ValueError):
    """Pesan validasi yang dapat ditampilkan langsung kepada pengguna."""


def _header(value: str) -> str:
    key = re.sub(r"[\s_-]+", "_", str(value).strip()).casefold()
    aliases = {f.casefold(): f for f in FEATURES + [TARGET]}
    return aliases.get(key, str(value).strip())


def validate_training_data(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise DataError("Data pelatihan kosong. Masukkan data berlabel terlebih dahulu.")
    if len(frame) > MAX_ROWS:
        raise DataError(f"Maksimal {MAX_ROWS:,} baris untuk satu pengolahan.")
    frame = frame.copy()
    frame.columns = [_header(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise DataError("Nama kolom berulang. Gunakan satu kolom untuk setiap variabel.")
    missing = [c for c in FEATURES + [TARGET] if c not in frame.columns]
    if missing:
        raise DataError("Kolom belum lengkap: " + ", ".join(missing) + ".")
    result = frame[FEATURES + [TARGET]].copy().reset_index(drop=True)
    for col in result.columns:
        if result[col].isna().any():
            rows = (result.index[result[col].isna()] + 1).tolist()
            raise DataError(f"Kolom {NAMES.get(col, col)} kosong pada baris {rows[:8]}.")
        values = result[col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
        allowed = CATEGORIES.get(col, LABELS)
        canonical = {value.casefold(): value for value in allowed}
        normalized = values.str.casefold().map(canonical)
        if normalized.isna().any():
            bad = sorted(values[normalized.isna()].unique().tolist())
            raise DataError(
                f"Kategori {NAMES.get(col, col)} tidak dikenal: {', '.join(repr(v) for v in bad[:5])}. "
                f"Gunakan {', '.join(allowed)}."
            )
        result[col] = normalized.astype(object)
    counts = result[TARGET].value_counts()
    if set(counts.index) != set(LABELS):
        raise DataError("Data pelatihan harus memiliki kedua kelas Investasi: Ya dan Tidak.")
    if int(counts.min()) < N_SPLITS:
        raise DataError("Validasi 5-fold memerlukan minimal 5 data Ya dan 5 data Tidak.")
    return result


def read_training_csv(content: bytes) -> pd.DataFrame:
    if not content:
        raise DataError("Berkas CSV kosong.")
    if len(content) > MAX_CSV_BYTES:
        raise DataError("Ukuran CSV maksimal 5 MB.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataError("Simpan CSV menggunakan UTF-8 agar dapat dibaca.") from exc
    try:
        try:
            dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
        original_header = next(csv.reader(io.StringIO(text), delimiter=sep))
        header = [_header(value) for value in original_header]
        if len(header) != len(set(header)):
            raise DataError("Nama kolom CSV berulang. Periksa baris judul kolom.")
        frame = pd.read_csv(io.StringIO(text), sep=sep, dtype="string", nrows=MAX_ROWS + 1)
    except DataError:
        raise
    except (pd.errors.ParserError, pd.errors.EmptyDataError, StopIteration, csv.Error) as exc:
        raise DataError("Format CSV tidak dapat dibaca. Gunakan template data yang disediakan.") from exc
    return validate_training_data(frame)


def default_data() -> pd.DataFrame:
    try:
        return read_training_csv(DATA_PATH.read_bytes())
    except OSError as exc:
        raise DataError("Dataset bawaan belum ditemukan. Pastikan data/investasi.csv ikut diunggah ke GitHub.") from exc


def dataset_signature(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def make_model() -> Pipeline:
    return Pipeline([
        ("encoder", OrdinalEncoder(categories=[CATEGORIES[f] for f in FEATURES], dtype=np.int64)),
        ("nb", CategoricalNB(alpha=ALPHA, fit_prior=True, min_categories=[len(CATEGORIES[f]) for f in FEATURES])),
    ])


def validate_profile(profile: dict) -> dict:
    clean = {}
    for feature in FEATURES:
        value = profile.get(feature)
        if value not in CATEGORIES[feature]:
            raise DataError(f"Pilih kategori {NAMES[feature]} yang tersedia.")
        clean[feature] = value
    return clean


def manual_calculation(frame: pd.DataFrame, profile: dict, alpha: float = ALPHA) -> dict:
    """Hitung prior, likelihood, skor, dan posterior tanpa melatih pada profil baru."""
    if not np.isfinite(alpha) or alpha < 0:
        raise DataError("Alpha harus berupa angka tidak negatif.")
    profile = validate_profile(profile)
    details, scores = [], []
    for label in LABELS:
        subset = frame.loc[frame[TARGET] == label]
        if subset.empty:
            raise DataError("Kedua kelas harus tersedia untuk perhitungan probabilitas.")
        prior = len(subset) / len(frame)
        terms, fractions = [], []
        for feature in FEATURES:
            count = int((subset[feature] == profile[feature]).sum())
            k = len(CATEGORIES[feature])
            numerator, denominator = count + alpha, len(subset) + alpha * k
            probability = numerator / denominator
            terms.append(probability)
            fractions.append(f"{numerator:g}/{denominator:g}")
            details.append({
                "Kelas": label, "Fitur": NAMES[feature], "Nilai": profile[feature],
                "Frekuensi": count, "Jumlah kelas": len(subset), "Jumlah kategori": k,
                "Pembilang": numerator, "Penyebut": denominator, "Probabilitas": probability,
            })
        scores.append({
            "Kelas": label, "Prior": prior, "Skor": prior * float(np.prod(terms)),
            "Perkalian": f"{len(subset)}/{len(frame)} × " + " × ".join(fractions),
        })
    summary = pd.DataFrame(scores)
    total = float(summary["Skor"].sum())
    summary["Posterior"] = summary["Skor"] / total if total > 0 else np.nan
    return {"detail": pd.DataFrame(details), "summary": summary, "defined": total > 0, "alpha": alpha}


def probability_tables(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    prior, likelihood = [], []
    for label in LABELS:
        subset = frame.loc[frame[TARGET] == label]
        prior.append({"Kelas": label, "Jumlah": len(subset), "Total": len(frame), "Prior": len(subset) / len(frame)})
        for feature, values in CATEGORIES.items():
            for value in values:
                count = int((subset[feature] == value).sum())
                likelihood.append({
                    "Kelas": label, "Fitur": feature, "Kategori": value, "Frekuensi": count,
                    "Pembilang": count + ALPHA, "Penyebut": len(subset) + ALPHA * len(values),
                    "Probabilitas": (count + ALPHA) / (len(subset) + ALPHA * len(values)),
                })
    return pd.DataFrame(prior), pd.DataFrame(likelihood)


def combination_predictions(frame: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    combinations = pd.DataFrame(itertools.product(*(CATEGORIES[f] for f in FEATURES)), columns=FEATURES)
    # Repeated observations remain in training. The overview preserves all observed labels.
    observed = frame.groupby(FEATURES, sort=False, dropna=False)[TARGET].agg(
        lambda s: " / ".join(label for label in LABELS if label in set(s))
    ).reset_index().rename(columns={TARGET: "Investasi_Asli"})
    result = combinations.merge(observed, on=FEATURES, how="left", validate="one_to_one")
    unknown = result["Investasi_Asli"].isna()
    probabilities = model.predict_proba(result[FEATURES])
    classes = list(model.named_steps["nb"].classes_)
    result.insert(0, "No", np.arange(1, 37))
    result["Prediksi_Naive_Bayes"] = model.predict(result[FEATURES])
    for label in LABELS:
        result[f"P_{label}"] = probabilities[:, classes.index(label)]
    result["Investasi_Dilengkapi"] = result["Investasi_Asli"].where(~unknown, result["Prediksi_Naive_Bayes"])
    result["Sumber_label"] = np.where(unknown, "Prediksi model", "Label asli data latih")
    result["Investasi_Asli"] = result["Investasi_Asli"].fillna("???")
    return result


def build_bundle(frame: pd.DataFrame) -> dict:
    frame = validate_training_data(frame)
    x, y = frame[FEATURES], frame[TARGET]
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    predictions = np.empty(len(frame), dtype=object)
    probabilities = np.zeros((len(frame), 2))
    assigned_fold = np.zeros(len(frame), dtype=int)
    seen = np.zeros(len(frame), dtype=int)
    folds = []
    for fold, (train, valid) in enumerate(cv.split(x, y), start=1):
        assert not set(train).intersection(valid)
        model = make_model()
        model.fit(x.iloc[train], y.iloc[train])
        pred = model.predict(x.iloc[valid])
        proba = model.predict_proba(x.iloc[valid])
        classes = list(model.named_steps["nb"].classes_)
        predictions[valid] = pred
        assigned_fold[valid] = fold
        seen[valid] += 1
        for j, label in enumerate(LABELS):
            probabilities[valid, j] = proba[:, classes.index(label)]
        actual = y.iloc[valid]
        folds.append({
            "Fold": fold, "Jumlah_latih": len(train), "Jumlah_validasi": len(valid),
            "No_baris_validasi": ", ".join(str(i + 1) for i in valid),
            "Benar": int((actual.to_numpy() == pred).sum()),
            "Akurasi": accuracy_score(actual, pred),
            "Precision_Ya": precision_score(actual, pred, pos_label="Ya", zero_division=0),
            "Recall_Ya": recall_score(actual, pred, pos_label="Ya", zero_division=0),
            "F1_Ya": f1_score(actual, pred, pos_label="Ya", zero_division=0),
        })
    assert (seen == 1).all()
    assert np.allclose(probabilities.sum(axis=1), 1)
    oof = frame[FEATURES].copy()
    oof.insert(0, "No", np.arange(1, len(frame) + 1))
    oof["Fold"], oof["Label_asli"], oof["Prediksi_OOF"] = assigned_fold, y.to_numpy(), predictions
    oof["P_Tidak"], oof["P_Ya"] = probabilities[:, 0], probabilities[:, 1]
    oof["Hasil"] = np.where(y.to_numpy() == predictions, "Benar", "Salah")
    matrix = confusion_matrix(y, predictions, labels=LABELS)
    metrics = pd.DataFrame({
        "Metrik": ["Akurasi", "Precision Ya", "Recall Ya", "F1-score Ya"],
        "Nilai": [accuracy_score(y, predictions),
                  precision_score(y, predictions, pos_label="Ya", zero_division=0),
                  recall_score(y, predictions, pos_label="Ya", zero_division=0),
                  f1_score(y, predictions, pos_label="Ya", zero_division=0)],
    })
    metrics["Persen"] = 100 * metrics["Nilai"]
    final = make_model().fit(x, y)
    prior, likelihood = probability_tables(frame)
    all_combinations = combination_predictions(frame, final)
    counts = y.value_counts()
    majority = max(LABELS, key=lambda c: int(counts[c]))
    return {
        "data": frame, "model": final, "matrix": matrix, "metrics": metrics,
        "folds": pd.DataFrame(folds), "oof": oof, "prior": prior, "likelihood": likelihood,
        "combinations": all_combinations,
        "unknown": all_combinations.loc[all_combinations["Investasi_Asli"] == "???"].copy(),
        "classification_report": pd.DataFrame(classification_report(y, predictions, labels=LABELS, output_dict=True, zero_division=0)).T,
        "majority": majority, "baseline": float(counts[majority] / len(frame)),
        "signature": dataset_signature(frame),
    }


def predict_profile(bundle: dict, profile: dict) -> dict:
    profile = validate_profile(profile)
    sample = pd.DataFrame([profile], columns=FEATURES)
    model = bundle["model"]
    classes = list(model.named_steps["nb"].classes_)
    proba = model.predict_proba(sample)[0]
    manual = manual_calculation(bundle["data"], profile)
    np.testing.assert_allclose(proba, manual["summary"].set_index("Kelas").loc[classes, "Posterior"].to_numpy(), atol=1e-12)
    return {
        "profile": profile, "prediction": str(model.predict(sample)[0]),
        "probabilities": {label: float(proba[classes.index(label)]) for label in LABELS},
        "manual": manual, "without_smoothing": manual_calculation(bundle["data"], profile, 0.0),
    }


def csv_bytes(frame: pd.DataFrame, index: bool = False) -> bytes:
    return frame.to_csv(index=index).encode("utf-8-sig")


def confusion_figure(matrix: np.ndarray):
    fig, ax = plt.subplots(figsize=(5.4, 4.4), facecolor="white")
    ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Confusion Matrix — Stratified 5-Fold OOF", fontsize=11, pad=14)
    ax.set_xlabel("Kelas prediksi")
    ax.set_ylabel("Kelas aktual")
    fig.tight_layout()
    return fig


def result_archive(bundle: dict, prediction: dict, source_name: str) -> bytes:
    comparison = pd.concat([
        prediction["manual"]["summary"].assign(Metode="Laplace alpha=1"),
        prediction["without_smoothing"]["summary"].assign(Metode="Tanpa smoothing"),
    ], ignore_index=True)
    profile = pd.DataFrame([{**prediction["profile"], "Prediksi": prediction["prediction"],
                             **{f"P_{k}": v for k, v in prediction["probabilities"].items()}}])
    mapping = pd.DataFrame([{"Fitur": f, "Kategori": v, "Kode": i} for f, vs in CATEGORIES.items() for i, v in enumerate(vs)])
    tables = {
        "01_data_pelatihan.csv": bundle["data"], "02_kode_kategori.csv": mapping,
        "03_probabilitas_prior.csv": bundle["prior"], "04_probabilitas_bersyarat.csv": bundle["likelihood"],
        "05_detail_perhitungan_profil.csv": prediction["manual"]["detail"],
        "06_perbandingan_perhitungan.csv": comparison, "07_evaluasi_per_fold.csv": bundle["folds"],
        "08_prediksi_validasi_oof.csv": bundle["oof"], "09_metrik_validasi_oof.csv": bundle["metrics"],
        "10_prediksi_profil.csv": profile, "11_prediksi_kombinasi_kosong.csv": bundle["unknown"],
        "12_tabel_lengkap_36_kombinasi.csv": bundle["combinations"],
    }
    config = {
        "algoritma": "CategoricalNB", "alpha": ALPHA, "n_splits": N_SPLITS,
        "shuffle": True, "random_state": SEED, "kelas_positif": "Ya",
        "jumlah_data": len(bundle["data"]), "kategori": CATEGORIES,
        "sumber": source_name, "sha256_data": bundle["signature"],
        "python": platform.python_version(), "streamlit": st.__version__,
        "scikit_learn": sklearn.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
    }
    tn, fp, fn, tp = bundle["matrix"].ravel()
    lines = ["HASIL PENGOLAHAN NAIVE BAYES INVESTASI", f"Sumber: {source_name}",
             f"Data berlabel: {len(bundle['data'])}", "Alpha=1; 5-fold; shuffle=True; seed=42.",
             f"TN={tn}; FP={fp}; FN={fn}; TP={tp}."]
    lines += [f"{r.Metrik}: {r.Persen:.2f}%" for r in bundle["metrics"].itertuples(index=False)]
    lines += [f"Prediksi profil: {prediction['prediction']}",
              "Probabilitas profil berbeda dari akurasi validasi.",
              "Label asli dipertahankan; kombinasi tanpa label diisi prediksi model."]
    fig = confusion_figure(bundle["matrix"])
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, frame in tables.items():
            archive.writestr(name, csv_bytes(frame))
        archive.writestr("13_confusion_matrix.csv", csv_bytes(pd.DataFrame(bundle["matrix"], index=LABELS, columns=LABELS), index=True))
        archive.writestr("14_classification_report.csv", csv_bytes(bundle["classification_report"], index=True))
        archive.writestr("15_confusion_matrix.png", png.getvalue())
        archive.writestr("16_konfigurasi.json", json.dumps(config, ensure_ascii=False, indent=2))
        archive.writestr("17_ringkasan_hasil.txt", "\n".join(lines))
    return output.getvalue()


# ----------------------------- Antarmuka ---------------------------------

def percent(value: float, digits: int = 2) -> str:
    return f"{value * 100:.{digits}f}".replace(".", ",") + "%"


def shown(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns=NAMES)


def goto(page: str):
    st.session_state["menu"] = page


def configure_ui():
    st.set_page_config(page_title="InvestasiLab | Naive Bayes", page_icon="📊", layout="wide")
    st.markdown("""
    <style>
    .stApp { background:#f5f7fb; }
    .block-container { padding-top:4rem; padding-bottom:3rem; max-width:1240px; }
    [data-testid="stSidebar"] { background:#ffffff; border-right:1px solid #e3e9f1; }
    [data-testid="stSidebar"] .block-container { padding-top:1.4rem; }
    [data-testid="stMetric"] { background:#fff; border:1px solid #e3e9f1; border-radius:14px; padding:18px 20px; }
    [data-testid="stMetricLabel"] { color:#53657b; }
    [data-testid="stMetricValue"] { color:#142b45; font-weight:650; }
    h1,h2,h3 { color:#142b45; letter-spacing:-0.025em; }
    .brand { display:flex; gap:12px; align-items:center; margin:0 0 24px; }
    .brand-symbol { background:#0f766e; color:#fff; border-radius:12px; padding:11px 12px; font-weight:750; font-size:21px; }
    .brand-title { color:#142b45; font-size:23px; font-weight:750; line-height:1.2; }
    .brand-sub { color:#718096; font-size:12px; margin-top:3px; }
    .hero { padding:26px 30px; background:#e9f4f1; border-radius:18px; margin:6px 0 24px; }
    .hero h1 { margin:6px 0 10px; font-size:2rem; line-height:1.2; }
    .hero p { margin:0; color:#425b66; max-width:760px; line-height:1.65; }
    .eyebrow { color:#0b7068; font-size:11px; letter-spacing:.16em; font-weight:750; }
    .section-note { color:#677b8e; font-size:14px; line-height:1.6; }
    .result { background:#e9f4f1; border-radius:16px; padding:24px 28px; margin:16px 0; }
    .result .result-label { font-size:13px; color:#46676a; }
    .result h2 { margin:4px 0; font-size:2rem; color:#0b625c; }
    .result p { margin:4px 0 0; color:#456068; }
    .footer-note { margin-top:34px; color:#728194; font-size:12px; border-top:1px solid #e3e9f1; padding-top:14px; }
    @media(max-width:700px) {
      .block-container { padding:3.5rem 1rem 2rem; }
      .hero { padding:20px; }
      .hero h1 { font-size:1.65rem; }
    }
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, description: str):
    st.caption("INVESTASILAB  /  NAIVE BAYES")
    st.title(title)
    st.markdown(f'<p class="section-note">{description}</p>', unsafe_allow_html=True)


def metric_row(bundle: dict):
    for col, row in zip(st.columns(4), bundle["metrics"].itertuples(index=False)):
        col.metric(row.Metrik, percent(row.Nilai))


def render_overview(bundle: dict):
    st.caption("INVESTASILAB  /  RINGKASAN")
    st.markdown('''<section class="hero"><div class="eyebrow">CATEGORICAL NAIVE BAYES</div>
    <h1>Klasifikasi Investasi</h1><p>Bangun model dari data kategorikal, telusuri perhitungannya,
    dan periksa hasil prediksi melalui validasi silang.</p></section>''', unsafe_allow_html=True)
    example = predict_profile(bundle, EXAMPLE)
    a, b, c, d = st.columns(4)
    a.metric("Data berlabel", str(len(bundle["data"])))
    b.metric("Kombinasi kosong", str(len(bundle["unknown"])))
    c.metric("Akurasi OOF", percent(bundle["metrics"].iloc[0]["Nilai"]))
    d.metric("Prediksi contoh soal", example["prediction"])
    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Komposisi data pelatihan")
        counts = bundle["data"][TARGET].value_counts().reindex(LABELS)
        fig, ax = plt.subplots(figsize=(6, 2.8), facecolor="white")
        ax.barh(LABELS, counts, color=["#7c91a6", "#13857b"], height=0.45)
        ax.set_xlim(0, max(counts) * 1.25)
        ax.set_xlabel("Jumlah data")
        for y, value in enumerate(counts):
            ax.text(value + max(counts)*0.025, y, str(value), va="center", color="#142b45", fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Data aktif: " + st.session_state["source_name"])
    with right, st.container(border=True):
        st.subheader("Contoh dari laporan")
        st.write("**Paruh Baya · Menikah · Rendah · Hutang Tidak**")
        st.metric("Probabilitas Ya", percent(example["probabilities"]["Ya"]))
        st.caption("Model akhir dilatih menggunakan seluruh data berlabel yang aktif.")
        st.button("Coba prediksi", type="primary", on_click=goto, args=("Prediksi & Perhitungan",), width="stretch")
        st.button("Lihat evaluasi model", on_click=goto, args=("Evaluasi Model",), width="stretch")
    st.subheader("Alur pengolahan")
    for col, title, text in zip(st.columns(3), ["01  Data & model", "02  Evaluasi OOF", "03  Prediksi baru"],
        ["Periksa kategori dan bentuk probabilitas kelas.", "Uji tiap baris satu kali di luar pelatihannya.", "Hitung kelas dan probabilitas profil masukan."]):
        with col, st.container(border=True):
            st.markdown("**" + title + "**")
            st.caption(text)
    st.caption("Konfigurasi laporan: alpha = 1 · Stratified 5-Fold · random_state = 42. Probabilitas profil berbeda dari akurasi validasi.")


def render_data(bundle: dict):
    page_header("Data & Pembentukan Model", "Gunakan data laporan, edit tabel secara langsung, atau unggah CSV dengan kategori yang sama.")
    with st.container(border=True):
        source = st.radio("Sumber data untuk model", ["Data laporan", "Edit tabel", "Unggah CSV"], horizontal=True, key="source_choice")
        upload = st.file_uploader("Pilih data pelatihan CSV", type=["csv"], key="training_upload") if source == "Unggah CSV" else None
        edited = None
        if source == "Edit tabel":
            st.caption("Ubah kategori, tambahkan baris, atau hapus baris. Pilih Bangun model & evaluasi untuk menerapkan perubahan.")
            edited = st.data_editor(
                bundle["data"], key="training_editor_" + bundle["signature"],
                num_rows="dynamic", hide_index=True, width="stretch",
                column_config={
                    column: st.column_config.SelectboxColumn(
                        NAMES.get(column, column), options=CATEGORIES.get(column, LABELS), required=True,
                    ) for column in FEATURES + [TARGET]
                },
            )
        st.caption("CSV wajib berisi Umur, Status, Penghasilan, Hutang_Konsumtif, dan Investasi. Label target: Ya/Tidak.")
        with st.form("train_model_form"):
            a, b, c = st.columns(3)
            a.metric("Laplace smoothing", "α = 1")
            b.metric("Validasi", "5 fold")
            c.metric("Random state", "42")
            train_clicked = st.form_submit_button("Bangun model & evaluasi", type="primary", width="stretch")
        if train_clicked:
            try:
                if source == "Unggah CSV" and upload is None:
                    raise DataError("Pilih berkas CSV terlebih dahulu, lalu bangun model.")
                with st.spinner("Menghitung probabilitas dan prediksi validasi..."):
                    if source == "Edit tabel":
                        frame = validate_training_data(edited)
                        source_name = "Tabel yang diedit pada sesi ini"
                    elif source == "Unggah CSV":
                        frame = read_training_csv(upload.getvalue())
                        source_name = upload.name
                    else:
                        frame = default_data()
                        source_name = "Data laporan (investasi.csv)"
                    st.session_state["bundle"] = st.session_state["compute"](frame)
                    st.session_state["source_name"] = source_name
                    st.session_state["profile"] = EXAMPLE.copy()
                    st.session_state["model_message"] = "Model dan evaluasi berhasil diperbarui."
                st.rerun()
            except DataError as exc:
                st.error(str(exc))
    if st.session_state.pop("model_message", None):
        st.success("Model dan evaluasi berhasil diperbarui.")
    st.subheader("Dataset yang sedang digunakan")
    st.caption(st.session_state["source_name"] + f" · {len(bundle['data'])} baris berlabel")
    display = bundle["data"].copy()
    display.insert(0, "No", np.arange(1, len(display) + 1))
    st.dataframe(shown(display), hide_index=True, width="stretch")
    st.download_button("Unduh dataset aktif", csv_bytes(bundle["data"]), "investasi_data_aktif.csv", "text/csv", key="download_active_data")
    repeated = int(bundle["data"].duplicated(subset=FEATURES).sum())
    if repeated:
        st.info(f"Terdapat {repeated} observasi dengan profil berulang. Frekuensinya tetap digunakan; label beragam dipertahankan pada tabel kombinasi.")
    st.download_button("Unduh template / data laporan", DATA_PATH.read_bytes(), "investasi.csv", "text/csv", key="download_template")
    with st.expander("Pemetaan kategori dan data hasil encoding"):
        mapping = pd.DataFrame([{"Fitur": NAMES[f], "Kategori": value, "Kode": i} for f, vs in CATEGORIES.items() for i, value in enumerate(vs)])
        st.dataframe(mapping, hide_index=True, width="stretch")
        encoded = pd.DataFrame(bundle["model"].named_steps["encoder"].transform(bundle["data"][FEATURES]), columns=FEATURES)
        encoded[TARGET] = bundle["data"][TARGET]
        st.dataframe(encoded, hide_index=True, width="stretch")
    st.subheader("Probabilitas yang membentuk model")
    p, likelihood = st.tabs(["Probabilitas awal", "Probabilitas bersyarat"])
    with p:
        st.latex(r"P(C)=\frac{N_C}{N}")
        st.dataframe(bundle["prior"], hide_index=True, width="stretch")
    with likelihood:
        st.latex(r"P(x_i=v\mid C)=\frac{N_{i,v,C}+\alpha}{N_C+\alpha K_i}")
        st.dataframe(bundle["likelihood"], hide_index=True, width="stretch")
        st.caption("Kᵢ: jumlah kategori pada fitur i. Encoder dan model dibentuk kembali pada bagian pelatihan setiap fold.")


def render_prediction(bundle: dict):
    page_header("Prediksi & Perhitungan Bayes", "Pilih empat atribut. Telusuri peluang setiap kelas dan bandingkan dengan perhitungan tanpa smoothing.")
    with st.form("prediction_form"):
        a, b = st.columns(2)
        current = st.session_state["profile"]
        selections = {}
        for col, feature in zip([a, b, a, b], FEATURES):
            selections[feature] = col.selectbox(NAMES[feature], CATEGORIES[feature], index=CATEGORIES[feature].index(current[feature]), key="input_"+feature)
        submitted = st.form_submit_button("Hitung prediksi", type="primary", width="stretch")
    if submitted:
        st.session_state["profile"] = selections.copy()
    result = predict_profile(bundle, st.session_state["profile"])
    label = result["prediction"]
    confidence = result["probabilities"][label]
    st.markdown(f'<div class="result"><div class="result-label">HASIL KLASIFIKASI INVESTASI</div><h2>{label}</h2><p>Probabilitas kelas {label}: <strong>{percent(confidence)}</strong></p></div>', unsafe_allow_html=True)
    st.caption("Profil yang dihitung: " + " · ".join(result["profile"].values()))
    a, b = st.columns(2)
    a.metric("Probabilitas Tidak", percent(result["probabilities"]["Tidak"]))
    b.metric("Probabilitas Ya", percent(result["probabilities"]["Ya"]))
    st.caption("Probabilitas ini merupakan keluaran model pada profil di atas; akurasi validasi tersedia pada menu Evaluasi Model.")
    tabs = st.tabs(["Langkah perhitungan", "Tanpa smoothing", "Rumus"])
    with tabs[0]:
        st.markdown("**1. Probabilitas awal kelas**")
        st.dataframe(bundle["prior"], hide_index=True, width="stretch")
        st.markdown("**2. Probabilitas setiap atribut pada masing-masing kelas**")
        st.dataframe(result["manual"]["detail"], hide_index=True, width="stretch")
        st.markdown("**3. Perkalian skor dan normalisasi**")
        summary = result["manual"]["summary"]
        st.dataframe(summary, hide_index=True, width="stretch")
        for row in summary.itertuples(index=False):
            st.write(f"**Skor {row.Kelas}** = {row.Perkalian} = {row.Skor:.12f}")
        st.success("Probabilitas manual konsisten dengan keluaran CategoricalNB.")
    with tabs[1]:
        st.caption("Pembanding perhitungan alpha=0. Model utama dan evaluasi tetap menggunakan alpha=1.")
        raw = result["without_smoothing"]
        st.dataframe(raw["detail"], hide_index=True, width="stretch")
        if raw["defined"]:
            comparison = pd.concat([result["manual"]["summary"].assign(Metode="Alpha = 1"), raw["summary"].assign(Metode="Alpha = 0")], ignore_index=True)
            st.dataframe(comparison[["Metode", "Kelas", "Skor", "Posterior"]], hide_index=True, width="stretch")
        else:
            st.info("Tanpa smoothing, skor kedua kelas nol untuk profil ini. Posterior tidak dapat dinormalisasi; model utama alpha=1 tetap dapat digunakan.")
    with tabs[2]:
        st.latex(r"S(C)=P(C)\prod_{i=1}^{4}P(x_i\mid C)")
        st.latex(r"P(C\mid x)=\frac{S(C)}{S(Ya)+S(Tidak)}")
        st.latex(r"\widehat C=\underset{C}{\arg\max}\;S(C)")


def render_evaluation(bundle: dict):
    page_header("Evaluasi Model", "Hasil dihitung dari gabungan prediksi out-of-fold. Setiap baris diprediksi satu kali ketika menjadi data validasi.")
    metric_row(bundle)
    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Confusion matrix OOF")
        fig = confusion_figure(bundle["matrix"])
        st.pyplot(fig)
        plt.close(fig)
    with right, st.container(border=True):
        tn, fp, fn, tp = (int(x) for x in bundle["matrix"].ravel())
        st.subheader("Rincian prediksi")
        st.dataframe(pd.DataFrame({"Komponen": ["TN", "FP", "FN", "TP"], "Jumlah": [tn, fp, fn, tp],
                                  "Arti": ["Tidak → Tidak", "Tidak → Ya", "Ya → Tidak", "Ya → Ya"]}), hide_index=True, width="stretch")
        st.write(f"**{tn + tp} benar** dari {len(bundle['data'])} data validasi.")
        st.metric(f"Pembanding selalu {bundle['majority']}", percent(bundle["baseline"]))
        st.caption("Pembanding deskriptif dari proporsi kelas terbanyak, bukan eksperimen validasi tambahan.")
    folds, cases, formulas = st.tabs(["Hasil per fold", "Prediksi tiap data", "Rumus evaluasi"])
    with folds:
        st.dataframe(bundle["folds"], hide_index=True, width="stretch")
        st.caption("Ukuran fold dapat berbeda. Metrik utama menggunakan seluruh prediksi OOF, sehingga bobot setiap data sama.")
    with cases:
        only_errors = st.checkbox("Tampilkan prediksi yang salah saja", key="only_errors")
        frame = bundle["oof"].loc[bundle["oof"]["Hasil"] == "Salah"] if only_errors else bundle["oof"]
        st.dataframe(shown(frame), hide_index=True, width="stretch")
        with st.expander("Classification report per kelas"):
            st.dataframe(bundle["classification_report"], width="stretch")
    with formulas:
        st.latex(r"Accuracy=\frac{TP+TN}{TP+TN+FP+FN}")
        st.latex(r"Precision=\frac{TP}{TP+FP},\quad Recall=\frac{TP}{TP+FN}")
        st.latex(r"F_1=\frac{2TP}{2TP+FP+FN}")
    st.info("Evaluasi ini menggambarkan dataset yang aktif. Data laporan hanya berjumlah 19 contoh; kemampuan pada data lain memerlukan pengujian tambahan.")


def render_combinations(bundle: dict):
    page_header("36 Kombinasi Kategori", "Lihat seluruh kombinasi atribut. Label asli dipertahankan dan bagian kosong dilengkapi menggunakan model akhir.")
    a, b, c = st.columns(3)
    a.metric("Seluruh kombinasi", "36")
    b.metric("Profil berlabel", str(36 - len(bundle["unknown"])))
    c.metric("Profil tanpa label", str(len(bundle["unknown"])))
    mode = st.radio("Tampilkan kombinasi", ["Bagian yang diprediksi", "Semua 36 kombinasi"], horizontal=True, key="combination_mode")
    table = bundle["unknown"] if mode == "Bagian yang diprediksi" else bundle["combinations"]
    if table.empty:
        st.info("Seluruh kombinasi sudah memiliki observasi berlabel pada dataset aktif.")
    else:
        st.dataframe(shown(table), hide_index=True, width="stretch", height=540)
    st.download_button("Unduh tabel yang ditampilkan", csv_bytes(table), "kombinasi_investasi.csv", "text/csv", key="download_combinations")
    st.caption("Investasi_Asli: label pada data latih. Prediksi_Naive_Bayes: keluaran model. Investasi_Dilengkapi: mempertahankan label asli dan mengisi bagian kosong.")
    st.caption("Kombinasi tanpa label belum dapat dinilai benar atau salah karena target aktualnya belum tersedia.")


def render_exports(bundle: dict):
    page_header("Unduh Hasil Pengolahan", "Simpan tabel perhitungan, evaluasi, prediksi, gambar, dan konfigurasi untuk dokumentasi laporan.")
    result = predict_profile(bundle, st.session_state["profile"])
    with st.container(border=True):
        st.subheader("Paket hasil lengkap")
        st.write("17 berkas: dataset, encoding, prior, likelihood, perhitungan profil, hasil 5-fold, prediksi OOF, metrik, kombinasi, confusion matrix, serta konfigurasi.")
        st.caption("Profil perhitungan: " + " · ".join(result["profile"].values()))
        st.download_button("Unduh semua hasil (.zip)", result_archive(bundle, result, st.session_state["source_name"]),
                           "hasil_naive_bayes_investasi.zip", "application/zip", type="primary", width="stretch", key="download_archive")
    a, b = st.columns(2)
    with a:
        st.download_button("Unduh metrik evaluasi (.csv)", csv_bytes(bundle["metrics"]), "metrik_oof.csv", "text/csv", width="stretch", key="download_metrics")
    with b:
        st.download_button("Unduh prediksi validasi (.csv)", csv_bytes(bundle["oof"]), "prediksi_oof.csv", "text/csv", width="stretch", key="download_oof")
    with st.expander("Catatan kesesuaian dengan laporan"):
        st.write("Data bawaan disalin dari 19 baris pada laporan. Algoritma, domain kategori, alpha satu, pembagian lima fold, dan seed 42 dipertahankan.")
        st.write("Model dan seluruh nilai ditentukan dari data aktif. Jika CSV diganti, hasil dapat berbeda dari laporan.")
        st.write("Unggahan hanya berlaku pada sesi aplikasi dan tidak mengubah berkas data di repository GitHub.")


def main():
    configure_ui()
    if "compute" not in st.session_state:
        st.session_state["compute"] = st.cache_data(show_spinner=False, max_entries=12)(build_bundle)
    if "bundle" not in st.session_state:
        try:
            with st.spinner("Menyiapkan model dari data laporan..."):
                st.session_state["bundle"] = st.session_state["compute"](default_data())
            st.session_state["source_name"] = "Data laporan (investasi.csv)"
            st.session_state["profile"] = EXAMPLE.copy()
        except DataError as exc:
            st.error(str(exc))
            st.stop()
    bundle = st.session_state["bundle"]
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-symbol">NB</div><div><div class="brand-title">InvestasiLab</div><div class="brand-sub">Klasifikasi & perhitungan Bayes</div></div></div>', unsafe_allow_html=True)
        page = st.radio("Menu aplikasi", PAGES, key="menu", label_visibility="collapsed")
        st.divider()
        st.caption("MODEL AKTIF")
        st.write("**Categorical Naive Bayes**")
        st.caption(f"{len(bundle['data'])} data · 4 fitur · 2 kelas")
        st.caption("Alpha 1 · Validasi 5-fold · Seed 42")
    renderers = dict(zip(PAGES, [render_overview, render_data, render_prediction, render_evaluation, render_combinations, render_exports]))
    renderers[page](bundle)
    st.markdown('<div class="footer-note">InvestasiLab · Implementasi Naive Bayes untuk klasifikasi status investasi · Python & Streamlit</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
