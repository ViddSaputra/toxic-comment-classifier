"""Streamlit web application for the Indonesian Toxic Comment Classifier."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import streamlit as st

from src.preprocessing import load_slang_dict, preprocess_text

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "model" / "pipeline_final.joblib"
KAMUS_PATH = ROOT_DIR / "data" / "new_kamusalay.csv"
METRICS_PATH = ROOT_DIR / "model" / "metrics.json"
MAX_INPUT_CHARS = 1000

TOXIC_EXAMPLES = [
    "lu bisa baca ga sih tolol",
    "dasar goblok banget sih",
    "mending lu diem aja bego",
]
NON_TOXIC_EXAMPLES = [
    "makasih bro udah bantu gue",
    "setuju sama pendapat lo",
    "wah bagus banget ini",
]


@st.cache_resource
def load_artifacts():
    """Load the trained classification pipeline and slang normalization dictionary."""
    pipeline = joblib.load(MODEL_PATH)
    slang_dict = load_slang_dict(KAMUS_PATH)
    metrics = None
    if METRICS_PATH.exists():
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return pipeline, slang_dict, metrics


def predict_comment(text: str, pipeline, slang_dict: dict[str, str]) -> dict:
    """Preprocess raw comment text and return prediction label, confidence, and normalized text."""
    clean_text = preprocess_text(text, slang_dict)
    if not clean_text:
        return {
            "label": "EMPTY",
            "confidence": 0.0,
            "prob_toxic": 0.0,
            "clean_text": "",
        }

    proba = pipeline.predict_proba([clean_text])[0]
    prob_non_toxic = float(proba[0])
    prob_toxic = float(proba[1])

    if prob_toxic >= 0.5:
        return {
            "label": "TOXIC",
            "confidence": prob_toxic,
            "prob_toxic": prob_toxic,
            "clean_text": clean_text,
        }
    return {
        "label": "NON-TOXIC",
        "confidence": prob_non_toxic,
        "prob_toxic": prob_toxic,
        "clean_text": clean_text,
    }


def main() -> None:
    st.set_page_config(
        page_title="Indonesian Toxic Comment Classifier",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("Indonesian Toxic Comment Classifier")
    st.write(
        "Mendeteksi komentar **toxic** (*hate speech* & *abusive language*) "
        "berbahasa Indonesia menggunakan TF-IDF + normalisasi slang."
    )

    pipeline, slang_dict, metrics = load_artifacts()

    if "comment_input" not in st.session_state:
        st.session_state.comment_input = ""

    user_input = st.text_area(
        label="Masukkan teks komentar:",
        key="comment_input",
        height=110,
        max_chars=MAX_INPUT_CHARS,
        placeholder="Tulis atau tempel komentar berbahasa Indonesia di sini...",
        label_visibility="collapsed",
    )

    submitted = st.button("Cek Komentar", type="primary", use_container_width=True)

    if submitted:
        if not user_input.strip():
            st.warning("Komentar tidak boleh kosong.")
        else:
            result = predict_comment(user_input, pipeline, slang_dict)
            if result["label"] == "EMPTY":
                st.warning(
                    "Teks tidak mengandung kata yang dapat dianalisis setelah pembersihan "
                    "(misalnya hanya berisi URL, mention, atau tanda baca)."
                )
            else:
                if result["label"] == "TOXIC":
                    st.error(f"**{result['label']}** — {result['confidence']:.1%} confidence")
                else:
                    st.success(f"**{result['label']}** — {result['confidence']:.1%} confidence")

                st.progress(result["confidence"])
                st.caption(f"Teks ternormalisasi: `{result['clean_text']}`")

    st.divider()

    st.caption("Coba cepat dengan contoh kalimat:")
    col_tox, col_non = st.columns(2)
    with col_tox:
        st.markdown("**Contoh Toxic**")
        for idx, example in enumerate(TOXIC_EXAMPLES):
            st.button(
                example,
                key=f"ex_tox_{idx}",
                use_container_width=True,
                on_click=lambda txt=example: st.session_state.update(comment_input=txt),
            )
    with col_non:
        st.markdown("**Contoh Non-Toxic**")
        for idx, example in enumerate(NON_TOXIC_EXAMPLES):
            st.button(
                example,
                key=f"ex_non_{idx}",
                use_container_width=True,
                on_click=lambda txt=example: st.session_state.update(comment_input=txt),
            )

    if metrics:
        test_m = metrics.get("test_metrics", {})
        with st.expander("Info Model & Keterbatasan"):
            st.markdown(
                f"- **Target Klasifikasi:** `{metrics.get('target_definition', 'HS | Abusive')}`\n"
                f"- **Model Terpilih:** `{metrics.get('selected_model', 'pipeline_final')}`\n"
                f"- **Test Accuracy:** `{test_m.get('accuracy', '-')}` | "
                f"**F1 (Toxic):** `{test_m.get('f1_toxic', '-')}` | "
                f"**ROC-AUC:** `{test_m.get('roc_auc', '-')}`"
            )
            st.caption(
                "Catatan: Model dilatih pada dataset Twitter Indonesia tahun 2018–2019 "
                "(Ibrohim & Budi, 2019). Komentar sarkasme halus atau topik di luar domain "
                "dataset mungkin tidak selalu terklasifikasi dengan sempurna."
            )
    else:
        st.caption(
            "Model dilatih pada data Twitter Indonesia (2018–2019). "
            "Hasil mungkin tidak akurat untuk semua konteks."
        )


if __name__ == "__main__":
    main()
