"""Integration and sanity tests for the trained classifier pipeline and app helpers."""

from pathlib import Path

import joblib

from app import KAMUS_PATH, MODEL_PATH, predict_comment
from src.preprocessing import load_slang_dict, preprocess_text


def test_model_and_kamus_paths_exist():
    assert isinstance(MODEL_PATH, Path)
    assert MODEL_PATH.exists(), f"Missing model artifact at {MODEL_PATH}"
    assert KAMUS_PATH.exists(), f"Missing slang dictionary at {KAMUS_PATH}"


def test_pipeline_inference_contract():
    pipeline = joblib.load(MODEL_PATH)
    slang_dict = load_slang_dict(KAMUS_PATH)

    sample = preprocess_text("dasar lu goblok banget", slang_dict)
    proba = pipeline.predict_proba([sample])[0]
    assert len(proba) == 2
    assert 0.0 <= proba[0] <= 1.0
    assert 0.0 <= proba[1] <= 1.0
    assert abs((proba[0] + proba[1]) - 1.0) < 1e-6


def test_app_predict_comment_sanity():
    pipeline = joblib.load(MODEL_PATH)
    slang_dict = load_slang_dict(KAMUS_PATH)

    toxic_res = predict_comment("dasar goblok tolol bangsat lu!", pipeline, slang_dict)
    assert toxic_res["label"] == "TOXIC"
    assert toxic_res["confidence"] > 0.5

    clean_res = predict_comment("terima kasih banyak sudah membantu hari ini", pipeline, slang_dict)
    assert clean_res["label"] == "NON-TOXIC"
    assert clean_res["confidence"] > 0.5

    empty_res = predict_comment("RT USER https://t.co/xyz", pipeline, slang_dict)
    assert empty_res["label"] == "EMPTY"
