"""Unit tests for Indonesian text preprocessing and slang normalization."""

from src.preprocessing import DEFAULT_KAMUS_PATH, load_slang_dict, preprocess_text


def test_load_slang_dict():
    slang_dict = load_slang_dict(DEFAULT_KAMUS_PATH)
    assert len(slang_dict) > 10000
    assert slang_dict.get("yg") == "yang"
    assert slang_dict.get("bgt") == "banget"


def test_removes_twitter_artifacts_and_placeholders():
    text = "RT USER: @someone cek ini https://t.co/abc123 URL bagus bgt!"
    cleaned = preprocess_text(text, {"bgt": "banget"})
    assert "rt" not in cleaned.split()
    assert "user" not in cleaned.split()
    assert "pengguna" not in cleaned.split()
    assert "url" not in cleaned.split()
    assert "uniform" not in cleaned.split()
    assert "someone" not in cleaned.split()
    assert "http" not in cleaned
    assert cleaned == "cek ini bagus banget"


def test_removes_literal_escapes_without_gluing_words():
    text = r"AKU ITU AKU\n\nKU TAU\xf0\x9f\x98\xaa dasar bajingan\xf0\x9f\x98\xa1"
    cleaned = preprocess_text(text)
    assert "akunnku" not in cleaned
    assert "xf" not in cleaned
    assert cleaned == "aku itu aku ku tau dasar bajingan"


def test_digit_slang_normalized_before_digit_removal():
    slang_dict = {"t3tapjokowi": "tetap jokowi", "3x": "tiga kali"}
    text = "harga Rp 50.000 naik 3x t3tapjokowi!"
    cleaned = preprocess_text(text, slang_dict)
    assert "tiga kali" in cleaned
    assert "tetap jokowi" in cleaned
    assert "50" not in cleaned


def test_punctuation_separates_words():
    slang_dict = {"elu": "kamu"}
    cleaned = preprocess_text("elu?edan berkali-kali", slang_dict)
    assert cleaned == "kamu edan berkali kali"


def test_empty_and_non_string_inputs():
    assert preprocess_text("") == ""
    assert preprocess_text("   !!! https://example.com @user RT USER ") == ""
    assert preprocess_text(None) == ""  # type: ignore[arg-type]
