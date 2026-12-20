# Indonesian Toxic Comment Classifier

Aplikasi web berbasis **Streamlit** dan **scikit-learn** untuk mendeteksi komentar berbahasa Indonesia yang mengandung unsur **toxic** (*hate speech* & *abusive language*), lengkap dengan normalisasi slang bahasa Indonesia (`new_kamusalay.csv`).

**🔗 Live Demo:** https://huggingface.co/spaces/Viddwny/toxic-comment-classifier

---

## Latar Belakang & Tujuan

Moderasi otomatis untuk teks berbahasa Indonesia memiliki tantangan tersendiri karena tingginya variasi bahasa gaul, singkatan, typo, dan artefak media sosial. Project ini membangun pipeline klasifikasi teks *end-to-end* yang modular — mulai dari eksplorasi data, pembersihan & normalisasi slang, pelatihan & perbandingan model, hingga web app interaktif yang siap dijalankan secara lokal maupun di-deploy.

### Definisi Target (`HS | Abusive`)
Dataset asli memisahkan label **Hate Speech (`HS`)** dan **Abusive Language (`Abusive`)**. Pada versi yang telah diperbarui, target klasifikasi digabungkan menjadi:

```text
toxic = 1  jika (HS == 1) ATAU (Abusive == 1)
toxic = 0  jika (HS == 0) DAN  (Abusive == 0)
```

Pendekatan ini mencegah kata umpatan/kasar non-politik lolos sebagai `NON-TOXIC` saat digunakan untuk moderasi komentar umum.

---

## Dataset

- **Sumber:** [Indonesian Abusive and Hate Speech Twitter Text](https://github.com/okkyibrohim/id-multi-label-hate-speech-and-abusive-language-detection) (Ibrohim & Budi, 2019)
- **Ukuran:** 13.169 tweet mentah → **13.044** tweet unik setelah deduplikasi → **13.031** tweet siap latih setelah pembersihan (7.258 toxic / 5.773 non-toxic)
- **Kamus Slang:** `data/new_kamusalay.csv` (15.167 entri untuk menormalisasi kata gaul/typo seperti `"gw"` → `"gue"`, `"yg"` → `"yang"`, `"bgt"` → `"banget"`, `"t3tapjokowi"` → `"tetap jokowi"`)
- **Daftar Kata Kasar:** `data/abusive.csv` (125 kata kasar sebagai referensi EDA)

---

## Pipeline & Arsitektur

Preprocessing dijalankan dari satu modul bersama (`src/preprocessing.py`) untuk training maupun inferensi di `app.py` sehingga tidak terjadi *train-serving skew*:

```text
Raw Comment / Tweet
  → Hapus literal escape (\n, \xf0\x9f...) & control characters
  → Hapus URL (http/https/www) & token placeholder dataset (URL)
  → Hapus @mention, RT, & token placeholder dataset (USER)
  → Lowercase & pisahkan tanda baca dengan spasi
  → Normalisasi Slang (kamusalay — sebelum digit dihapus)
  → Hapus sisa digit & rapikan whitespace
  → TF-IDF Vectorization (Word N-grams + Character N-grams)
  → Classifier (Logistic Regression / LinearSVC / MultinomialNB via 5-fold CV)
  → Prediksi: TOXIC / NON-TOXIC + Confidence Score
```

---

## Struktur Project

```text
toxic-comment-classifier/
├── app.py                        # Aplikasi web Streamlit
├── LICENSE                       # MIT License
├── README.md
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Dependencies untuk notebook, linting, & testing
├── .github/
│   └── workflows/
│       ├── ci.yml                # GitHub Actions (ruff + pytest)
│       └── deploy-hf.yml         # Sinkronisasi manual ke Hugging Face Spaces (workflow_dispatch)
├── scripts/
│   └── deploy_hf.py              # Deploy manual ke Hugging Face Spaces dari lokal
├── src/
│   ├── __init__.py
│   ├── preprocessing.py          # Pipeline cleaning & normalisasi slang bersama
│   └── train.py                  # Script training & benchmarking CLI (simpan model + metrics.json)
├── tests/
│   ├── test_preprocessing.py     # Unit tests untuk edge-case preprocessing
│   └── test_model.py             # Integration & sanity tests untuk pipeline & app
├── data/
│   ├── data.csv                  # Dataset asli Twitter Indonesia
│   ├── data_clean.csv            # Dataset hasil preprocessing
│   ├── new_kamusalay.csv         # Kamus normalisasi slang (15.167 entri)
│   └── abusive.csv               # Daftar kata kasar referensi
├── model/
│   ├── pipeline_final.joblib     # Serialized scikit-learn pipeline
│   └── metrics.json              # Hasil evaluasi & CV terbaru (dibuat oleh src/train.py)
└── notebooks/
    ├── 01_eda.ipynb              # Exploratory Data Analysis
    ├── 02_preprocessing.ipynb    # Demonstrasi & validasi preprocessing
    ├── 03_modeling.ipynb         # Baseline modeling & interpretabilitas fitur
    └── 04_evaluation.ipynb       # Perbandingan model, CV, & error analysis
```

---

## Hasil Model

Evaluasi menggunakan **5-fold Stratified Cross-Validation** pada train set (`80%`) dan pengujian akhir pada held-out test set (`20%` / `2.607` sampel).

### Perbandingan Kandidat Model (5-Fold CV)

| Model | Fitur | CV F1-score (mean ± std) |
|---|---|---:|
| **`linear_svc_word_char` (Terpilih)** | Word (1–2) + Char `char_wb` (3–5) TF-IDF + Calibrated LinearSVC | **`0.8919 ± 0.0046`** |
| `logreg_word_char` | Word (1–2) + Char `char_wb` (3–5) TF-IDF + Logistic Regression | `0.8847 ± 0.0074` |
| `logreg_word` | Word (1–2) TF-IDF + Logistic Regression | `0.8760 ± 0.0060` |
| `multinomial_nb_word` | Word (1–2) TF-IDF + Multinomial Naive Bayes | `0.8691 ± 0.0079` |

### Performa Akhir pada Test Set

| Tahap | Target | Accuracy | Precision (Toxic) | Recall (Toxic) | F1 (Toxic) | F1 (Non-Toxic) | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline awal (v1) | `HS` saja | 0.8400 | 0.8100 | 0.8300 | 0.8200 | 0.8600 | — |
| **Pipeline terbaru (`linear_svc_word_char`)** | `HS \| Abusive` | **0.8742** | **0.8952** | **0.8767** | **0.8859** | **0.8598** | **0.9465** |

---

## Cara Menjalankan Lokal

### 1. Clone & Setup Environment
```bash
git clone https://github.com/ViddSaputra/toxic-comment-classifier.git
cd toxic-comment-classifier
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Jalankan Aplikasi Web (Streamlit)
```bash
streamlit run app.py
```

### 3. Training Ulang Model & Evaluasi (Opsional)
```bash
python -m src.train
```
Perintah ini akan memproses ulang `data/data.csv`, memperbarui `data/data_clean.csv`, membandingkan seluruh kandidat pipeline dengan 5-fold Stratified Cross-Validation, lalu menyimpan model terbaik ke `model/pipeline_final.joblib` dan metrik lengkap ke `model/metrics.json`.

### 4. Jalankan Tests & Linter
```bash
pip install -r requirements-dev.txt
ruff check src tests app.py
pytest -v
```

### 5. Deploy ke Hugging Face Spaces

#### Manual dari Lokal (disarankan)

Script `scripts/deploy_hf.py` melakukan staging file aplikasi (`app.py`, `requirements.txt`, `src/`, `model/`, `data/new_kamusalay.csv`, dan `README.md` ber-frontmatter Streamlit) lalu mengunggahnya ke Space.

1. Buat **Access Token** bertipe **Write** di [Hugging Face Settings → Access Tokens](https://huggingface.co/settings/tokens).
2. Install dependency deploy (sekali saja):
   ```bash
   pip install -r requirements-dev.txt
   ```
3. Set token sebagai environment variable:
   ```powershell
   # Windows PowerShell
   $env:HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxx"
   ```
   ```bash
   # Linux / macOS
   export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"
   ```
   Alternatif: buat file `.env` di root project berisi `HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx` (sudah di-ignore oleh git).
4. Cek dulu hasil staging tanpa upload:
   ```bash
   python scripts/deploy_hf.py --dry-run
   ```
5. Deploy:
   ```bash
   python scripts/deploy_hf.py --space Viddwny/toxic-comment-classifier
   ```
   - `--space` bisa dihilangkan jika `HF_SPACE_ID` sudah di-set (default: `Viddwny/toxic-comment-classifier`).
   - File yang dihapus di lokal ikut dihapus di Space (`delete_patterns`), jadi isi Space selalu sama dengan hasil staging.
   - Space akan rebuild otomatis (± 1 menit): https://huggingface.co/spaces/Viddwny/toxic-comment-classifier

#### Otomatis via GitHub Actions (nonaktif)

Auto-deploy saat push ke `main` sudah dinonaktifkan; workflow `.github/workflows/deploy-hf.yml` sekarang hanya bisa dijalankan manual dari tab **Actions** (`workflow_dispatch`). Jika suatu saat mau dipakai lagi, tambahkan secret **`HF_TOKEN`** di **Settings → Secrets and variables → Actions → Secrets** dan opsional variable **`HF_SPACE_ID`** di tab **Variables**.

---

## Keterbatasan & Catatan Etis

- **Bias Domain & Periode Waktu:** Dataset berasal dari Twitter Indonesia tahun 2018–2019, sehingga nama tokoh/entitas politik pada periode tersebut memiliki korelasi historis dalam data latih.
- **Konteks & Sarkasme:** Model berbasis TF-IDF + linear classifier bekerja sangat baik untuk kata/frasa toxic eksplisit maupun variasi slang, tetapi masih memiliki keterbatasan pada sarkasme halus atau konteks percakapan panjang.
- Gunakan sistem ini sebagai alat bantu (*human-in-the-loop*), bukan satu-satunya penentu moderasi otomatis.

---

## Lisensi & Sitasi Dataset

Kode pada repository ini dirilis di bawah **MIT License** (lihat file [`LICENSE`](LICENSE)).

**Sitasi Dataset:**  
Ibrohim, M. O., & Budi, I. (2019). Multi-label Hate Speech and Abusive Language Detection in Indonesian Twitter. *Proceedings of the Third Workshop on Abusive Language Online*.

<!-- claude --resume 4c9ced3e-4547-48f3-a79c-ec2ba772c5e2 -->