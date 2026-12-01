from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# DIAB-SCREEN — prototipe edukasi dan skrining awal berbasis BRFSS 2015
# Model file yang diharapkan: diab_screen_model.joblib (di folder yang sama)
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="DIAB-SCREEN | Skrining Awal",
    page_icon="🩸",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Warna dan tampilan responsif
st.markdown(
    """
    <style>
      :root { --red:#b5121b; --red-dark:#850d15; --pink:#fff0f0; --pink-2:#fde3e3; }
      .stApp { background: linear-gradient(180deg, #fffafa 0%, #ffffff 36%); }
      .block-container { max-width: 900px; padding-top: 1.4rem; padding-bottom: 3rem; }
      h1, h2, h3 { color: #241719; }
      .brand { color: var(--red); font-size: 1.05rem; font-weight: 800; letter-spacing: .04em; }
      .hero { background: linear-gradient(110deg, #b5121b, #d3323a); color: white;
              border-radius: 20px; padding: 1.25rem 1.35rem; margin: .55rem 0 1.25rem; }
      .hero h1 { color: white; font-size: 2rem; margin: 0 0 .3rem; }
      .hero p { color: #fff; margin: 0; opacity: .96; }
      .section-card { background: #fff5f5; border: 1px solid #f5d6d8;
                      border-radius: 16px; padding: .9rem 1rem; margin: .6rem 0; }
      .result-card { background: #fff1f1; border: 1px solid #f0c9cc;
                     border-radius: 18px; padding: 1.2rem; margin-top: 1rem; }
      .result-label { color: var(--red-dark); font-size: 1.55rem; font-weight: 800; }
      div.stButton > button[kind="primary"] { background: var(--red); border-color: var(--red);
          color: white; border-radius: 999px; min-height: 3rem; font-weight: 700; width: 100%; }
      div.stButton > button[kind="primary"]:hover { background: var(--red-dark); border-color: var(--red-dark); }
      [data-testid="stFormSubmitButton"] button { background: var(--red); color: white;
          border: 0; border-radius: 999px; min-height: 3rem; font-weight: 700; width: 100%; }
      [data-testid="stFormSubmitButton"] button:hover { background: var(--red-dark); color: white; }
      .small-muted { color: #66585a; font-size: .9rem; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">🩸 DIAB-SCREEN</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><h1>Skrining Awal Diabetes</h1>'
    '<p>Masukkan informasi kesehatan untuk memperoleh hasil klasifikasi awal dan edukasi kesehatan.</p></div>',
    unsafe_allow_html=True,
)

MODEL_FILE = Path(__file__).resolve().parent / "diab_screen_model.joblib"

@st.cache_resource(show_spinner="Memuat model DIAB-SCREEN...")
def load_model_bundle(model_path: str):
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict):
        raise TypeError("Isi file model bukan dictionary seperti format model DIAB-SCREEN.")

    required_keys = {"pipeline", "feature_columns", "class_labels"}
    missing = required_keys.difference(bundle.keys())
    if missing:
        raise KeyError(f"Komponen model tidak ditemukan: {', '.join(sorted(missing))}")

    pipeline = bundle["pipeline"]
    feature_columns = list(bundle["feature_columns"])
    class_labels = bundle["class_labels"]

    if not hasattr(pipeline, "predict"):
        raise TypeError("Komponen 'pipeline' tidak memiliki fungsi predict().")
    if not feature_columns:
        raise ValueError("Daftar feature_columns kosong.")

    return pipeline, feature_columns, class_labels, bundle.get("model_name", "Model Machine Learning")


def label_for(class_id, labels):
    # joblib dapat menyimpan key label sebagai integer atau string.
    return labels.get(class_id, labels.get(str(class_id), f"Kategori {class_id}"))


def recommendation_for(class_id):
    recommendations = {
        0: (
            "Tidak ada diabetes yang dilaporkan",
            "Pertahankan kebiasaan sehat: konsumsi makanan seimbang, aktif bergerak, "
            "dan lakukan pemeriksaan kesehatan sesuai kebutuhan atau anjuran tenaga kesehatan.",
        ),
        1: (
            "Prediabetes",
            "Pertimbangkan pemeriksaan lanjutan seperti gula darah puasa atau HbA1c melalui "
            "fasilitas kesehatan. Atur pola makan, tingkatkan aktivitas fisik secara bertahap, "
            "dan konsultasikan hasilnya dengan tenaga kesehatan.",
        ),
        2: (
            "Diabetes",
            "Segera konsultasikan hasil skrining ini dengan tenaga kesehatan dan lakukan "
            "pemeriksaan konfirmasi. Jangan memulai, menghentikan, atau mengubah obat "
            "berdasarkan hasil aplikasi ini saja.",
        ),
    }
    return recommendations.get(
        int(class_id),
        ("Perlu ditinjau", "Diskusikan hasil ini dengan tenaga kesehatan untuk mendapatkan penilaian yang sesuai."),
    )

if not MODEL_FILE.exists():
    st.error(
        "File model belum ditemukan. Unggah **diab_screen_model.joblib** ke repository GitHub "
        "yang sama dengan file app.py."
    )
    st.stop()

try:
    model, feature_columns, class_labels, model_name = load_model_bundle(str(MODEL_FILE))
except Exception as exc:
    st.error(f"Model tidak dapat dimuat: {exc}")
    st.info(
        "Pastikan file yang diunggah adalah diab_screen_model.joblib dari Kaggle, "
        "bukan diab_screen_model_v2.joblib, dan versi scikit-learn kompatibel."
    )
    st.stop()

st.markdown("## Isi Informasi Kesehatan")
st.write("Pilih jawaban sesuai kondisi responden. Semua pertanyaan perlu diisi sebelum hasil ditampilkan.")

binary_options = {"Tidak": 0, "Ya": 1}

with st.form("diab_screen_form"):
    st.markdown("### 1. Riwayat dan kondisi kesehatan")
    c1, c2 = st.columns(2)
    with c1:
        high_bp = st.selectbox("Tekanan darah tinggi?", list(binary_options), index=None, placeholder="Pilih jawaban")
        high_chol = st.selectbox("Kolesterol tinggi?", list(binary_options), index=None, placeholder="Pilih jawaban")
        chol_check = st.selectbox("Pernah memeriksa kolesterol dalam 5 tahun terakhir?", list(binary_options), index=None, placeholder="Pilih jawaban")
        stroke = st.selectbox("Pernah mengalami stroke?", list(binary_options), index=None, placeholder="Pilih jawaban")
        heart_disease = st.selectbox("Pernah mengalami penyakit jantung atau serangan jantung?", list(binary_options), index=None, placeholder="Pilih jawaban")
        smoker = st.selectbox("Pernah merokok sedikitnya 100 batang sepanjang hidup?", list(binary_options), index=None, placeholder="Pilih jawaban")
        diff_walk = st.selectbox("Mengalami kesulitan berjalan atau menaiki tangga?", list(binary_options), index=None, placeholder="Pilih jawaban")
    with c2:
        physical_activity = st.selectbox("Melakukan aktivitas fisik dalam 30 hari terakhir?", list(binary_options), index=None, placeholder="Pilih jawaban")
        fruits = st.selectbox("Mengonsumsi buah setidaknya sekali sehari?", list(binary_options), index=None, placeholder="Pilih jawaban")
        veggies = st.selectbox("Mengonsumsi sayuran setidaknya sekali sehari?", list(binary_options), index=None, placeholder="Pilih jawaban")
        heavy_alcohol = st.selectbox("Termasuk konsumsi alkohol berat menurut kategori survei?", list(binary_options), index=None, placeholder="Pilih jawaban")
        health_care = st.selectbox("Memiliki jaminan atau akses layanan kesehatan?", list(binary_options), index=None, placeholder="Pilih jawaban")
        no_doc_cost = st.selectbox("Pernah tidak berobat karena biaya dalam 12 bulan terakhir?", list(binary_options), index=None, placeholder="Pilih jawaban")

    st.markdown("### 2. Indeks massa tubuh")
    bmi = st.number_input("BMI (kg/m²)", min_value=12, max_value=98, value=25, step=1,
                          help="Masukkan nilai BMI, bukan berat badan dalam kilogram.")

    st.markdown("### 3. Kondisi kesehatan dan karakteristik responden")
    c3, c4 = st.columns(2)
    with c3:
        general_health_options = {
            "Sangat prima (Excellent)": 1,
            "Sangat baik (Very good)": 2,
            "Baik": 3,
            "Cukup": 4,
            "Buruk": 5,
        }
        general_health = st.selectbox("Secara umum, bagaimana kondisi kesehatan?", list(general_health_options), index=None, placeholder="Pilih kondisi")
        mental_days = st.number_input("Jumlah hari kesehatan mental kurang baik dalam 30 hari terakhir", min_value=0, max_value=30, value=0, step=1)
        physical_days = st.number_input("Jumlah hari kesehatan fisik kurang baik dalam 30 hari terakhir", min_value=0, max_value=30, value=0, step=1)
        sex_options = {"Perempuan": 0, "Laki-laki": 1}
        sex = st.selectbox("Jenis kelamin (kategori pada dataset)", list(sex_options), index=None, placeholder="Pilih kategori")
    with c4:
        age_options = {
            "18–24 tahun": 1, "25–29 tahun": 2, "30–34 tahun": 3,
            "35–39 tahun": 4, "40–44 tahun": 5, "45–49 tahun": 6,
            "50–54 tahun": 7, "55–59 tahun": 8, "60–64 tahun": 9,
            "65–69 tahun": 10, "70–74 tahun": 11, "75–79 tahun": 12,
            "80 tahun atau lebih": 13,
        }
        age = st.selectbox("Kelompok usia", list(age_options), index=None, placeholder="Pilih kelompok usia")
        education_options = {
            "Tidak pernah sekolah / TK saja": 1,
            "Kelas 1–8": 2,
            "Kelas 9–11": 3,
            "Lulus SMA atau setara": 4,
            "Kuliah 1–3 tahun": 5,
            "Kuliah 4 tahun atau lebih": 6,
        }
        education = st.selectbox("Pendidikan terakhir", list(education_options), index=None, placeholder="Pilih pendidikan")
        income_options = {
            "Di bawah $10.000": 1,
            "$10.000–< $15.000": 2,
            "$15.000–< $20.000": 3,
            "$20.000–< $25.000": 4,
            "$25.000–< $35.000": 5,
            "$35.000–< $50.000": 6,
            "$50.000–< $75.000": 7,
            "$75.000 atau lebih": 8,
        }
        income = st.selectbox("Kategori pendapatan tahunan (sesuai survei BRFSS, dalam USD)", list(income_options), index=None, placeholder="Pilih kategori")

    submitted = st.form_submit_button("Lihat Hasil Skrining")

if submitted:
    required_answers = {
        "Tekanan darah tinggi": high_bp,
        "Kolesterol tinggi": high_chol,
        "Pemeriksaan kolesterol": chol_check,
        "Stroke": stroke,
        "Penyakit jantung": heart_disease,
        "Riwayat merokok": smoker,
        "Kesulitan berjalan": diff_walk,
        "Aktivitas fisik": physical_activity,
        "Konsumsi buah": fruits,
        "Konsumsi sayur": veggies,
        "Konsumsi alkohol": heavy_alcohol,
        "Akses layanan kesehatan": health_care,
        "Tidak berobat karena biaya": no_doc_cost,
        "Kondisi kesehatan umum": general_health,
        "Jenis kelamin": sex,
        "Kelompok usia": age,
        "Pendidikan": education,
        "Pendapatan": income,
    }
    unanswered = [name for name, value in required_answers.items() if value is None]

    if unanswered:
        st.error("Lengkapi pilihan berikut sebelum melihat hasil: " + ", ".join(unanswered))
    else:
        values = {
            "HighBP": binary_options[high_bp],
            "HighChol": binary_options[high_chol],
            "CholCheck": binary_options[chol_check],
            "BMI": int(bmi),
            "Smoker": binary_options[smoker],
            "Stroke": binary_options[stroke],
            "HeartDiseaseorAttack": binary_options[heart_disease],
            "PhysActivity": binary_options[physical_activity],
            "Fruits": binary_options[fruits],
            "Veggies": binary_options[veggies],
            "HvyAlcoholConsump": binary_options[heavy_alcohol],
            "AnyHealthcare": binary_options[health_care],
            "NoDocbcCost": binary_options[no_doc_cost],
            "GenHlth": general_health_options[general_health],
            "MentHlth": int(mental_days),
            "PhysHlth": int(physical_days),
            "DiffWalk": binary_options[diff_walk],
            "Sex": sex_options[sex],
            "Age": age_options[age],
            "Education": education_options[education],
            "Income": income_options[income],
        }

        missing_features = [name for name in feature_columns if name not in values]
        if missing_features:
            st.error("Ada fitur model yang belum memiliki input: " + ", ".join(missing_features))
        else:
            input_frame = pd.DataFrame([[values[name] for name in feature_columns]], columns=feature_columns)
            try:
                prediction = int(model.predict(input_frame)[0])
                result_text = label_for(prediction, class_labels)
                heading, recommendation = recommendation_for(prediction)

                st.markdown("---")
                st.markdown("## Hasil DIAB-SCREEN")
                st.markdown(
                    f'<div class="result-card"><div class="small-muted">Kategori hasil klasifikasi model</div>'
                    f'<div class="result-label">{result_text}</div>'
                    f'<p>{recommendation}</p></div>',
                    unsafe_allow_html=True,
                )
                st.markdown("### Edukasi kesehatan")
                st.write(
                    "Pilih makanan beragam dengan porsi seimbang, perbanyak sayur dan buah utuh, "
                    "batasi minuman berpemanis, dan lakukan aktivitas fisik secara teratur sesuai kemampuan. "
                    "Pemeriksaan gula darah dan konsultasi tenaga kesehatan diperlukan untuk mengetahui "
                    "kondisi klinis yang sebenarnya."
                )
                st.warning(
                    "DIAB-SCREEN adalah prototipe edukasi dan klasifikasi awal berbasis data survei BRFSS 2015. "
                    "Hasilnya bukan diagnosis medis dan tidak menggantikan pemeriksaan gula darah atau penilaian tenaga kesehatan."
                )
                if prediction in (1, 2):
                    st.info("Pertimbangkan untuk berkonsultasi dengan Puskesmas atau fasilitas kesehatan guna memperoleh pemeriksaan lanjutan.")
            except Exception as exc:
                st.error(f"Prediksi gagal dijalankan: {exc}")

st.markdown("---")
st.caption("DIAB-SCREEN · Your Personal Health Space")
