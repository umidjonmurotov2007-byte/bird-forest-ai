import json
import joblib
import numpy as np
import streamlit as st
from PIL import Image
from skimage.feature import hog
from skimage.color import rgb2hsv, rgb2gray

st.set_page_config(
    page_title="Bird & Forest AI",
    page_icon="🦜",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp {
  background: radial-gradient(ellipse at 10% 0%, rgba(27,115,83,.22), transparent 38%),
              radial-gradient(ellipse at 95% 15%, rgba(67,112,153,.18), transparent 34%),
              #0b1220;
  color: #eef4f3;
}
.block-container { max-width: 1100px; padding-top: 2rem; padding-bottom: 3rem; }
.hero {
  padding: 30px 32px; border: 1px solid rgba(180,220,210,.16);
  border-radius: 24px; background: linear-gradient(120deg, rgba(19,58,48,.88), rgba(18,34,54,.88));
  margin-bottom: 22px;
}
.eyebrow { color: #8de0b6; font-size: .78rem; font-weight: 800; letter-spacing: .16em; }
.hero h1 { font-size: clamp(2.2rem, 5vw, 3.7rem); line-height: 1.05; margin: 12px 0; color: #f3fbf8; font-weight: 800; }
.hero p, .small-muted { color: #c1d4d0; }
.panel, .metric {
  border: 1px solid rgba(180,220,210,.15); border-radius: 18px;
  background: rgba(20,34,49,.76); padding: 20px;
}
.metric-value { color: #f2faf7; font-size: 1.8rem; font-weight: 800; margin-top: 5px; }
.result {
  border: 1px solid rgba(141,224,182,.30); border-radius: 18px;
  background: linear-gradient(135deg, rgba(22,83,62,.42), rgba(23,48,65,.45));
  padding: 22px; margin-top: 18px;
}
.stButton > button { border-radius: 12px; background: #1d9a69; color: white; font-weight: 700; }
[data-testid="stFileUploader"] { border: 1px dashed rgba(141,224,182,.55); border-radius: 16px; padding: 12px; }
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI IMAGE CLASSIFIER · MACHINE LEARNING</div>
  <h1>Bird <span style="color:#8de0b6">&</span> Forest</h1>
  <p>Rasmni yuklang — model uni qush yoki o‘rmon sinfiga ajratadi.
  Natija bilan birga ikkala sinf bo‘yicha baholash ko‘rsatiladi.</p>
</div>
""", unsafe_allow_html=True)

def image_features(image):
    image = image.convert("RGB").resize((128, 128))
    arr = np.asarray(image, dtype=np.float32) / 255.0

    gray = rgb2gray(arr)
    hog_features = hog(
        gray, orientations=9, pixels_per_cell=(8, 8),
        cells_per_block=(2, 2), block_norm="L2-Hys",
        feature_vector=True,
    )

    hsv = rgb2hsv(arr)
    color_hist = []
    for channel, bins in ((0, 18), (1, 16), (2, 16)):
        hist, _ = np.histogram(
            hsv[:, :, channel], bins=bins, range=(0, 1), density=True
        )
        color_hist.extend(hist.astype(np.float32))

    spatial_color = []
    cell = 32
    for row in range(4):
        for col in range(4):
            patch = arr[row*cell:(row+1)*cell, col*cell:(col+1)*cell, :]
            spatial_color.extend(patch.mean(axis=(0, 1)))

    return np.concatenate([
        hog_features.astype(np.float32),
        np.asarray(color_hist, dtype=np.float32),
        np.asarray(spatial_color, dtype=np.float32),
    ]).reshape(1, -1)

@st.cache_resource
def load_classifier():
    saved = joblib.load("model.joblib")
    return saved["model"], saved["classes"]

metrics = {}
try:
    with open("metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
except Exception:
    pass

try:
    model, classes = load_classifier()
except Exception as exc:
    st.error(f"Modelni yuklashda xatolik: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="metric"><div class="small-muted">Model turi</div><div class="metric-value">Linear SVM</div></div>', unsafe_allow_html=True)
with c2:
    acc = metrics.get("test_accuracy")
    acc_text = f"{acc*100:.1f}%" if isinstance(acc, (int, float)) else "—"
    st.markdown(f'<div class="metric"><div class="small-muted">Test aniqligi</div><div class="metric-value">{acc_text}</div></div>', unsafe_allow_html=True)
with c3:
    count = metrics.get("original_train_images", "—")
    st.markdown(f'<div class="metric"><div class="small-muted">Train rasmlari</div><div class="metric-value">{count}</div></div>', unsafe_allow_html=True)

left, right = st.columns([1.05, .95], gap="large")
with left:
    st.markdown('<div class="panel"><h3>📤 Rasmni tekshirish</h3><p class="small-muted">JPG, JPEG, PNG yoki WEBP formatidagi rasmni tanlang.</p></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Rasmni shu yerga yuklang", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption="Yuklangan rasm", use_container_width=True)
            x = image_features(image)
            prediction = int(model.predict(x)[0])
            probabilities = model.predict_proba(x)[0]
            predicted_class = classes[prediction]
            confidence = float(probabilities[prediction])

            st.markdown('<div class="result">', unsafe_allow_html=True)
            st.subheader(f"Natija: {predicted_class.upper()}")
            st.metric("Model bahosi", f"{confidence*100:.1f}%")
            for cls, probability in zip(classes, probabilities):
                st.progress(float(probability), text=f"{cls.title()} — {probability*100:.1f}%")
            if confidence < 0.60:
                st.warning("Model bu rasmga ishonchi past. Boshqa, aniqroq rasm bilan tekshirib ko‘ring.")
            st.caption("Foiz modelning taxminiy bahosi; u to‘g‘ri javob kafolati emas.")
            st.markdown('</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Rasmni qayta ishlashda xatolik: {exc}")

with right:
    st.markdown("""
    <div class="panel">
      <h3>Qanday ishlaydi?</h3>
      <p class="small-muted">1. Rasmni yuklang.</p>
      <p class="small-muted">2. Dastur shakl (HOG) va rang belgilarini ajratadi.</p>
      <p class="small-muted">3. Linear SVM modeli sinfni taxmin qiladi.</p>
      <p class="small-muted">4. Ikkala sinf bo‘yicha ehtimolliklar ko‘rsatiladi.</p>
      <hr>
      <h3>Loyiha haqida</h3>
      <p class="small-muted">DuckDuckGo Images orqali yig‘ilgan 200 ta rasm ishlatilgan.
      Augmentation faqat train to‘plamiga qo‘llanadi. Validation va test rasmlari o‘zgartirilmaydi.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<p class="small-muted" style="text-align:center;margin-top:32px">Bird & Forest AI · O‘quv loyihasi · HOG + Linear SVM</p>', unsafe_allow_html=True)
