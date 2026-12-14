import streamlit as st
import joblib
import json
import numpy as np
from PIL import Image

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
  box-shadow: 0 18px 55px rgba(0,0,0,.22); margin-bottom: 22px;
}
.eyebrow { color: #8de0b6; font-size: .78rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.hero h1 { font-size: clamp(2.2rem, 5vw, 3.7rem); line-height: 1.05; margin: 12px 0; color: #f3fbf8; font-weight: 800; }
.hero p { color: #c1d4d0; font-size: 1.05rem; max-width: 650px; margin-bottom: 0; }
.metric {
  border: 1px solid rgba(180,220,210,.15); border-radius: 18px;
  background: rgba(20,34,49,.76); padding: 18px 20px; min-height: 112px;
}
.metric-label { color: #a9bfba; font-size: .82rem; }
.metric-value { color: #f2faf7; font-size: 1.8rem; font-weight: 800; margin-top: 5px; }
.panel {
  border: 1px solid rgba(180,220,210,.15); border-radius: 20px;
  background: rgba(17,29,43,.88); padding: 22px;
}
.result {
  border: 1px solid rgba(141,224,182,.30); border-radius: 18px;
  background: linear-gradient(135deg, rgba(22,83,62,.42), rgba(23,48,65,.45));
  padding: 22px; margin-top: 18px;
}
.small-muted { color: #9db2ad; font-size: .86rem; }
.stButton > button {
  border-radius: 12px; border: 1px solid #4ecb91; background: #1d9a69;
  color: white; font-weight: 700; min-height: 3rem;
}
[data-testid="stFileUploader"] {
  border: 1px dashed rgba(141,224,182,.55); border-radius: 16px;
  background: rgba(18,42,48,.45); padding: 12px;
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">AI IMAGE CLASSIFIER · MACHINE LEARNING</div>
  <h1>Bird <span style="color:#8de0b6">&</span> Forest</h1>
  <p>Rasmni yuklang — sun’iy intellekt uni qush yoki o‘rmon sinfiga ajratadi.
  Natija va model ishonch ko‘rsatkichini bir necha soniyada ko‘ring.</p>
</div>
""", unsafe_allow_html=True)

def image_features(image):
    image = image.convert("RGB").resize((32, 32))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    hist = []
    for channel in range(3):
        h, _ = np.histogram(arr[:, :, channel], bins=16, range=(0, 1), density=True)
        hist.extend(h.astype(np.float32))
    return np.concatenate([arr.flatten(), np.asarray(hist, dtype=np.float32)]).reshape(1, -1)

@st.cache_resource
def load_classifier():
    saved = joblib.load("model.joblib")
    return saved["model"], saved["classes"]

model = None
classes = None
try:
    model, classes = load_classifier()
except FileNotFoundError:
    st.error("Model fayli topilmadi. `model.joblib` faylini app.py bilan bir papkaga joylang.")
except Exception as exc:
    st.error(f"Modelni yuklashda xatolik: {exc}")

# Metrics are optional for the app to work.
metrics = {}
try:
    with open("metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
except Exception:
    pass

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="metric"><div class="metric-label">Model turi</div><div class="metric-value">Random Forest</div></div>', unsafe_allow_html=True)
with c2:
    acc = metrics.get("test_accuracy")
    val = f"{acc*100:.0f}%" if isinstance(acc, (int, float)) else "—"
    st.markdown(f'<div class="metric"><div class="metric-label">Test aniqligi</div><div class="metric-value">{val}</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric"><div class="metric-label">Sinflar</div><div class="metric-value">Bird / Forest</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.05, .95], gap="large")
with left:
    st.markdown('<div class="panel"><h3 style="margin-top:0;color:#f0f8f5">📤 Rasmni tekshirish</h3><p class="small-muted">JPG, JPEG, PNG yoki WEBP formatidagi rasmni tanlang.</p></div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Rasmni shu yerga yuklang", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Yuklangan rasm", use_container_width=True)
        if model is not None:
            x = image_features(image)
            prediction = int(model.predict(x)[0])
            predicted_class = classes[prediction]
            probabilities = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None
            confidence = float(probabilities[prediction]) if probabilities is not None else None
            st.markdown('<div class="result">', unsafe_allow_html=True)
            st.markdown(f"### Natija: **{predicted_class.upper()}**")
            if confidence is not None:
                st.metric("Model ishonchi", f"{confidence*100:.1f}%")
                for cls, probability in zip(classes, probabilities):
                    st.progress(float(probability), text=f"{cls.title()} — {probability*100:.1f}%")
            st.markdown('</div>', unsafe_allow_html=True)
with right:
    st.markdown("""
    <div class="panel">
      <h3 style="margin-top:0;color:#f0f8f5">Qanday ishlaydi?</h3>
      <p class="small-muted">1. Rasmni yuklang.</p>
      <p class="small-muted">2. Dastur rasm xususiyatlarini ajratadi.</p>
      <p class="small-muted">3. O‘rgatilgan Random Forest modeli sinfni taxmin qiladi.</p>
      <p class="small-muted">4. Natija va ehtimolliklar ko‘rsatiladi.</p>
      <hr style="border-color:rgba(180,220,210,.14)">
      <h3 style="color:#f0f8f5">Loyiha haqida</h3>
      <p class="small-muted">Dataset DuckDuckGo Images orqali yig‘ilgan. Train qismiga augmentation qo‘llangan. Model scikit-learn yordamida o‘qitilgan.</p>
      <p class="small-muted">Test accuracy: <b style="color:#8de0b6">90%</b> (30 ta test rasmi asosida).</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<p class="small-muted" style="text-align:center;margin-top:32px">Bird & Forest AI · O‘quv loyihasi · Random Forest Classifier</p>', unsafe_allow_html=True)
