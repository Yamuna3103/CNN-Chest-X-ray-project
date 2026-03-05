import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import datetime

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="MedAI - Pneumonia Detection",
    page_icon="🩺",
    layout="centered"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>

/* Background */
body {
    background-color: #0E1117;
}
.main {
    background-color: #0E1117;
}

/* Title */
.title {
    text-align: center;
    font-size: 42px;
    font-weight: bold;
    color: #00BFFF;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #BBBBBB;
    margin-bottom: 30px;
}

/* Gradient Hero Card */
.hero-card {
    background: linear-gradient(135deg, #00BFFF, #7B2FF7);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
    font-size: 18px;
    font-weight: 500;
    box-shadow: 0 0 25px rgba(0,191,255,0.6);
    margin-bottom: 30px;
}

/* Glow Divider */
.glow-line {
    height: 4px;
    background: linear-gradient(90deg, #00BFFF, #7B2FF7);
    border-radius: 5px;
    box-shadow: 0 0 15px #00BFFF;
    margin: 35px 0;
}

/* Highlight Box */
.highlight-box {
    border-left: 6px solid #00BFFF;
    background-color: rgba(0,191,255,0.08);
    padding: 20px;
    border-radius: 12px;
    margin-bottom: 30px;
}

/* Footer */
.footer {
    text-align: center;
    color: gray;
    font-size: 14px;
    margin-top: 40px;
}

</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("pneumonia_cnn_model.h5")

model = load_model()

# ---------------- HEADER ----------------
st.markdown('<div class="title">🩺 MedAI Pneumonia Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI Powered Chest X-Ray Diagnosis Platform</div>', unsafe_allow_html=True)

# ---------------- HERO CARD ----------------
st.markdown("""
<div class="hero-card">
🚀 Instant AI-Based Medical Diagnosis <br>
Upload a chest X-ray image and receive a deep learning powered prediction in seconds.
</div>
""", unsafe_allow_html=True)

# ---------------- GLOW DIVIDER ----------------
st.markdown('<div class="glow-line"></div>', unsafe_allow_html=True)

# ---------------- HIGHLIGHT BOX ----------------
st.markdown("""
<div class="highlight-box">
<strong>⚡ Why This Platform?</strong><br>
• CNN-based Deep Learning Model<br>
• Input Size: 150x150<br>
• Binary Classification: Normal / Pneumonia<br>
• Built using TensorFlow & Keras
</div>
""", unsafe_allow_html=True)

# ---------------- UPLOAD SECTION ----------------
st.markdown("<h3 style='margin-bottom:5px;'>📤 Upload Chest X-Ray Image</h3>", unsafe_allow_html=True)
st.markdown('<div class="glow-line"></div>', unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "png", "jpeg"]
)

# ---------------- PREPROCESS FUNCTION ----------------
def preprocess_image(image):
    image = image.resize((150, 150))
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ---------------- PREDICTION SECTION ----------------
if uploaded_file is not None:

    st.markdown("### 🖼 Uploaded Image")
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, use_container_width=True)

    st.markdown("### 🔍 AI Diagnosis Result")

    with st.spinner("Analyzing Image..."):
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)
        confidence = float(prediction[0][0])

    if confidence > 0.5:
        result = "PNEUMONIA DETECTED"
        final_conf = confidence
        st.error(f"⚠ {result}")
    else:
        result = "NORMAL"
        final_conf = 1 - confidence
        st.success(f"✅ {result}")

    st.progress(int(final_conf * 100))
    st.metric("Confidence Level", f"{final_conf*100:.2f}%")

    report = f"""
    MedAI Diagnosis Report
    -----------------------
    Date: {datetime.datetime.now()}
    Result: {result}
    Confidence: {final_conf*100:.2f}%
    """

    st.download_button(
        "📄 Download Medical Report",
        report,
        file_name="MedAI_Report.txt"
    )

    st.caption("⚠ AI tool for educational purposes only. Consult a certified medical professional.")

# ---------------- FOOTER ----------------
st.markdown('<div class="footer">Built with ❤️ by Yamuna | Deep Learning Portfolio Project</div>', unsafe_allow_html=True)
