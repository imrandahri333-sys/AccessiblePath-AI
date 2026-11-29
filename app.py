import json
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

# ----------------------------- Configuration -----------------------------
APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "AccessiblePath_AI_4Class_v2.keras"
MAPPING_PATH = MODEL_DIR / "class_mapping.json"

MODEL_URL = (
    "https://raw.githubusercontent.com/imrandahri333-sys/"
    "AccessiblePath-AI/main/models/AccessiblePath_AI_4Class_v2.keras"
)
MAPPING_URL = (
    "https://raw.githubusercontent.com/imrandahri333-sys/"
    "AccessiblePath-AI/main/models/class_mapping.json"
)

DEFAULT_CLASSES = {
    "0": "blocked_path",
    "1": "broken_path",
    "2": "clear_path",
    "3": "waterlogged_path",
}

DISPLAY = {
    "blocked_path": ("Blocked Path", "The path appears to have an obstruction.", "⛔"),
    "broken_path": ("Broken Path", "The path appears damaged or uneven.", "⚠️"),
    "clear_path": ("Clear Path", "The path appears clear and passable.", "✅"),
    "waterlogged_path": ("Waterlogged Path", "Water or flooding appears to be present.", "💧"),
}

st.set_page_config(
    page_title="AccessiblePath AI",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- Styling ------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #f4f7fb; }
      [data-testid="stHeader"] { background: rgba(244,247,251,.88); }
      .block-container { max-width: 1220px; padding-top: 2rem; padding-bottom: 3rem; }
      .hero {
        background: linear-gradient(120deg, #10233f 0%, #173d5c 58%, #087e83 100%);
        padding: 2.2rem 2.4rem; border-radius: 24px; color: white;
        box-shadow: 0 14px 35px rgba(16,35,63,.16); margin-bottom: 1.35rem;
      }
      .hero-kicker { color:#a9e8e2; font-size:.78rem; font-weight:800; letter-spacing:2px; text-transform:uppercase; }
      .hero h1 { color:white; font-family:Manrope,sans-serif; font-size:2.45rem; line-height:1.12; margin:.45rem 0 .7rem; }
      .hero p { color:#d9e8f2; font-size:1.02rem; max-width:760px; margin:0; }
      .section-title { color:#132b46; font-family:Manrope,sans-serif; font-weight:800; font-size:1.25rem; margin:.4rem 0 .8rem; }
      .panel {
        background:white; border:1px solid #e5ebf2; border-radius:18px;
        padding:1.2rem 1.3rem; box-shadow:0 5px 18px rgba(20,45,75,.045);
      }
      .metric-card { background:white; border:1px solid #e5ebf2; border-radius:16px; padding:1rem 1.1rem; }
      .metric-label { color:#718096; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.7px; }
      .metric-value { color:#142d49; font-family:Manrope,sans-serif; font-size:1.45rem; font-weight:800; margin-top:.25rem; }
      .result-card { background:#fff; border:1px solid #dce8ec; border-left:5px solid #0b8b83; border-radius:16px; padding:1.25rem; }
      .muted { color:#6b7c90; font-size:.9rem; }
      .stButton > button { border-radius:12px; font-weight:700; min-height:2.8rem; }
      [data-testid="stFileUploader"] { background:#fff; border:1px dashed #9db5c6; border-radius:16px; padding:1rem; }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- Model loading ------------------------------
def download_file(url: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url, headers={"User-Agent": "AccessiblePath-AI-WebApp/1.0"}
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = response.read()
    if not data:
        raise RuntimeError("The model download returned an empty file.")
    destination.write_bytes(data)


@st.cache_resource(show_spinner=False)
def load_model():
    if not MODEL_PATH.exists() or MODEL_PATH.stat().st_size < 1_000_000:
        download_file(MODEL_URL, MODEL_PATH)
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model


def load_class_mapping():
    if not MAPPING_PATH.exists():
        try:
            download_file(MAPPING_URL, MAPPING_PATH)
        except Exception:
            return DEFAULT_CLASSES
    try:
        mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in mapping.items()}
    except Exception:
        return DEFAULT_CLASSES


def prepare_image(image: Image.Image):
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    array = np.asarray(image, dtype=np.float32)
    array = np.expand_dims(array, axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(array)


def predict(image: Image.Image, model, class_mapping):
    batch = prepare_image(image)
    output = model.predict(batch, verbose=0)
    scores = np.asarray(output[0], dtype=np.float32).reshape(-1)
    if len(scores) != len(class_mapping):
        raise ValueError(
            f"Model returned {len(scores)} scores but class mapping contains "
            f"{len(class_mapping)} classes."
        )
    # Model output is expected to be class probabilities (softmax).
    order = np.argsort(scores)[::-1]
    results = []
    for idx in order:
        class_name = class_mapping.get(str(int(idx)), f"class_{idx}")
        results.append((class_name, float(scores[idx])))
    return results


# ----------------------------- Sidebar -------------------------------------
with st.sidebar:
    st.markdown("## 🛣️ AccessiblePath AI")
    st.caption("AI-powered path condition screening")
    st.markdown("---")
    st.markdown("### Supported categories")
    st.markdown("- ⛔ Blocked path\n- ⚠️ Broken path\n- ✅ Clear path\n- 💧 Waterlogged path")
    st.markdown("---")
    st.caption("Model: MobileNetV2 · Input: 224 × 224 RGB")
    st.caption("This tool provides an AI prediction, not a certified safety assessment.")

# ----------------------------- Main page ----------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">AI-powered accessibility insight</div>
      <h1>Understand the path ahead.</h1>
      <p>Upload a path or road image to screen its condition with a four-class
      deep learning model. Get a clear prediction and confidence breakdown in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
for col, label, value in [
    (m1, "Detection classes", "04"),
    (m2, "Model architecture", "MobileNetV2"),
    (m3, "Input resolution", "224 × 224"),
]:
    with col:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

st.write("")
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="section-title">01 · Upload an image</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Choose a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        help="For best results, use a well-lit photo where the path is clearly visible.",
    )
    if uploaded:
        try:
            preview = Image.open(uploaded)
            preview = ImageOps.exif_transpose(preview).convert("RGB")
            st.image(preview, caption="Image ready for analysis", use_container_width=True)
        except Exception:
            preview = None
            st.error("This image could not be opened. Please upload another JPG or PNG.")
    else:
        preview = None
        st.markdown(
            '<div class="panel"><div style="font-size:2.3rem">📷</div>'
            '<b>Upload a path image to begin</b><p class="muted">'
            'Use a clear image of a walkway, footpath, or road surface.</p></div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown('<div class="section-title">02 · AI analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel"><b>How it works</b><p class="muted">'
        'The image is converted to RGB, resized to 224 × 224 pixels, and processed '
        'using the same MobileNetV2 preprocessing used by the project model.</p>'
        '<p class="muted">The model compares four possible path conditions and displays '
        'the highest-scoring class.</p></div>',
        unsafe_allow_html=True,
    )
    analyze = st.button(
        "🔍  Analyze path condition",
        type="primary",
        use_container_width=True,
        disabled=preview is None,
    )

    if analyze and preview is not None:
        try:
            with st.spinner("Loading AI model and analyzing image..."):
                model = load_model()
                class_mapping = load_class_mapping()
                predictions = predict(preview, model, class_mapping)

            top_class, confidence = predictions[0]
            title, description, emoji = DISPLAY.get(
                top_class, (top_class.replace("_", " ").title(), "Model prediction.", "🔎")
            )
            st.session_state["last_prediction"] = {
                "title": title,
                "description": description,
                "emoji": emoji,
                "confidence": confidence,
                "predictions": predictions,
            }
            st.session_state["last_image"] = preview
        except Exception as exc:
            st.error("The model could not complete the prediction.")
            st.exception(exc)

result = st.session_state.get("last_prediction")
if result:
    st.write("")
    st.markdown('<div class="section-title">03 · Prediction results</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1.35], gap="large")
    with c1:
        st.markdown(
            f'<div class="result-card"><div class="muted">PREDICTED CONDITION</div>'
            f'<div style="font-size:2rem;margin:.4rem 0">{result["emoji"]}</div>'
            f'<div style="font-family:Manrope,sans-serif;font-size:1.65rem;'
            f'font-weight:800;color:#142d49">{result["title"]}</div>'
            f'<p class="muted">{result["description"]}</p></div>',
            unsafe_allow_html=True,
        )
        st.metric("Model confidence", f'{result["confidence"] * 100:.2f}%')
    with c2:
        st.markdown("**Confidence by category**")
        for class_name, score in result["predictions"]:
            label = DISPLAY.get(class_name, (class_name.replace("_", " ").title(), "", ""))[0]
            st.write(f"{label}  ·  **{score * 100:.2f}%**")
            st.progress(float(np.clip(score, 0, 1)))

    st.info(
        "Interpretation note: confidence is the model's output score, not a guarantee "
        "that the classification is correct. Check the actual location before making "
        "accessibility or safety decisions."
    )

st.write("")
st.markdown(
    '<div style="text-align:center;color:#8291a2;font-size:.8rem;padding:1.2rem 0">'
    'AccessiblePath AI · Academic deep learning project · Built with TensorFlow & Streamlit'
    '</div>',
    unsafe_allow_html=True,
)
