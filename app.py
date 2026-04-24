import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os

# ------------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------------
st.set_page_config(page_title="Earthquake Damage Detection", layout="wide")

# ------------------------------------------------------
# MODEL LOADING
# ------------------------------------------------------
@st.cache_resource
def load_model():
    model_path = "models/final_earthquake_damage_model.h5"
    if not os.path.exists(model_path):
        st.error("❌ Trained model not found! Please make sure final_earthquake_damage_model.h5 exists.")
        st.stop()
    model = tf.keras.models.load_model(model_path)
    return model

model = load_model()

# ------------------------------------------------------
# IMAGE PREPROCESSING
# ------------------------------------------------------
def preprocess_image(image):
    """Preprocess uploaded image to match model input (150x150x3)."""
    if image.mode != "RGB":
        image = image.convert("RGB")

    img = np.array(image)
    img = cv2.resize(img, (150, 150))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    if img.shape != (1, 150, 150, 3):
        raise ValueError(f"Unexpected image shape: {img.shape}")
    return img

# ------------------------------------------------------
# PREDICTION FUNCTION
# ------------------------------------------------------
def predict_damage(image):
    prediction = model.predict(image)
    confidence = float(prediction[0][0])

    # Since class 0 = Damaged and class 1 = Not_Damaged
    if confidence >= 0.5:
        return "Undamaged", confidence   # model predicts class 1
    else:
        return "Damaged", 1 - confidence # model predicts class 0

# ------------------------------------------------------
# SESSION STATE
# ------------------------------------------------------
if "page" not in st.session_state:
    st.session_state.page = "home"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def go_to(page):
    st.session_state.page = page

# ------------------------------------------------------
# BACKGROUND STYLES (DIFFERENT FOR EACH PAGE)
# ------------------------------------------------------
def apply_bg_image(image_url):
    st.markdown(
        f"""
        <style>
        [data-testid="stAppViewContainer"] {{
            background-image: url('{image_url}');
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
        }}
        [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"] {{
            display: none;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

# ------------------------------------------------------
# HOME PAGE
# ------------------------------------------------------
if st.session_state.page == "home":
    apply_bg_image("https://thumbs.dreamstime.com/b/large-pothole-cracked-asphalt-road-highlights-vulnerability-urban-landscapes-to-natural-disasters-which-can-severely-388196520.jpg")  # city infrastructure background

    st.markdown("<h1 style='color: white; text-align: center;'>🏗️ Earthquake Damage Detection</h1>", unsafe_allow_html=True)
    st.markdown("""
    <p style='text-align: center; color: white; font-size: 18px;'>
    Welcome to the <b>AI-powered Earthquake Damage Detection</b> system.<br>
    Upload an image to check whether it is <b>Damaged</b> or <b>Undamaged</b>.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("<div style='text-align:center;'>", unsafe_allow_html=True)
    st.button("➡️ Go to Login", on_click=lambda: go_to("login"))
    st.markdown("</div>", unsafe_allow_html=True)

# ------------------------------------------------------
# LOGIN PAGE
# ------------------------------------------------------
elif st.session_state.page == "login":
    apply_bg_image("data:image/jpeg;base64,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")  # login tech bg

    st.markdown("<h1 style='color: white; text-align: center;'>🔐 User Login</h1>", unsafe_allow_html=True)
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("⬅️ Back to Home"):
            go_to("home")
    with col2:
        if st.button("Login"):
            if username == "admin" and password == "1234":
                st.session_state.logged_in = True
                go_to("detect")
            else:
                st.error("❌ Invalid credentials. Try again.")

# ------------------------------------------------------
# DETECTION PAGE
# ------------------------------------------------------
elif st.session_state.page == "detect":
    apply_bg_image("https://t3.ftcdn.net/jpg/07/81/17/58/360_F_781175834_HItlMLgp2YdQ4QYfHaxdcCt47MyHXMwQ.jpg")  # detection bg

    if not st.session_state.logged_in:
        st.warning("⚠️ Please login first.")
        st.button("⬅️ Go to Login", on_click=lambda: go_to("login"))
        st.stop()

    st.markdown("<h1 style='color: white; text-align: center;'>🧠 Damage Detection</h1>", unsafe_allow_html=True)

    uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            image = Image.open(uploaded_file)

            st.markdown("#### Uploaded Image Preview")
            st.image(image, caption="Uploaded Image", width=250)

            if st.button("🔍 Detect Damage"):
                processed_image = preprocess_image(image)
                label, confidence = predict_damage(processed_image)

                st.success(f"**Prediction:** {label}")
                st.info(f"**Confidence:** {confidence * 100:.2f}%")

                # Save results
                st.session_state["last_label"] = label
                st.session_state["last_conf"] = confidence
                go_to("results")
                st.button("⬅️ Logout", on_click=lambda: go_to("home"))


        except Exception as e:
            st.error(f"Error processing image: {e}")

    

# ------------------------------------------------------
# RESULTS PAGE
# ------------------------------------------------------
elif st.session_state.page == "results":
    apply_bg_image("data:image/jpeg;base64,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")  # results bg

    st.markdown("<h1 style='color: white; text-align: center;'>📊 Detection Results</h1>", unsafe_allow_html=True)

    if "last_label" in st.session_state:
        label = st.session_state["last_label"]
        confidence = st.session_state["last_conf"]

        st.subheader("🩺 Last Detection Result")
        st.write(f"**Label:** {label}")
        st.write(f"**Confidence:** {confidence * 100:.2f}%")

        st.markdown("---")

        st.subheader("📈 Model Performance Graphs")

        if os.path.exists("training_graphs.png"):
            st.image("training_graphs.png", caption="Training Accuracy & Loss", width=600)
        else:
            st.warning("Training graphs not found. Please ensure 'training_graphs.png' exists.")

    else:
        st.warning("No recent detection result found. Please upload and detect again.")

    col1, col2 = st.columns(2)
    with col1:
        st.button("⬅️ Back to Detection", on_click=lambda: go_to("detect"))
    with col2:
        st.button("🏠 Back to Home", on_click=lambda: go_to("home"))
