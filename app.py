import streamlit as st
import cv2
import numpy as np
import joblib
import time
from skimage.feature import hog
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io

# page config
st.set_page_config(page_title="Indian Dance Classifier", page_icon="💃", layout="wide")

# Custom CSS for Premium Design
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    .prediction-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #1e2130;
        border: 1px solid #3e4150;
        text-align: center;
        margin-bottom: 20px;
    }
    .prediction-title {
        font-size: 2.5rem;
        font-weight: bold;
        color: #ff4b4b;
    }
    .header-style {
        font-size: 3rem;
        font-weight: 800;
        background: -webkit-linear-gradient(#eee, #333);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Helper Functions ---
@st.cache_resource
def load_models():
    try:
        svm = joblib.load('svm_hog_model.pkl')
        rf = joblib.load('rf_model.pkl')
        scaler = joblib.load('hog_scaler.pkl')
        classes = joblib.load('class_names.pkl')
        accuracies = joblib.load('model_accuracies.pkl')
        return svm, rf, scaler, classes, accuracies
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None, None

def preprocess_image(image):
    # Convert PIL to CV2
    img_array = np.array(image)
    img_cv2 = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    # Resize and Gray
    img_resized = cv2.resize(img_cv2, (128, 128))
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    # HOG
    features = hog(gray, orientations=9, pixels_per_cell=(8, 8), 
                  cells_per_block=(2, 2), visualize=False)
    return features

def overlay_prediction_on_image(image, prediction, model_name, acc):
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    width, height = draw_img.size
    
    # Add overlay bar at bottom
    rect_height = int(height * 0.2)
    draw.rectangle([0, height-rect_height, width, height], fill=(0, 0, 0, 180))
    
    # Use default font (can't guarantee custom font path on all systems)
    text = f"{prediction.capitalize()} ({acc*100:.1f}% Model Acc)"
    subtext = f"Model: {model_name}"
    
    # Simple text positioning
    draw.text((20, height - rect_height + 10), text, fill="white")
    draw.text((20, height - 30), subtext, fill="#ff4b4b")
    
    return draw_img

# --- Main App ---
def main():
    st.markdown('<h1 class="header-style">Indian Dance Form Classifier</h1>', unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #888;'>Upload an image to identify the classical Indian Dance Form instantly.</p>", unsafe_allow_html=True)

    svm, rf, scaler, classes, model_accs = load_models()
    
    if svm is None:
        st.warning("Models not found. Please run training script first.")
        return

    # Sidebar
    with st.sidebar:
        st.header("📊 Model Metrics")
        for m, acc in model_accs.items():
            st.metric(label=f"{m} Accuracy", value=f"{acc*100:.1f}%")
        
        st.divider()
        st.info("Classes: " + ", ".join([c.capitalize() for c in classes]))

    # File Uploader
    uploaded_file = st.file_uploader("📸 Drag and drop or browse for an image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])
        
        image = Image.open(uploaded_file).convert('RGB')
        
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            with st.spinner("✨ Analyzing Dance Patterns..."):
                start_time = time.time()
                
                # Preprocess
                features = preprocess_image(image)
                features_scaled = scaler.transform(features.reshape(1, -1))
                
                # Predictions
                # SVM
                svm_pred_idx = svm.predict(features_scaled)[0]
                svm_probs = svm.predict_proba(features_scaled)[0]
                
                # RF (Random Forest doesn't need scaler in my training script)
                rf_pred_idx = rf.predict(features.reshape(1, -1))[0]
                rf_probs = rf.predict_proba(features.reshape(1, -1))[0]
                
                # Ensemble (Weighted Average)
                # Weights from user: 0.4 and 0.6 (normalized from [0.4, 0.3] etc)
                ensemble_probs = (svm_probs * 0.6) + (rf_probs * 0.4)
                ensemble_idx = classes[np.argmax(ensemble_probs)]
                
                proc_time = time.time() - start_time
            
            # Display Results
            st.markdown(f"""
                <div class="prediction-card">
                    <p style='color: #888; margin-bottom: 5px;'>PREDICTED DANCE FORM</p>
                    <p class="prediction-title">{ensemble_idx.upper()}</p>
                    <p style='color: #aaa;'>⚡ Processed in {proc_time:.2f}s</p>
                </div>
            """, unsafe_allow_html=True)
            
            st.subheader("🤖 Model Consensus")
            comparison_df = pd.DataFrame({
                "Model": ["SVM+HOG", "Random Forest", "Ensemble (Final)"],
                "Prediction": [svm_pred_idx.capitalize(), rf_pred_idx.capitalize(), ensemble_idx.capitalize()],
                "Model Accuracy": [f"{model_accs['SVM']*100:.1f}%", f"{model_accs['RF']*100:.1f}%", "-"]
            })
            st.table(comparison_df)

            # Bar Chart for confidence
            st.subheader("📈 Classification Confidence (Ensemble)")
            conf_df = pd.DataFrame({
                "Dance Form": [c.capitalize() for c in classes],
                "Confidence": ensemble_probs
            }).sort_values("Confidence", ascending=False)
            
            st.bar_chart(conf_df.set_index("Dance Form"))

            # Download Result
            st.subheader("💾 Export Results")
            result_img = overlay_prediction_on_image(image, ensemble_idx, "Hybrid SVM-RF", model_accs['SVM'])
            
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            byte_im = buf.getvalue()
            
            st.download_button(
                label="📥 Download Result Image (PNG)",
                data=byte_im,
                file_name=f"prediction_{ensemble_idx}.png",
                mime="image/png"
            )

    else:
        # Instruction/Mockup area
        st.divider()
        st.markdown("### How it works")
        cols = st.columns(3)
        cols[0].markdown("#### 1. Preprocessing\nImages are resized to 128x128 and converted to grayscale to focus on silhouette and posture.")
        cols[1].markdown("#### 2. HOG Features\nHistogram of Oriented Gradients extracts 8,100 distinctive edge-based features.")
        cols[2].markdown("#### 3. Hybrid Voting\nPredictions from SVM and Random Forest are combined for maximum reliability.")

if __name__ == "__main__":
    main()
