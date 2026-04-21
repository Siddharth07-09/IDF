# 💃 Indian Dance Form Classifier

A professional Streamlit web application that identifies 8 classical Indian dance forms using a Hybrid Machine Learning approach (HOG + SVM/RF).

## 🚀 Features
- **Drag & Drop** image upload.
- **Real-time Prediction** across multiple models.
- **Hybrid Ensemble Voting** for improved reliability.
- **Detailed Metrics** including model accuracy and processing time.
- **Export Results** as PNG with overlaid prediction data.

## 🛠️ Tech Stack
- **Framework**: Streamlit
- **Features**: Histogram of Oriented Gradients (HOG)
- **Models**: Support Vector Machine (SVM), Random Forest (RF)
- **Imaging**: OpenCV, Pillow, Scikit-Image

## 🔧 Installation & Running

1. **Install Dependencies**:
   ```pwsh
   pip install -r requirements.txt
   ```

2. **Train Models** (Optional - if .pkl files are missing):
   ```pwsh
   python train_hog_models.py
   ```

3. **Run the App**:
   ```pwsh
   streamlit run app.py
   ```

## 📂 Project Structure
- `app.py`: The Main Streamlit interface.
- `train_hog_models.py`: Pipeline for HOG extraction and model training.
- `requirements.txt`: Package dependencies.
- `best_model.pkl`, `svm_hog_model.pkl`: Pre-trained models.

---
Built with ❤️ for Indian Classical Cultures.
