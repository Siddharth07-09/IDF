import os
import cv2
import numpy as np
import joblib
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import time

# Configuration
DATASET_PATH = r"C:\Users\C Siddharth Reddy\ML4\train"
IMG_SIZE = (128, 128)

def extract_hog_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    img_resized = cv2.resize(img, IMG_SIZE)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    
    # Extract HOG
    try:
        features = hog(gray, orientations=9, pixels_per_cell=(8, 8), 
                      cells_per_block=(2, 2), visualize=False)
        return features
    except Exception as e:
        # print(f"Error processing {img_path}: {e}")
        return None

def main():
    data = []
    labels = []
    class_names = sorted(os.listdir(DATASET_PATH))
    
    print("Loading images and extracting HOG features...")
    for class_name in class_names:
        class_dir = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"  Processing {class_name}...")
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            features = extract_hog_features(img_path)
            if features is not None:
                data.append(features)
                labels.append(class_name)
                
    X = np.array(data)
    y = np.array(labels)
    
    print(f"Dataset shape: {X.shape}")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features (CRITICAL for SVM accuracy)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 1. Train SVM
    print("Training SVM (RBF)...")
    svm = SVC(kernel='rbf', probability=True, C=10.0, gamma='scale')
    start_time = time.time()
    svm.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test_scaled))
    print(f"SVM Accuracy: {svm_acc*100:.2f}% (Took {time.time() - start_time:.2f}s)")
    
    # 2. Train Random Forest
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    start_time = time.time()
    rf.fit(X_train, y_train) # RF doesn't usually need scaling
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    print(f"RF Accuracy: {rf_acc*100:.2f}% (Took {time.time() - start_time:.2f}s)")
    
    # Save models and metadata
    print("Saving models...")
    joblib.dump(svm, 'svm_hog_model.pkl')
    joblib.dump(rf, 'rf_model.pkl')
    joblib.dump(scaler, 'hog_scaler.pkl')
    joblib.dump(class_names, 'class_names.pkl')
    
    # Save accuracies
    joblib.dump({'SVM': svm_acc, 'RF': rf_acc}, 'model_accuracies.pkl')
    print("Training complete. Assets saved.")

if __name__ == "__main__":
    main()
