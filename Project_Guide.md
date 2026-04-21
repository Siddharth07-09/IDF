# 💃 Indian Dance Classifier: The Beginner's Guide

![Project Banner](file:///C:/Users/C%20Siddharth%20Reddy/.gemini/antigravity/brain/5b489441-35d7-4822-8cfe-66a5f6066bd9/dance_classifier_banner_1775853268668.png)

Welcome to the **Indian Dance Classifier**! This project is a blend of ancient culture and cutting-edge Artificial Intelligence. This guide will help you understand what this "app" does, how it "thinks," and how you can use it—even if you've never looked at a line of code in your life.

---

## 🌟 What is this project?

Imagine you have a photo of a beautiful performance, but you're not sure if it's **Bharatanatyam** or **Odissi**. This application is like a virtual dance master. You upload a picture, and the computer analyzes the posture, the angles of the arms, and the silhouette to tell you which of the 8 major Indian classical dance forms it likely is.

### The 8 Dances we recognize:
1. **Bharatanatyam** (Tamil Nadu)
2. **Kathak** (North India)
3. **Kathakali** (Kerala)
4. **Kuchipudi** (Andhra Pradesh)
5. **Manipuri** (Manipur)
6. **Mohiniyattam** (Kerala)
7. **Odissi** (Odisha)
8. **Sattriya** (Assam)

---

## 🧠 How does the AI "See"?

Computers don't see colors and faces the way we do. They see numbers. To help our "Artificial Brain" understand dance, we use a process called **HOG (Histogram of Oriented Gradients)**.

### The Process in Simple Steps:

![AI Vision Diagram](file:///C:/Users/C%20Siddharth%20Reddy/.gemini/antigravity/brain/5b489441-35d7-4822-8cfe-66a5f6066bd9/ai_vision_diagram_1775853294941.png)

1. **The Photo**: You provide a normal color photo.
2. **The Outline (The "HOG" Part)**: The computer ignores the colors and looks only at the **outlines** and **shadows**. It measures the direction of lines (the "gradients"). For a dancer, this highlights the specific geometric shapes they make with their bodies.
3. **The Brain (The "Model")**: The computer takes that complicated outline and compares it to thousands of other outlines it has seen before. 
4. **The Verdict**: It gives you a final answer based on where it sees the most similarities!

---

## 🚀 How to use the App

You don't need to be a programmer to run this. Follow these three steps:

### 1. The Setup
Make sure you have the project folder on your computer. You'll need to install the "tools" the computer needs by typing this into your terminal:
```pwsh
pip install -r requirements.txt
```

### 2. Launching the App
Type this command to open the interface in your web browser:
```pwsh
streamlit run app.py
```

### 3. Classifying a Dance
- **Upload**: Click the "Browse files" button or drag a photo into the box.
- **Wait**: The AI will take about 1-2 seconds to "look" at the photo.
- **Results**: You will see the name of the dance in big letters, along with a chart showing how sure the AI is about its choice.
- **Save**: Click the "Download" button to save a copy of your result!

---

## ❓ Troubleshooting (FAQ)

> [!TIP]
> **"The result is wrong!"**
> AI isn't perfect. It works best if the dancer is against a simple background and their whole body (posture) is visible. If the photo is too blurry or zoomed in on just a face, the AI might get confused!

> [!IMPORTANT]
> **"I see an error about 'Module Not Found'"**
> This usually means Step 1 (Setup) didn't finish. Try running the `pip install` command again.

---

## 🤓 For the Curious (Technical Details)
If you want to know what's under the hood:
- **Feature Extractor**: HOG (Histogram of Oriented Gradients) from `skimage`.
- **Classifiers**: A weighted ensemble of **SVM (Support Vector Machine)** and **Random Forest**.
- **Web UI**: Built entirely in **Streamlit** for a responsive, modern experience.

---
*Created with passion for Art and Science.*
