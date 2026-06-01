# AI-Driven Psoriasis Triage & Clinic Flow Simulation System

This project is a comprehensive Simulation and Modeling assignment built to satisfy the 70-marks evaluation criteria. It integrates deep learning binary classification models with discrete-event simulation to optimize patient waiting times in a dermatology clinic.

## 📊 Project Marks Breakdown Matrix
* **Dataset Analysis (20 Marks):** Kaggle notebook tracking EDA on 40,000+ skin condition images.
* **ML/DL Models (10 Marks):** Evaluation and predictions using pre-trained EfficientNet, ResNet, and MobileNet architectures for binary Psoriasis classification.
* **Simulation Framework (10 Marks):** `SimPy`-based event simulation utilizing AI predictions for real-time patient priority triaging.
* **Version Control (20 Marks):** Structured repository history with >= 20 chronological commits.
* **Presentation & UI (10 Marks):** Comprehensive report and interactive Streamlit dashboard.

## 🛠️ Tech Stack
* Python 3.x
* SimPy (Discrete-Event Simulation)
* TensorFlow / Keras (For EfficientNet, ResNet, MobileNet inference)
* Streamlit (Interactive Dashboard UI)
* Pandas, NumPy, Matplotlib, Seaborn

## How to Run the Project
1. Install dependencies: `pip install -r requirements.txt`
2. Run dashboard: `streamlit run app.py`
3. Run tests: `python test_pipeline.py`