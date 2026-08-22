# 🌾 Agriculture Crop Price Prediction

An end-to-end Machine Learning project to predict agricultural mandi prices (Modal Price) using historical commodity trade data and an interactive Streamlit UI.

---

## 🚀 Features
- **Data Preprocessing & EDA**: Automatic cleaning, outlier handling, and temporal feature extraction.
- **Machine Learning Models**: Benchmarked Linear Regression, Decision Trees, Random Forest, and Gradient Boosting.
- **Interactive Web App**: User-friendly Streamlit dashboard for real-time price predictions.
- **Model Pipeline**: Pre-trained scikit-learn pipeline saved with `joblib`.

---

## 🛠️ Tech Stack
- **Language**: Python 3.10+
- **Data & ML**: Pandas, NumPy, Scikit-learn, Joblib
- **Visualization**: Matplotlib, Seaborn
- **Web UI**: Streamlit

---

## 📁 Project Structure

```
agriculture-crop-production-prediction/
├── app.py                # Streamlit Web Application
├── requirements.txt      # Project Dependencies
├── PROJECT_REPORT.md     # Full Project Technical Report
├── data/                 # Raw dataset records
├── models/               # Saved model artifacts (.joblib)
├── notebooks/            # Jupyter notebooks for analysis
├── outputs/              # Evaluation metrics & figures
└── src/                  # Core Python modules (preprocess, train, predict)
```

---

## ⚡ Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/parekhmeet033/Intern_1.git
cd Intern_1/agriculture-crop-production-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Web App
```bash
streamlit run app.py
```

### 4. Train Model / Run Analysis
```bash
python src/train_model.py
```

---

## 📊 Model Performance

| Model | Test R² | Status |
| :--- | :---: | :--- |
| **Random Forest (Tuned)** | **~0.93** | Selected Best Model |
| Decision Tree | ~0.93 | Overfitting gap observed |
| Gradient Boosting | ~0.52 | Baseline ensemble |
| Linear Regression | < 0.00 | Baseline linear |

---

## 📄 License
This project is open-source under the MIT License.
