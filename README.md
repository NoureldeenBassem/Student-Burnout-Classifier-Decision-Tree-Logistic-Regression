# 🎓 Student Burnout Risk Predictor

An interactive web application that predicts a student's **burnout risk level** (Low / Medium / High) based on their AI usage habits, academic performance, and behavioral indicators.

Built with **Streamlit** · Powered by **Scikit-Learn Pipelines**

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app-url.streamlit.app)

---

## 📊 Models

The app lets the user choose between two trained classifiers:

| Model | Accuracy | F1-Score (weighted) |
|---|---|---|
| Logistic Regression ⭐ | 53.59% | 0.5356 |
| Decision Tree | 52.54% | 0.5242 |

Both models are trained on **50,000 student records** using a full Scikit-Learn Pipeline (encoding + model) to prevent data leakage.

---

## 📁 Project Structure

```
├── app.py                          # Streamlit application
├── requirements.txt                # Python dependencies
├── DecisionTree_pipeline.pkl       # Trained Decision Tree pipeline
├── LogisticRegression_pipeline.pkl # Trained Logistic Regression pipeline
└── README.md
```

---

## 🛠️ Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/NoureldeenBassem/student-burnout-predictor.git
cd student-burnout-predictor

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## ☁️ Deploy to Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Click **New app**.
4. Select your repository, branch (`main`), and set `app.py` as the main file.
5. Click **Deploy**.

---

## 👤 Author

**Noureldeen Bassem**  
Computer & Intelligent Systems Engineering · Future University in Egypt  
GitHub: [@NoureldeenBassem](https://github.com/NoureldeenBassem)
