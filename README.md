# 📰 20 Newsgroups Text Classification

Automatically classify text documents into **20 categories** using TF-IDF vectorization and Machine Learning.

---

## 🏗️ Project Structure

```
news_detection/
├── config.py                 # Central configuration
├── data_loader.py            # Dataset loading & splitting
├── preprocessing.py          # Text cleaning
├── feature_engineering.py    # TF-IDF vectorization
├── models.py                 # Model definitions & training
├── evaluation.py             # Metrics & visualizations
├── pipeline.py               # End-to-end training pipeline
├── app.py                    # Streamlit web UI
├── requirements.txt          # Dependencies
├── outputs/
│   ├── models/               # Saved models & vectorizer
│   └── plots/                # Generated charts
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python pipeline.py
```
This will:
- Download the 20 Newsgroups dataset
- Clean & preprocess text
- Build TF-IDF features (50K features, unigrams + bigrams)
- Train **Multinomial Naive Bayes** and **Logistic Regression**
- Tune the best model with GridSearchCV
- Save models, vectorizer, and visualizations

### 3. Launch Web App
```bash
streamlit run app.py
```

---

## 🤖 Models

| Model | Description |
|---|---|
| **Multinomial Naive Bayes** | Fast probabilistic baseline |
| **Logistic Regression** | Strong linear classifier, tuned via GridSearchCV |

---

## 📊 Feature Engineering

- **TF-IDF** with 50,000 max features
- **Unigrams + Bigrams** for phrase-level understanding
- **Sublinear TF** (`1 + log(tf)`) for frequency dampening
- English **stop words** removed
- **L2 normalization**

---

## 📈 Generated Visualizations

After running the pipeline, check `outputs/plots/` for:
- Confusion matrices per model
- Model comparison bar chart
- Word clouds per category
- Top TF-IDF features per class
- Class distribution chart

---

## 🌐 Streamlit App Features

- Real-time text classification
- Top-5 category predictions with confidence scores
- Sample text buttons for quick testing
- Modern dark UI with glassmorphism design

---

## 📂 The 20 Categories

`alt.atheism` · `comp.graphics` · `comp.os.ms-windows.misc` · `comp.sys.ibm.pc.hardware` · `comp.sys.mac.hardware` · `comp.windows.x` · `misc.forsale` · `rec.autos` · `rec.motorcycles` · `rec.sport.baseball` · `rec.sport.hockey` · `sci.crypt` · `sci.electronics` · `sci.med` · `sci.space` · `soc.religion.christian` · `talk.politics.guns` · `talk.politics.mideast` · `talk.politics.misc` · `talk.religion.misc`

---

## 📜 License

This project is for educational purposes.
