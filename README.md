# Fake-News-Detector-Using-NLP-And-ML
Fake News Detector is a machine learning–based web application that identifies whether a news article is real or fake using Natural Language Processing (NLP) techniques. The project analyzes textual data, extracts meaningful features, and applies trained ML models to make accurate predictions.  
# Fake News Detection System
### MCA Major Project

A web application to detect fake news using NLP and Machine Learning,
built with Python, Streamlit, and scikit-learn.

---

## Project Structure

```
fake_news_detector/
├── app.py              # Main Streamlit app
├── train_model.py      # Model training script (run with real dataset)
├── requirements.txt    # Python dependencies
├── model/              # Saved model (auto-created)
│   └── fake_news_model.pkl
├── data/               # Dataset folder (add your CSVs here)
│   ├── Fake.csv
│   └── True.csv
└── README.md
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Train with real ISOT dataset
Download from Kaggle:
https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Place `Fake.csv` and `True.csv` in the `data/` folder, then run:
```bash
python train_model.py
```

### 3. Run the app
```bash
streamlit run app.py
```

Open your browser at: http://localhost:8501

---

## Features

- Headline / Text input with fake news classification
- URL scraper — extracts and analyzes article text from any news URL
- Confidence score breakdown (Fake / Uncertain / Credible)
- Keyword signal detection (flagged + credible signals)
- Related sources & fact-check links
- Sidebar with model info and verdict guide

---

## ML Model

| Component | Detail |
|-----------|--------|
| Algorithm | Passive Aggressive Classifier |
| Features  | TF-IDF (unigrams + bigrams) |
| Dataset   | ISOT Fake News Dataset (44,000+ articles) |
| Accuracy  | ~99% on ISOT test set |

---

## Tech Stack

- **Frontend**: Streamlit
- **ML**: scikit-learn (TF-IDF + PAC)
- **NLP**: NLTK, regex preprocessing
- **Scraping**: BeautifulSoup + requests
- **Storage**: joblib (model persistence)

---

## Future Enhancements

- [ ] Integrate BERT / fine-tuned transformer model
- [ ] Add Google Fact Check API for real-time source lookup
- [ ] Add social media share analysis (Twitter engagement)
- [ ] Multi-language support
- [ ] User history and saved searches (with login)
- [ ] Admin dashboard with model metrics
