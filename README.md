# ReviewCheck – AI-Based Fake Product Review Detection System

ReviewCheck is a web-based system that checks online product reviews and tells you how likely each one is to be fake, paid, or bot-written. It combines Natural Language Processing (NLP) and Machine Learning to give a trust score along with the reasons behind it.

> **Status:** Front-end website with a working demo (rule-based). The trained model and backend API are connected through one setting – see [Connect the model](#connect-the-model).

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Objectives](#objectives)
3. [Features](#features)
4. [System Architecture](#system-architecture)
5. [Tech Stack](#tech-stack)
6. [Dataset](#dataset)
7. [Project Structure](#project-structure)
8. [Installation](#installation)
9. [Usage](#usage)
10. [Connect the Model](#connect-the-model)
11. [Model Evaluation](#model-evaluation)
12. [Future Scope](#future-scope)
13. [Author](#author)

---

## Problem Statement

Customers rely on reviews before buying a product. Fake reviews – written to boost or damage a product's rating – mislead buyers and harm honest sellers. Checking thousands of reviews by hand is not practical, so an automatic detection system is needed.

## Objectives

- Classify a review as **genuine** or **fake**.
- Show **why** a review was flagged (highlighted phrases and signals).
- Compare several ML and deep learning models and pick the best one.
- Provide a simple website where anyone can paste a review and get a result.

## Features

- Paste a review and get a trust score from 0 to 100
- Highlighted suspicious phrases in the review text
- List of signals that raised or lowered the score
- Sample reviews to try instantly
- Responsive layout that works on phones and desktops
- Backend-ready: the page can call a prediction API

## System Architecture

```
Review text
    │
    ▼
Preprocessing  (clean, tokenize, remove stop words, lemmatize)
    │
    ▼
Feature extraction  (TF-IDF, sentiment, length, reviewer behaviour)
    │
    ▼
Classifier  (Logistic Regression / Naive Bayes / Random Forest / BERT)
    │
    ▼
Trust score + signals  →  Website
```

## Tech Stack

| Part | Tools |
|------|-------|
| Front-end | HTML, CSS, JavaScript |
| Back-end | Python, Flask |
| NLP | NLTK, spaCy |
| Machine learning | scikit-learn |
| Deep learning (optional) | Hugging Face Transformers (BERT), PyTorch |
| Data handling | pandas, NumPy |
| Notebooks | Jupyter |

## Dataset

Use one or more public review datasets with fake/genuine labels, for example:

- Yelp review datasets (filtered vs. recommended reviews)
- Deceptive Opinion Spam Corpus (Ott et al.)
- Amazon product review datasets

Place the downloaded files in the `data/` folder. Do not upload large datasets to GitHub – add a download link here instead.

## Project Structure

```
fake-review-detection/
├── index.html            # Website (this file)
├── README.md
├── requirements.txt
├── data/                 # Datasets (not committed)
├── notebooks/
│   └── model_training.ipynb
├── src/
│   ├── preprocess.py     # Text cleaning
│   ├── features.py       # Feature extraction
│   ├── train.py          # Model training and saving
│   └── predict.py        # Load model and score a review
├── models/
│   └── model.pkl         # Saved trained model
└── app.py                # Flask API
```

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/fake-review-detection.git
cd fake-review-detection

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Suggested `requirements.txt`:

```
flask
flask-cors
pandas
numpy
scikit-learn
nltk
joblib
```

## Usage

**Run only the website (demo mode):** open `index.html` in any browser. No server is needed.

**Train the model:**

```bash
python src/train.py
```

**Start the API:**

```bash
python app.py
```

The API runs at `http://localhost:5000`.

## Connect the Model

1. Create a `/predict` route in `app.py` that accepts JSON and returns a score:

   ```python
   from flask import Flask, request, jsonify
   from flask_cors import CORS
   import joblib

   app = Flask(__name__)
   CORS(app)
   model = joblib.load("models/model.pkl")

   @app.route("/predict", methods=["POST"])
   def predict():
       review = request.json["review"]
       fake_probability = model.predict_proba([review])[0][1]
       return jsonify({
           "score": round(fake_probability * 100),
           "signals": []
       })

   if __name__ == "__main__":
       app.run(debug=True)
   ```

2. In `index.html`, set the endpoint near the top of the script:

   ```js
   const API_URL = "http://localhost:5000/predict";
   ```

If the API is not reachable, the page falls back to the built-in demo rules.

## Model Evaluation

Fill in this table after training and testing.

| Model | Accuracy | Precision | Recall | F1-score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | – | – | – | – |
| Naive Bayes | – | – | – | – |
| Random Forest | – | – | – | – |
| BERT (fine-tuned) | – | – | – | – |

Metrics used: accuracy, precision, recall, F1-score, and the confusion matrix. Recall on the fake class matters most, since missing a fake review is the costly mistake.

## Future Scope

- Browser extension that checks reviews directly on shopping sites
- Reviewer-level analysis (posting frequency, rating patterns)
- Support for Indian languages and mixed-language reviews
- Detection of AI-generated reviews
- Bulk upload of reviews as a CSV file

## Author

**[Your Name]**
[Your College / Department] – [Year]
Guide: [Guide Name]
Contact: [your-email@example.com]

## License

This project is built for academic purposes. Released under the MIT License.
