# Fake Review Detection

An NLP classifier that tells **computer-generated (fake) product reviews** from
**genuine ones**, comparing Naive Bayes, Logistic Regression and Linear SVM on
TF-IDF features. Best model: **Linear SVM — 89.6 % accuracy, F1 0.896** on
8,087 held-out reviews.

---

## Overview

Online reviews drive purchase decisions, and machine-generated reviews are now
cheap to produce at scale. This project builds a complete text-classification
pipeline — cleaning, exploratory analysis, feature extraction, model comparison,
model export and a prediction function — and also checks whether unsupervised
clustering can separate the two classes without labels.

## Dataset

| | |
|---|---|
| File | `fake reviews dataset.csv` (included) |
| Size | 40,432 reviews — perfectly balanced: 20,216 fake, 20,216 genuine |
| Labels | `CG` = computer-generated (fake), `OR` = original (genuine) |
| Columns | `category` (10 Amazon product categories), `rating` (1–5), `label`, `text_` |

## Pipeline

1. **Load and label** — `CG → 1`, `OR → 0`
2. **Exploratory analysis** — class balance, category and rating distributions, missing values
3. **Text cleaning** — lower-casing; removing URLs, numbers and punctuation;
   tokenisation; stop-word removal; WordNet lemmatisation (NLTK)
4. **Behavioural features** — review length, exclamation marks and capital-letter
   ratio, compared across classes with box plots
5. **Split** — 80 / 20, stratified (32,345 train / 8,087 test)
6. **TF-IDF** — unigrams + bigrams, 5,000 features
7. **Models** — Multinomial Naive Bayes, Logistic Regression, Linear SVM
8. **Evaluation** — accuracy, precision, recall, F1, confusion matrices, comparison chart
9. **Export** — best model (by F1) and vectoriser saved with joblib
10. **Unsupervised check** — K-Means (k = 2) on TF-IDF vectors compared with true labels

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.864 | 0.874 | 0.850 | 0.862 |
| Logistic Regression | 0.892 | 0.894 | 0.889 | 0.892 |
| **Linear SVM** | **0.896** | **0.895** | **0.897** | **0.896** |

- Linear models on sparse TF-IDF features clearly beat Naive Bayes.
- **K-Means does not recover the labels** — both clusters contain a near-even mix
  of fake and genuine reviews, showing that the distinction is learnable with
  supervision but not obvious from overall word usage.

## Tech Stack

| | |
|---|---|
| Language | Python 3 |
| Data | Pandas, NumPy |
| NLP | NLTK (stop words, WordNet lemmatiser) |
| ML | scikit-learn (TF-IDF, MultinomialNB, LogisticRegression, LinearSVC, KMeans) |
| Visualisation | Matplotlib, Seaborn |
| Persistence | joblib |

## Getting Started

```bash
git clone https://github.com/karthikeya-kompella/fake-review-detection.git
cd fake-review-detection
pip install pandas numpy nltk scikit-learn matplotlib seaborn joblib jupyter
jupyter notebook Fake_Review_Detection.ipynb
```

The notebook reads `fake_reviews_dataset.csv`; rename the included
`fake reviews dataset.csv` to that name (or update the path in the loading cell).

Running the notebook produces `best_model.pkl`, `tfidf_vectorizer.pkl` and
`model_results.csv`.

## Predicting a New Review

```python
predict_review("Great great great product great quality great price great everything")
# -> 'FAKE (Computer Generated)'
```

## Project Structure

```
├── Fake_Review_Detection.ipynb   full pipeline
├── fake reviews dataset.csv      40,432 labelled reviews
└── README.md
```

## Future Work

- Transformer models (DistilBERT / RoBERTa) and comparison with TF-IDF baselines
- Cross-validation and hyper-parameter tuning
- Explanations of individual predictions (SHAP / LIME)
- A FastAPI endpoint for real-time scoring

## Author

**Karthikeya Kompella** — [GitHub](https://github.com/karthikeya-kompella) ·
[LinkedIn](https://www.linkedin.com/in/karthikeyakompella/)
