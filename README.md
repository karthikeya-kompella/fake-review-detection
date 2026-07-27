#  Fake Review Detection using Machine Learning

A Natural Language Processing (NLP) project that detects **fake (computer-generated) reviews** and distinguishes them from **genuine user reviews** using supervised machine learning techniques.

The project performs complete text preprocessing, feature extraction using **TF-IDF**, trains multiple classification models, compares their performance, and saves the best-performing model for future predictions.

---

##  Project Overview

Online reviews heavily influence purchasing decisions, making fake reviews a serious problem for e-commerce platforms. This project builds an intelligent review classification system capable of identifying fraudulent reviews using classical machine learning and NLP techniques.

The workflow includes:

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Feature engineering
* TF-IDF vectorization
* Training multiple ML models
* Performance evaluation
* Best model selection
* Model serialization
* Review prediction
* Unsupervised clustering using K-Means

---

##  Features

* Text preprocessing pipeline
* Stopword removal
* Lemmatization
* TF-IDF feature extraction
* Multiple machine learning classifiers
* Confusion matrix visualization
* Model performance comparison
* Automatic best model selection
* Save trained model using Joblib
* Predict whether a new review is Fake or Genuine
* K-Means clustering for unsupervised analysis

---

##  Dataset

The dataset contains customer reviews along with their corresponding labels.

**Target Labels**

| Label | Meaning                          |
| ----- | -------------------------------- |
| CG    | Computer Generated (Fake Review) |
| OR    | Original (Genuine Review)        |

Additional dataset attributes include:

* Review text
* Category
* Rating

---

##  Tech Stack

* Python
* Pandas
* NumPy
* NLTK
* Scikit-learn
* Matplotlib
* Seaborn
* Joblib

---

## 📖 Project Workflow

### 1. Data Loading

* Load review dataset
* Rename required columns
* Convert labels into binary targets

```
CG → 1 (Fake)
OR → 0 (Genuine)
```

---

### 2. Exploratory Data Analysis

The project analyzes:

* Fake vs Genuine review distribution
* Review categories
* Rating statistics
* Missing values

Visualizations include:

* Bar charts
* Distribution plots
* Summary statistics

---

### 3. Text Preprocessing

The reviews are cleaned using several NLP techniques:

* Convert text to lowercase
* Remove URLs
* Remove numbers
* Remove punctuation
* Tokenization
* Stopword removal
* Word lemmatization

The cleaned reviews are then used for model training.

---

### 4. Feature Engineering

Apart from textual preprocessing, additional review-based features are explored:

* Review length
* Number of exclamation marks
* Capital letter ratio

These features are analyzed using boxplots to observe behavioral differences between fake and genuine reviews.

---

### 5. Train-Test Split

The dataset is divided into:

* **80% Training**
* **20% Testing**

using stratified sampling to preserve class balance.

---

### 6. TF-IDF Vectorization

Text is converted into numerical vectors using:

* TF-IDF
* Maximum 5000 features
* Unigrams and Bigrams

```
TF-IDF
max_features = 5000
ngram_range = (1,2)
```

---

##  Machine Learning Models

The project compares three popular machine learning algorithms.

### Naive Bayes

* Fast baseline classifier
* Efficient for text classification

---

### Logistic Regression

* Linear classifier
* Strong performance on sparse TF-IDF features

---

### Linear Support Vector Machine (Linear SVM)

* High-dimensional text classification
* Effective for NLP tasks

---

##  Model Evaluation

Each model is evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

A comparison chart is generated to visualize performance across all models.

The model with the highest **F1 Score** is automatically selected as the best-performing classifier.

---

##  Model Persistence

The project saves:

```
best_model.pkl
tfidf_vectorizer.pkl
model_results.csv
```

This allows the trained model to be reused without retraining.

---

##  Predicting New Reviews

The notebook includes a prediction function that:

1. Cleans the input review
2. Applies TF-IDF transformation
3. Predicts whether the review is:

```
FAKE (Computer Generated)

or

GENUINE
```

Example predictions are demonstrated within the notebook.

---

##  Unsupervised Learning

In addition to supervised classification, the project performs:

### K-Means Clustering

* Number of clusters: 2
* Applied on TF-IDF vectors
* Compares generated clusters with actual labels

This demonstrates how unsupervised learning groups similar review patterns.

---

##  Project Structure

```
Fake-Review-Detection/
│
├── Fake_Review_Detection.ipynb
├── best_model.pkl
├── tfidf_vectorizer.pkl
├── model_results.csv
└── README.md
```

---

##  Installation

Clone the repository

```bash
git clone https://github.com/karthikeya5258044/fake-review-detection.git
```

Move into the project directory

```bash
cd fake-review-detection
```

Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk joblib
```

Launch Jupyter Notebook

```bash
jupyter notebook
```

---

##  Future Improvements

* Deep Learning models (LSTM, GRU)
* Transformer-based models (BERT, RoBERTa)
* Explainable AI using SHAP/LIME
* Flask/FastAPI deployment
* Real-time review prediction API
* Web application interface
* Hyperparameter tuning
* Cross-validation

---

##  Learning Outcomes

Through this project, the following concepts were explored:

* Natural Language Processing
* Text preprocessing
* TF-IDF vectorization
* Machine Learning for text classification
* Model evaluation metrics
* Confusion matrix analysis
* Model serialization
* Unsupervised clustering
* Data visualization

---

##  Author

**Karthikeya**

If you found this project helpful, consider giving the repository a ⭐.

A couple of improvements to the notebook before recruiters see it:

* Replace the hard-coded Windows dataset path with a relative path (e.g., `data/fake_reviews_dataset.csv`).
* Move all `pip install` commands into a `requirements.txt` instead of the notebook.
* Add the actual dataset (or instructions for obtaining it) and include the final evaluation metrics in the README.
* Add sample output screenshots (confusion matrices and model comparison chart) to make the repository more visually appealing.
