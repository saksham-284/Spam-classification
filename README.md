# Spam-classification
a model for classifying emails into spam or not spam
spam classification using naive bayes dataset taken from kaggle total rows(5573) out of it 1 row was removed text cleaned and vectorized with countvectorizer MultinomialNB via sklearn pipeline stratified y results: Train accuracy: 0.9928 Test accuracy: 0.9865

Confusion Matrix: [[964 2] [ 13 136]]

Classification Report: precision recall f1-score ham (0) 0.99 1.00 0.99 spam (1) 0.99 0.91 0.95

Compared MultinomialNB, SVM, RandomForest, XGBoost, and KNN. MultinomialNB performed best on this dataset with lowest false negatives on the spam class

# Spam Classifier API

SMS/email spam classifier using Multinomial Naive Bayes, served as a FastAPI API and packaged with Docker.

## Results

Two vectorizers were compared on the same split (80/20, `random_state=42`, stratified), both with Multinomial Naive Bayes.

| Model | Test accuracy | False negatives | False positives | Spam recall | Spam precision |
|---|---|---|---|---|---|
| NB + CountVectorizer | 0.9865 | 13 | 2 | 0.91 | 0.99 |
| NB + TF-IDF | 0.9596 | 45 | 0 | 0.70 | 1.00 |

**Chosen model: CountVectorizer + Naive Bayes.** It missed far less spam (13 vs 45) at the cost of 2 real messages wrongly flagged. TF-IDF never flagged a real message but let about 3x more spam through. I prioritized catching spam.

**Why TF-IDF did worse (hypothesis, not yet tested):** Multinomial Naive Bayes is designed for word counts, and TF-IDF produces fractional weights, so the default smoothing (`alpha=1`) may affect them differently. Next step: tune `alpha`.

Earlier I also compared Logistic Regression and Random Forest; Naive Bayes gave the fewest false negatives.

## Project structure

| File | Purpose |
|---|---|
| `spam_classify.py` | Training and evaluation script |
| `spam_model.pkl` | Saved trained pipeline (vectorizer + model) |
| `model.py` | FastAPI app that loads the model |
| `requirements.txt` | Python dependencies |
| `Dockerfile`, `.dockerignore` | Container setup |

## Run with Docker


docker build -t spam-api .
docker run -p [8000]:[8000] spam-api


## Limitations

- Trained on one dataset, so it may not carry over to other kinds of messages.
- Bag-of-words ignores word order and context.
