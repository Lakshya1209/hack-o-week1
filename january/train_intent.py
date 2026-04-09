import json
import pickle
import os
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Download required NLTK data
def download_nltk_data():
    for resource in ['punkt', 'stopwords', 'punkt_tab']:
        nltk.download(resource, quiet=True)

download_nltk_data()

from preprocess import preprocess_to_string

# ===== WEEK 5: INTENT CLASSIFICATION — TRAINING SCRIPT =====
# Trains a Naive Bayes and Logistic Regression classifier on intent data from faq.json
# Saves both models so chatbot.py can load and use them at runtime

def load_intent_data(faq_path='faq.json'):
    with open(faq_path, 'r') as f:
        data = json.load(f)

    intents_data = data.get('intents', {})
    sentences = []
    labels = []

    for intent, examples in intents_data.items():
        for sentence in examples:
            sentences.append(preprocess_to_string(sentence))
            labels.append(intent)

    # Also pull labeled FAQs into training data
    faqs = data.get('faqs', [])
    for faq in faqs:
        preprocessed = preprocess_to_string(faq['question'])
        sentences.append(preprocessed)
        labels.append(faq.get('intent', 'general'))

    return sentences, labels


def train_naive_bayes(sentences, labels):
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', MultinomialNB(alpha=0.5))
    ])
    pipeline.fit(sentences, labels)
    return pipeline


def train_logistic_regression(sentences, labels):
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000, C=5.0, solver='lbfgs'))
    ])
    pipeline.fit(sentences, labels)
    return pipeline


def save_model(model, path):
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"  [✓] Model saved → {path}")


def main():
    print("\n" + "=" * 50)
    print("  INTENT CLASSIFIER TRAINING")
    print("  Campus Assistance System — Week 5")
    print("=" * 50)

    if not os.path.exists('faq.json'):
        print("[ERROR] faq.json not found. Run from the january/ directory.")
        return

    print("\n[1] Loading training data from faq.json ...")
    sentences, labels = load_intent_data()
    print(f"    Total training samples: {len(sentences)}")
    print(f"    Unique intents: {sorted(set(labels))}")

    print("\n[2] Training Naive Bayes classifier ...")
    nb_model = train_naive_bayes(sentences, labels)
    save_model(nb_model, 'intent_nb.pkl')

    print("\n[3] Training Logistic Regression classifier ...")
    lr_model = train_logistic_regression(sentences, labels)
    save_model(lr_model, 'intent_lr.pkl')

    print("\n[4] Quick sanity check on trained models ...")
    test_queries = [
        "when are the exams",
        "hostel accommodation please",
        "how much is the fee",
        "scholarship application process",
        "what time do classes start",
        "how do i apply for admission"
    ]

    print(f"\n  {'Query':<40} {'NB Intent':<18} {'LR Intent':<18}")
    print(f"  {'-'*40} {'-'*18} {'-'*18}")
    for q in test_queries:
        processed = preprocess_to_string(q)
        nb_pred = nb_model.predict([processed])[0]
        lr_pred = lr_model.predict([processed])[0]
        print(f"  {q:<40} {nb_pred:<18} {lr_pred:<18}")

    print("\n" + "=" * 50)
    print("  Training complete! Files generated:")
    print("    → intent_nb.pkl  (Naive Bayes model)")
    print("    → intent_lr.pkl  (Logistic Regression model)")
    print("  Run chatbot.py to start the assistant.")
    print("=" * 50 + "\n")


if __name__ == '__main__':
    main()
