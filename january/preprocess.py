import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Download required NLTK data silently
def download_nltk_data():
    resources = ['punkt', 'stopwords', 'punkt_tab']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception:
            pass

download_nltk_data()

# ===== WEEK 2: PREPROCESSING STUDENT QUERIES =====
# Implements: lowercasing, tokenization, stopword removal, punctuation removal

def remove_punctuation(text):
    return re.sub(r'[^\w\s]', '', text)

def lowercase(text):
    return text.lower()

def tokenize(text):
    return word_tokenize(text)

def remove_stopwords(tokens):
    stop_words = set(stopwords.words('english'))
    # Keep question words that are important for FAQ matching
    keep_words = {'what', 'when', 'where', 'who', 'how', 'which', 'why', 'is', 'are', 'can', 'do'}
    filtered = [t for t in tokens if t not in stop_words or t in keep_words]
    return filtered

def preprocess(text):
    """Full preprocessing pipeline: lowercase → remove punctuation → tokenize → remove stopwords"""
    text = lowercase(text)
    text = remove_punctuation(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens)
    return tokens

def preprocess_to_string(text):
    """Returns preprocessed text as a single string (for TF-IDF input)"""
    tokens = preprocess(text)
    return ' '.join(tokens)
