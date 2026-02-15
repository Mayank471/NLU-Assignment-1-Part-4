# Compares 3 classifiers (Naive Bayes, Logistic Regression, SVM) with 3 feature types (BoW, TF-IDF, n-grams). All from scratch.

import sys
import re
import math
import random
from collections import defaultdict, Counter

# common English stopwords to filter out during preprocessing
STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'it', 'its', 'this',
    'that', 'these', 'those', 'i', 'me', 'my', 'we', 'our', 'you', 'your',
    'he', 'him', 'his', 'she', 'her', 'they', 'them', 'their', 'what',
    'which', 'who', 'whom', 'where', 'when', 'how', 'not', 'no', 'nor',
    'as', 'if', 'then', 'than', 'so', 'up', 'out', 'about', 'into',
    'over', 'after', 'before', 'between', 'under', 'again', 'further',
    'once', 'here', 'there', 'all', 'each', 'every', 'both', 'few',
    'more', 'most', 'other', 'some', 'such', 'only', 'own', 'same',
    'too', 'very', 'just', 'also'
}


def preprocess(text):
    # lowercase, strip punctuation, remove stopwords
    text = re.sub(r'[^a-z\s]', '', text.lower())
    return [t for t in text.split() if t not in STOPWORDS]


def get_features(tokens, ngram_range):
    # generate unigrams and/or bigrams depending on ngram_range
    features = []
    for n in range(ngram_range[0], ngram_range[1] + 1):
        if n == 1:
            features.extend(tokens)
        else:
            for i in range(len(tokens) - n + 1):
                features.append(' '.join(tokens[i:i + n]))
    return features


def build_vocabulary(documents, ngram_range):
    # collect all unique features from the training docs
    vocab = set()
    for doc in documents:
        vocab.update(get_features(preprocess(doc), ngram_range))
    return {word: idx for idx, word in enumerate(sorted(vocab))}


def bow_vector(doc, vocab, ngram_range):
    # count-based bag of words representation
    vec = [0] * len(vocab)
    for f in get_features(preprocess(doc), ngram_range):
        if f in vocab:
            vec[vocab[f]] += 1
    return vec


def compute_idf(documents, vocab, ngram_range):
    # IDF = log((N+1)/(df+1)) + 1, smoothed to avoid division by zero
    n_docs = len(documents)
    doc_freq = defaultdict(int)
    for doc in documents:
        for f in set(get_features(preprocess(doc), ngram_range)):
            doc_freq[f] += 1
    idf = [0.0] * len(vocab)
    for f, idx in vocab.items():
        idf[idx] = math.log((n_docs + 1) / (doc_freq.get(f, 0) + 1)) + 1
    return idf


def tfidf_vector(doc, vocab, idf, ngram_range):
    # TF-IDF = (term_count/total_terms) * IDF, then L2 normalized
    features = get_features(preprocess(doc), ngram_range)
    counts = Counter(features)
    total = len(features) if features else 1
    vec = [0.0] * len(vocab)
    for f, c in counts.items():
        if f in vocab:
            vec[vocab[f]] = (c / total) * idf[vocab[f]]
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


def extract_features(docs, vocab, method, idf, ngram_range):
    if method == 'bow':
        return [bow_vector(d, vocab, ngram_range) for d in docs]
    return [tfidf_vector(d, vocab, idf, ngram_range) for d in docs]


# Multinomial Naive Bayes classifier

class NaiveBayes:
    def __init__(self):
        self.priors = {}
        self.log_probs = {}
        self.classes = []

    def train(self, X, y):
        # compute log priors and log-likelihoods with Laplace smoothing
        self.classes = list(set(y))
        n = len(y)
        for cls in self.classes:
            docs = [X[i] for i in range(n) if y[i] == cls]
            self.priors[cls] = math.log(len(docs) / n)
            nf = len(X[0])
            counts = [0.0] * nf
            for d in docs:
                for j in range(nf):
                    counts[j] += d[j]
            total = sum(counts) + nf
            self.log_probs[cls] = [math.log((counts[j] + 1) / total) for j in range(nf)]

    def predict(self, X):
        # pick class with highest log P(class) + sum log P(features|class)
        preds = []
        for x in X:
            best, best_s = None, float('-inf')
            for cls in self.classes:
                s = self.priors[cls] + sum(x[j] * self.log_probs[cls][j] for j in range(len(x)) if x[j] > 0)
                if s > best_s:
                    best_s, best = s, cls
            preds.append(best)
        return preds


# Binary Logistic Regression with gradient descent

class LogisticRegression:
    def __init__(self, lr=0.5, n_iter=300):
        self.lr, self.n_iter = lr, n_iter
        self.w, self.b = [], 0.0

    def sigmoid(self, z):
        # clamp z to avoid overflow in exp
        return 1.0 / (1.0 + math.exp(-max(-500, min(500, z))))

    def train(self, X, y):
        # gradient descent: update weights using prediction error
        ns, nf = len(X), len(X[0])
        self.w, self.b = [0.0] * nf, 0.0
        yb = [1 if l == 'sports' else 0 for l in y]
        for _ in range(self.n_iter):
            dw, db = [0.0] * nf, 0.0
            for i in range(ns):
                err = self.sigmoid(sum(self.w[j] * X[i][j] for j in range(nf)) + self.b) - yb[i]
                for j in range(nf):
                    dw[j] += err * X[i][j]
                db += err
            for j in range(nf):
                self.w[j] -= self.lr * dw[j] / ns
            self.b -= self.lr * db / ns

    def predict(self, X):
        nf = len(self.w)
        return ['sports' if self.sigmoid(sum(self.w[j] * x[j] for j in range(nf)) + self.b) >= 0.5 else 'politics' for x in X]


# Linear SVM with hinge loss and L2 regularization

class SVM:
    def __init__(self, lr=0.001, lam=0.01, n_iter=500):
        self.lr, self.lam, self.n_iter = lr, lam, n_iter
        self.w, self.b = [], 0.0

    def train(self, X, y):
        # stochastic subgradient descent on hinge loss
        ns, nf = len(X), len(X[0])
        self.w, self.b = [0.0] * nf, 0.0
        ys = [1 if l == 'sports' else -1 for l in y]  # convert labels to +1/-1
        for _ in range(self.n_iter):
            for i in range(ns):
                cond = ys[i] * (sum(self.w[j] * X[i][j] for j in range(nf)) + self.b)
                if cond >= 1:
                    # correctly classified with margin - only regularize
                    for j in range(nf):
                        self.w[j] -= self.lr * 2 * self.lam * self.w[j]
                else:
                    # misclassified - regularize + push toward correct class
                    for j in range(nf):
                        self.w[j] -= self.lr * (2 * self.lam * self.w[j] - ys[i] * X[i][j])
                    self.b += self.lr * ys[i]

    def predict(self, X):
        nf = len(self.w)
        return ['sports' if sum(self.w[j] * x[j] for j in range(nf)) + self.b >= 0 else 'politics' for x in X]


# Evaluation: accuracy, precision, recall, F1 per class

def evaluate(name, y_true, y_pred):
    n = len(y_true)
    acc = sum(1 for t, p in zip(y_true, y_pred) if t == p) / n
    print(f"\n  {name}:")
    print(f"    Accuracy: {acc:.4f}")
    for cls in ['sports', 'politics']:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        pr = tp / (tp + fp) if tp + fp else 0
        re = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * pr * re / (pr + re) if pr + re else 0
        print(f"    {cls:>10} -> P: {pr:.4f}, R: {re:.4f}, F1: {f1:.4f}")
    return acc


# Main

def main():
    sports_file = sys.argv[1] if len(sys.argv) >= 3 else 'sports.txt'
    politics_file = sys.argv[2] if len(sys.argv) >= 3 else 'politics.txt'

    with open(sports_file, 'r', encoding='utf-8') as f:
        sports = [l.strip() for l in f if l.strip()]
    with open(politics_file, 'r', encoding='utf-8') as f:
        politics = [l.strip() for l in f if l.strip()]

    docs = sports + politics
    labels = ['sports'] * len(sports) + ['politics'] * len(politics)

    # shuffle and split 80/20 with fixed seed for reproducibility
    random.seed(42)
    combined = list(zip(docs, labels))
    random.shuffle(combined)
    split = int(len(combined) * 0.8)
    train_docs = [x[0] for x in combined[:split]]
    train_labels = [x[1] for x in combined[:split]]
    test_docs = [x[0] for x in combined[split:]]
    test_labels = [x[1] for x in combined[split:]]

    print("=" * 60)
    print("  SPORTS vs POLITICS TEXT CLASSIFIER")
    print(f"  Total: {len(docs)}, Train: {len(train_docs)}, Test: {len(test_docs)}")
    print("=" * 60)

    configs = [
        ('Bag of Words (Unigram)', 'bow', (1, 1)),
        ('TF-IDF (Unigram)', 'tfidf', (1, 1)),
        ('TF-IDF (Unigram+Bigram)', 'tfidf', (1, 2)),
    ]
    results = []

    for feat_name, method, ngram_range in configs:
        print(f"\n{'=' * 60}\n  Features: {feat_name}\n{'=' * 60}")
        vocab = build_vocabulary(train_docs, ngram_range)
        idf = compute_idf(train_docs, vocab, ngram_range) if method == 'tfidf' else None
        X_train = extract_features(train_docs, vocab, method, idf, ngram_range)
        X_test = extract_features(test_docs, vocab, method, idf, ngram_range)

        for name, clf in [('Naive Bayes', NaiveBayes()), ('Logistic Regression', LogisticRegression()), ('SVM', SVM())]:
            clf.train(X_train, train_labels)
            acc = evaluate(name, test_labels, clf.predict(X_test))
            results.append((feat_name, name, acc))

    print(f"\n{'=' * 60}\n  SUMMARY\n{'=' * 60}")
    print(f"  {'Features':<28} {'Classifier':<22} {'Accuracy'}")
    print("  " + "-" * 56)
    for f, c, a in results:
        print(f"  {f:<28} {c:<22} {a:.4f}")
    best = max(results, key=lambda x: x[2])
    print(f"\n  Best: {best[1]} with {best[0]} ({best[2]:.4f})")


if __name__ == '__main__':
    main()
