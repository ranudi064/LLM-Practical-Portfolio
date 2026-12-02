# Lab 1 – Sentiment Analysis Using Traditional Machine Learning

**Module:** PUSL 3205 – Large Language Models and Generative AI
**Topic:** Text preprocessing, Bag-of-Words and classical machine learning
**Language:** Python (Jupyter / Google Colab)

A small sentiment classifier that decides whether a single review sentence (product, film or restaurant) is **positive** or **negative**. The notebook walks through the full text-classification pipeline: loading the data, cleaning it, exploring it, building Bag-of-Words features, training and comparing three models, evaluating them, and testing the best one on new sentences to see where it fails.

## Dataset

[Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) (UCI Machine Learning Repository).

| Source | Sentences |
|--------|----------:|
| Amazon (product reviews) | 1,000 |
| IMDb (film reviews) | 1,000 |
| Yelp (restaurant reviews) | 1,000 |

- 3,000 sentences in total, perfectly balanced (1,500 positive / 1,500 negative).
- 18 exact duplicates (none with conflicting labels) were removed, leaving **2,982 sentences**.
- The notebook downloads and extracts the dataset automatically on first run.

## Pipeline

1. **Load and inspect** – read the three tab-separated files (with `quoting=csv.QUOTE_NONE`, because the sentences contain quote marks), check for nulls, duplicates and class balance.
2. **Preprocess** – lowercase, remove apostrophes and punctuation, collapse whitespace.
   Stopwords are **kept** for training so negation words (`not`, `no`, `never`) stay available as features. They are removed only in the exploratory plots.
3. **Explore** – most frequent words overall and per class.
4. **Split** – 80% train / 20% test, stratified by label (`random_state=42`).
5. **Bag-of-Words** – `CountVectorizer` fitted on the training set only (vocabulary of 4,573 words, 99.77% sparse).
6. **Train** – Logistic Regression, Linear SVM and Multinomial Naive Bayes, compared with 5-fold stratified cross-validation and the held-out test set.
7. **Evaluate** – accuracy, precision, recall, F1, confusion matrices, and an error analysis by data source and by negation.
8. **Test on new sentences** – clear positive/negative, negated, and unusual sentences (sarcasm, mixed sentiment, neutral, gibberish).

## Results

| Model | CV accuracy (mean ± std) | Test accuracy | Test precision | Test recall | Test F1 |
|-------|:------------------------:|--------------:|---------------:|------------:|--------:|
| Logistic Regression | 0.8168 ± 0.0192 | 0.8007 | 0.7993 | 0.8020 | 0.8007 |
| Linear SVM | 0.8130 ± 0.0212 | 0.8107 | 0.8033 | 0.8221 | 0.8126 |
| **Naive Bayes** | **0.8306 ± 0.0103** | **0.8191** | **0.8231** | **0.8121** | **0.8176** |

Naive Bayes had the highest test F1, but the gaps between models are smaller than the fold-to-fold variation, so the three models are best treated as roughly equal.

**Naive Bayes confusion matrix (test set, 597 sentences):** TN = 247, FP = 52, FN = 56, TP = 242 – errors are spread evenly across both classes.

### Key findings from error analysis

- Error rate was similar across sources (Amazon 16.3%, IMDb 18.9%, Yelp 18.8%).
- Sentences containing a negation word had a higher error rate (**23.7%**) than those without (**16.5%**).
- About a third (33.1%) of distinct words in the test set never appear in training and are ignored by Bag-of-Words.
- The model handles clear sentiment words well ("love", "worst", "rude") but struggles with negation ("not bad at all"), sarcasm, mixed opinions and neutral statements, because Bag-of-Words ignores word order.

## Getting started

### Requirements

- Python 3.8+
- pandas, NumPy, matplotlib, seaborn, scikit-learn, NLTK

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk jupyter
```

### Run

```bash
jupyter notebook Lab_01.ipynb
```

Or upload `Lab_01.ipynb` to Google Colab and run all cells. If the automatic dataset download fails, download the zip manually from the UCI page and place the three `.txt` files (`amazon_cells_labelled.txt`, `imdb_labelled.txt`, `yelp_labelled.txt`) in a folder named `sentiment_data/`.

## Repository contents

```
.
├── Lab_01.ipynb   # Full notebook: code, outputs and written observations
└── README.md
```

## Limitations and next steps

- Bag-of-Words has no sense of word order, so it cannot reliably handle negation or sarcasm.
- The training data only covers product, film and restaurant reviews; other domains will likely perform worse.
- Natural improvements: bigrams, TF-IDF weighting, and a transformer model such as BERT. This notebook serves as a baseline for comparison with the large language model work later in the module.

