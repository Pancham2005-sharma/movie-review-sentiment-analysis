# Movie Review Sentiment Analysis (NLP)

Classifies movie reviews as positive or negative using text preprocessing, TF-IDF vectorization, and classification models — comparing two classic NLP approaches on real, messy review text.

**Dataset:** `moviereviews.tsv` — 2,000 movie reviews (NLTK movie review corpus), originally balanced 1,000 positive / 1,000 negative.

## Approach
- **Data quality check first:** found 35 missing (NaN) reviews and 27 whitespace-only reviews in the raw 2,000 — both dropped, leaving a clean, still-balanced set of 1,938 reviews (969 negative / 969 positive)
- **Text cleaning:** lowercased text, stripped punctuation/non-letter characters, collapsed extra whitespace
- **Feature extraction:** TF-IDF vectorization capped at the top 5,000 features
- **80/20 stratified train/test split** (1,550 train / 388 test) to preserve class balance
- Compared two models: Logistic Regression and Multinomial Naive Bayes

## Model Comparison

| Model | Accuracy | Pos Recall | Neg Recall |
|---|---|---|---|
| **Logistic Regression** | **85.6%** | 0.85 | 0.86 |
| Multinomial Naive Bayes | 82.5% | 0.78 | 0.87 |

**Selected model: Logistic Regression** — highest accuracy and the more balanced performance across both classes, despite training on only 1,550 reviews (a relatively small dataset for sentiment work).

## Sanity-Checked on New Text
Ran the model against four hand-written reviews it had never seen — clearly positive and clearly negative examples were classified correctly and confidently.

## Business Insights
- The model handles clearly positive/negative sentiment reliably on unseen text
- **Limitation:** since the model is strictly binary, mixed or lukewarm reviews (e.g. "decent but forgettable") get forced into the negative class. A production system would benefit from a neutral class or a confidence-based threshold to flag ambiguous reviews for manual review instead of forcing a binary call
- **Practical use case:** automatically surfacing negative reviews lets a studio or platform triage which reviews to read first, instead of manually scanning thousands

## Tech Stack
Python, pandas, scikit-learn (TF-IDF, Logistic Regression, Multinomial Naive Bayes), re (text cleaning)

## Folder Structure
```
├── SentimentAnalysis_PanchamSharma.ipynb
├── data/
│   └── moviereviews.tsv
└── README.md
```

## How to Run
```bash
pip install pandas scikit-learn jupyter
jupyter notebook SentimentAnalysis_PanchamSharma.ipynb
```
Run all cells top to bottom (Kernel → Restart & Run All recommended for a clean state).

## Limitations
- Binary classification only — no neutral/mixed sentiment class
- TF-IDF capped at 5,000 features; doesn't capture word order or context the way embeddings or transformer models would
- Relatively small training set (1,550 reviews) compared to typical sentiment corpora
- Trained on movie reviews specifically — performance may not generalize to shorter or more informal text (e.g. tweets, product reviews) without retraining
