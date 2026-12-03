# Netflix Review Rating Prediction

An NLP coursework project that predicts a review's rating from 1 to 5 using its text. The original experiments compare Word2Vec, FastText, and TF-IDF features with SimpleRNN, LSTM, and GRU classifiers. A separate baseline script evaluates TF-IDF and logistic regression against a majority-class predictor.

## Original experiments

The [feature comparison notebook](notebooks/phase1_feature_comparison.ipynb) documents text cleaning, tokenization, feature extraction, and model training. The [balanced experiments notebook](notebooks/phase1_balanced_experiments.ipynb) explores a more evenly distributed set of ratings. The [Word2Vec preparation notebook](notebooks/word2vec_preparation.ipynb) contains the original embedding preparation code.

These are test accuracies recorded in the original feature comparison notebook.

| Features | SimpleRNN | LSTM | GRU |
| --- | ---: | ---: | ---: |
| Word2Vec | 59.41% | 59.66% | 59.66% |
| FastText | 57.89% | 58.08% | 57.95% |
| TF-IDF | 59.22% | 59.24% | 59.16% |

The recurrent models receive one feature vector per review as a single time step. Some original experiments fit feature transformations before the data split, so their saved scores should be read as exploratory. The archived report also describes a separate named entity recognition (NER) phase. Its roughly 98% validation accuracy refers to a heavily padded NER run that the report judged unreliable for predicting entity labels.

## Run the baseline

Use Python 3.9 or later and a local CSV with `content` and `score` columns. The reviewed course export, `netflix_reviews01.csv`, contains 113,056 labeled rows. Obtain the data through your course or another authorized source.

```bash
python -m pip install -r requirements.txt
python train_baseline.py /path/to/netflix_reviews01.csv
```

The script normalizes case and whitespace, collapses duplicate texts, and discards texts with conflicting ratings. It uses a stratified 80/20 split with seed 42, fits TF-IDF on training data, and prints test accuracy, macro F1, and per-rating metrics. Its results use a separate split and evaluation protocol from the original notebooks.

The reference run used 111,642 unique reviews, including 22,329 test reviews.

| Baseline | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Majority class | 39.48% | 11.32% |
| TF-IDF + logistic regression | 65.46% | 44.29% |

Two-star reviews were the hardest class for logistic regression, with 5% recall, compared with 93% for one-star reviews and 82% for five-star reviews.

The notebooks preserve the original source cells. They reference intermediate CSVs and model artifacts from the course workflow and have not been rerun end to end. The raw review text, generated vectors, and model weights are excluded from this update.

## What limited the rating predictions

- **Imbalanced ratings.** In the raw CSV, 44,338 reviews had one star and 32,173 had five stars. Together they made up 67.7% of the data. Two-star reviews were the smallest class at 10,760 rows (9.5%). One original Word2Vec run recorded 59.56% test accuracy and 0.35 macro F1. Its confusion matrix shows that the model predicted zero two-star ratings and classified 489 of the 577 actual two-star reviews as one star.
- **Conflicting labels.** After normalizing case and whitespace, 93 distinct review texts appeared with more than one rating. The baseline excludes these texts. The audit also found 18 blank reviews. These issues are measurable, but the conflicting texts alone account for too small a share to explain the overall performance gap.
- **Limited generalization.** In one original TF-IDF experiment, training accuracy reached 86.57% while validation accuracy was 53.76% at the same epoch. The balanced runs recovered some performance on middle ratings, but still produced roughly 0.38–0.42 test macro F1 on their own split. The evidence points to both data imbalance and limitations in the original models and their review-level features.

Macro F1 averages the five per-rating F1 scores equally. The confusion matrix shows which ratings the model mixes up. Together they show how correct predictions on common ratings can mask weak performance on middle ratings.

A follow-up check changed only the logistic regression class weights, using the same TF-IDF features and test split. Balanced weights raised two-star recall from 4.6% to 29.3% and macro F1 from 0.443 to 0.482, while overall accuracy fell from 65.46% to 58.46%. This shows the trade-off directly. Giving more weight to underrepresented ratings improved performance across classes even though it yielded fewer correct predictions overall.
