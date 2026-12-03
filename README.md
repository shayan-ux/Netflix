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

The recurrent models receive one feature vector per review as a single time step. Some original experiments fit feature transformations before the data split, so their saved scores should be read as exploratory. The balanced runs use a different class distribution, which limits direct comparison. The course brief also describes named entity recognition, while the implementation available here covers rating classification.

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
