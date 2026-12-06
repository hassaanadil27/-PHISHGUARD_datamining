# PhishGuard — a URL-only phishing detector

**Course:** DS-311 Data Mining · **Group:** 4  
**Programme:** BS Artificial Intelligence, Semester 5  
**Team:** Ayesha Alam · Sara Ilyas · Muhammad Hassaan Adil  
**Repository:** https://github.com/ayeshaalamexe/ds311-phishguard

PhishGuard is a reproducible machine-learning study of phishing-URL detection
on the **PhiUSIIL Phishing URL Dataset** (UCI Machine Learning Repository, ID
967). It contains a real training/evaluation pipeline, three research-question
experiments, a domain-disjoint generalisation study, a K-means clustering
study, a complete test suite, and a dark-teal, turquoise-accented Streamlit
threat-intelligence application.

The deployed detector is **URL-text-only**. It never opens, requests, resolves
or scrapes a submitted URL, and it never renders a user-supplied URL as a
clickable link.

> **Headline result.** The deployed robust URL-text ensemble reaches
> **ROC-AUC 0.9987**, **PR-AUC 0.9987**, **phishing recall 0.9951** and
> **precision 0.9967** on the untouched test partition at a validation-tuned
> threshold of 0.09. On a benign deep-link stress test its false-positive rate
> is **0.00035**, versus **1.000** for a standard model trained without
> deep-link augmentation. The difference is the central finding of the project:
> the benchmark rewards a shortcut, and a deployment-quality detector should
> not inherit it.

---

## Table of contents

1. [Overview](#1-overview)
2. [Problem statement](#2-problem-statement)
3. [Dataset](#3-dataset)
4. [Repository layout](#4-repository-layout)
5. [Quick start](#5-quick-start)
6. [Pipeline and reproducibility](#6-pipeline-and-reproducibility)
7. [Data cleaning and quality](#7-data-cleaning-and-quality)
8. [Train / validation / test split](#8-train--validation--test-split)
9. [Exploratory data analysis](#9-exploratory-data-analysis)
10. [Features](#10-features)
11. [The dataset shortcut and the robust fix](#11-the-dataset-shortcut-and-the-robust-fix)
12. [Model comparison and tuning](#12-model-comparison-and-tuning)
13. [Final model and test results](#13-final-model-and-test-results)
14. [Robust versus standard model](#14-robust-versus-standard-model)
15. [RQ1 — feature efficiency](#15-rq1--feature-efficiency)
16. [RQ2 — URL-only versus page-content](#16-rq2--url-only-versus-page-content)
17. [RQ3 — adversarial robustness](#17-rq3--adversarial-robustness)
18. [Domain-disjoint generalisation](#18-domain-disjoint-generalisation)
19. [Clustering](#19-clustering)
20. [Streamlit application](#20-streamlit-application)
21. [Explainability](#21-explainability)
22. [Testing](#22-testing)
23. [Artifacts](#23-artifacts)
24. [Notebooks](#24-notebooks)
25. [Team contributions](#25-team-contributions)
26. [Limitations](#26-limitations)
27. [Future work](#27-future-work)
28. [References](#28-references)

---

## 1. Overview

Phishing lures a victim to a look-alike site to steal credentials, card data or
money. The URL is one of the few signals available *before* the dangerous act
of opening the page. PhishGuard studies how far URL-only signals can go, how
many features are needed, and how the detector behaves when the URL or the
evaluation distribution changes.

The project follows the full data-mining lifecycle:

```
raw CSV → quality audit → documented cleaning → stratified split
        → 45 URL features + char TF-IDF → feature ranking
        → model zoo and 5-fold CV → tuning → RQ1–RQ3
        → robust augmentation → calibration → frozen final model
        → clustering → domain-disjoint study → Streamlit app
```

Every number in this README is produced by the code in `src/` and `scripts/`
and stored under `results/`. Nothing is hard-coded into a figure or a metric.

---

## 2. Problem statement

Given a URL string \(u\), estimate the probability that \(u\) is phishing. The
decision is asymmetric: a missed phishing URL can lead to credential theft,
while a false alarm inconveniences a legitimate user and erodes trust.

Three constraints shape the design:

1. **No page visit.** The deployed model must not contact the server. Only the
   URL string is available.
2. **No leakage.** Post-visit/page-content features and preprocessing statistics
   must not enter the model. The test partition is used once.
3. **Adversarial pressure.** An attacker can keep the destination but edit the
   URL. Robustness must be measured, not assumed.

The research questions are:

- **RQ1:** How few features are needed to detect phishing well, and which
  features matter most?
- **RQ2:** Can a URL-only model match a model that also uses page-content
  features?
- **RQ3:** How robust is PhishGuard against semantics-preserving URL edits?

---

## 3. Dataset

| Property | Value |
|---|---|
| Name | PhiUSIIL Phishing URL Dataset |
| Source | UCI Machine Learning Repository, dataset ID 967 |
| Licence | CC BY 4.0 |
| Original records | 235,795 |
| Original columns | 54 features + target + identifiers |
| Cleaned records | **235,370** |
| Legitimate (`label = 1`) | **134,850** |
| Phishing (`label = 0`) | **100,520** |
| Phishing share | 42.71% |
| Raw file | `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` |
| Cleaned file | `data/processed/phiusil_clean.parquet` |

The original target is preserved untouched: **1 = legitimate, 0 = phishing**.
The pipeline adds `is_phishing = 1 − label`, so a positive model output always
means *phishing*. This removes ambiguity from precision, recall and the
confusion matrix.

The source mixes three feature families:

- URL-string features (length, digits, special characters, sub-domains, TLD …)
- page-content features collected after rendering (line count, images, forms,
  redirects, pop-ups …)
- shortcut-suspect features (`URLSimilarityIndex`, `IsHTTPS`, `LineOfCode`,
  `NoOfImage`)

A per-column dictionary is stored in `data_dictionary.csv` and
`data/processed/data_dictionary.csv`.

---

## 4. Repository layout

```
ds311-phishguard/
├── app/
│   ├── streamlit_app.py       # twelve-page threat-intelligence product
│   ├── predictor.py           # bundle loading, scoring, risk bands
│   ├── url_features.py        # app-facing wrapper over the root extractor
│   ├── explanations.py        # human-readable reasons with feature values
│   ├── theme.py               # dark-teal palette, cards, tables, responsive CSS
│   └── utils.py               # cached loaders, escaping, history, cards, charts
├── src/
│   ├── config.py              # paths, seed, feature groups, targets
│   ├── data_loader.py         # frozen-split loading and integrity checks
│   ├── preprocessing.py       # cleaning, target derivation, split builder
│   ├── feature_engineering.py # numeric matrices + char TF-IDF pipeline
│   ├── feature_selection.py   # MI / χ² / random-forest ranking
│   ├── train.py               # model zoo, CV, timing
│   ├── evaluate.py            # metrics, F2 threshold, ROC/PR/calibration plots
│   ├── adversarial.py         # 15 semantics-preserving transformations
│   ├── clustering.py          # clipped K-means + PCA + profiles
│   ├── robust_model.py        # benign deep-link augmentation + bundle training
│   ├── final_pipeline.py      # end-to-end experiment orchestrator
│   └── plots.py               # labelled EDA / result figures
├── scripts/
│   └── run_pipeline.py        # CLI entry point
├── notebooks/
│   ├── ayesha.ipynb                 # Ayesha's complete data work
│   ├── sara_mining_work.ipynb       # Ayesha's data work + Sara's mining work
│   └── product.ipynb                # Ayesha + Sara + Hassaan, in order
├── notebooks_backup/                # all original notebooks, preserved unchanged
│   ├── 01_data_cleaning_eda.ipynb … 08_clustering.ipynb
│   ├── 02_data_lead.ipynb, 03_mining_lead.ipynb, product_lead.ipynb
│   ├── ayesha_data_lead.ipynb, sara_mining_lead.ipynb, hassaan_product_lead.ipynb
│   └── build_notebooks.py           # how the three presentation notebooks were assembled
├── models/
│   ├── phishguard_bundle.joblib      # deployed robust ensemble
│   ├── threshold.json                # threshold 0.09 + calibration metadata
│   ├── model_metadata.json           # features, test metrics, safety flags
│   ├── standard_bundle.joblib
│   ├── threshold_standard.json
│   └── legacy copies (*_legacy.*)
├── data/
│   ├── raw/                          # original UCI CSV (never modified)
│   ├── processed/                    # cleaned parquet + dictionary
│   └── splits/                       # frozen parquet + index maps
├── results/
│   ├── figures/                      # EDA, model, RQ, clustering figures
│   ├── tables/                       # comparison, RQ, ablation, cluster tables
│   ├── metrics/                      # final, standard, stress, quality JSON
│   ├── research_questions/           # generated RQ answers
│   ├── app/                          # real held-out activity sample for the UI
│   ├── reports/                      # report copy
│   └── legacy_before_robust_fix/     # earlier artifacts, preserved
├── tests/                            # 6 modules, 38 tests
├── report/
│   └── PhishGuard_Report.md          # academic report
├── url_features.py                   # canonical 45-feature extractor
├── run.py                            # launcher: app / test / pipeline
├── requirements.txt
└── README.md
```

Earlier results produced before the robust fix are preserved under
`results/legacy_before_robust_fix/` and `models/*_legacy.*`. They are not used by
the app or by the reported results.

---

## 5. Quick start

### 5.1 Install

```bash
git clone https://github.com/ayeshaalamexe/ds311-phishguard.git
cd ds311-phishguard
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

The reported environment is Python 3.14.4 with the pinned versions in
`requirements.txt` (scikit-learn 1.8.0, pandas 3.0.2, numpy 2.4.4, streamlit
1.57.0, xgboost 3.4.0). The bundle records the scikit-learn version used to
train it.

### 5.2 Launch the app

```bash
python run.py app
# open http://localhost:8501
```

Or directly:

```bash
streamlit run app/streamlit_app.py
```

### 5.3 Run the tests

```bash
python run.py test
# 38 passed
```

### 5.4 Re-run the experiments

```bash
python run.py pipeline                 # complete run, ~10 minutes
python run.py pipeline --skip-cv       # skip CV/tuning, faster
python run.py pipeline --skip-domain-grouped
```

The full run regenerates every table, metric, figure and the deployed bundle
from the frozen splits.

---

## 6. Pipeline and reproducibility

`scripts/run_pipeline.py` orchestrates ten stages:

| Stage | What it does | Main output |
|---|---|---|
| 1 | Validate splits, audit data quality, run EDA and hypothesis tests | `results/metrics/data_quality.json`, EDA figures |
| 2 | Rank 45 URL features with MI, χ² and RF importance on augmented training data | `results/tables/feature_ranking.csv` |
| 3 | RQ1 feature-count experiment | `results/tables/rq1_feature_count.csv` |
| 4 | 5-fold CV model comparison on 30,000 training rows | `results/tables/model_comparison.csv` |
| 5 | Randomised hyperparameter search | `results/metrics/tuning_summary.json` |
| 6 | Character TF-IDF and combined text models | `results/tables/text_model_comparison.csv` |
| 7 | Final standard + robust models, calibration, F2 thresholds, stress tests | `models/phishguard_bundle.joblib` |
| 8 | RQ2 URL-only vs page-content vs leakage-controlled | `results/tables/rq2_model_comparison.csv` |
| 9 | RQ3 adversarial robustness | `results/tables/rq3_adversarial_robustness.csv` |
| 10 | K-means clustering and domain-disjoint generalisation | `results/tables/cluster_profiles.csv`, `domain_grouped_comparison.csv` |

**Reproducibility controls**

- Fixed seed `42` in `src/config.py`.
- Frozen Parquet partitions; all experiments read the same files.
- Preprocessing, feature ranking, scaling and TF-IDF fitted on training data
  only.
- Validation used for calibration and threshold selection; test evaluated once.
- The deployed bundle is trained on the training partition only. Benign
  deep-link augmentation never touches validation or test rows.
- The full pipeline completed in **573.5 s** on the reporting machine.

---

## 7. Data cleaning and quality

The policy is implemented in `src/preprocessing.py`:

1. Derive `is_phishing = 1 − label`; never overwrite `label`.
2. Remove URLs carrying conflicting labels (a URL cannot be both classes).
3. Remove exact duplicate URLs, keeping the first occurrence.
4. Check missing and infinite values.
5. Clean before splitting.

Measured audit (`results/metrics/data_quality.json`):

| Check | Raw CSV | Cleaned dataset |
|---|---:|---:|
| Rows | 235,795 | 235,370 |
| Columns | 56 | 58 |
| Missing values | 0 | 0 |
| Duplicate URL rows | 425 | 0 |
| Conflicting-label URLs | 0 | 0 |
| Infinite values | — | 0 |
| Legitimate | 134,850 | 134,850 |
| Phishing | 100,945 | 100,520 |
| Phishing share | 42.81% | 42.71% |

The 425 removed rows are exact duplicate URLs and all carry the phishing
label; no legitimate records were lost. The original file is never modified.

---

## 8. Train / validation / test split

| Partition | Rows | Phishing | Legitimate | Phishing % |
|---|---:|---:|---:|---:|
| Train | 164,759 | 70,364 | 94,395 | 42.7072% |
| Validation | 35,305 | 15,078 | 20,227 | 42.7078% |
| Test | 35,306 | 15,078 | 20,228 | 42.7066% |
| **Total** | **235,370** | **100,520** | **134,850** | **42.71%** |

- **Method:** stratified 70/15/15 on `is_phishing`, seed 42.
- **No URL overlap** between partitions.
- **No duplicate URLs** inside a partition.
- Maximum phishing-rate gap: **0.0012 percentage points**.
- **2,364 registered domains** are shared between train and test. URL-level
  disjointness is guaranteed; domain-level novelty is not. This limitation is
  measured separately with a domain-disjoint split (§18).
- Frozen files: `data/splits/{train,val,test}.parquet`; indices in
  `data/splits/split_indices.csv`; group map in
  `data/splits/group_split_indices.csv`.

---

## 9. Exploratory data analysis

Figures are in `results/figures/`; every plot has a title, axis labels and a
legend where applicable.

| Figure | Purpose |
|---|---|
| `class_distribution.png` | Class counts |
| `url_length_by_class.png`, `url_length_box.png` | URL length by class |
| `feature_distributions.png` | Core feature distributions |
| `feature_correlation.png` | Correlation among high-variance features |
| `https_by_class.png` | HTTPS share by class |
| `special_char_rates.png` | Special-character rates |
| `missing_values.png`, `duplicate_analysis.png` | Quality checks |
| `feature_importance.png`, `feature_ranking_methods.png` | Ranking evidence |

The strongest EDA finding is the shape of the legitimate class:

| Characteristic | Legitimate | Phishing |
|---|---:|---:|
| Share with a path | **0.000** | 0.271 |
| Share HTTPS | **1.000** | 0.486 |
| Share with `www` | **1.000** | 0.416 |
| Share with an IP host | 0.000 | 0.006 |
| Mean URL length | 27.24 | 46.32 |
| Mean suspicious words | 0.009 | 0.127 |

Every legitimate URL in the training partition is HTTPS and contains `www`;
none has a non-empty path. This is not a realistic sample of the web. It is the
shortcut that motivates the robust model.

### 9.1 Statistical hypothesis tests

Mann–Whitney U tests (two-sided, asymptotic) on the training partition;
effect size is Cliff's δ. A chi-square test checks HTTPS versus class.

| Feature | Median phishing | Median legit | Cliff's δ | Effect |
|---|---:|---:|---:|---|
| `URLLength` | 34 | 26 | 0.463 | medium |
| `DomainLength` | 22 | 19 | 0.249 | small |
| `path_length` | 1 | 0 | 0.596 | large |
| `num_digits` | 0 | 0 | 0.458 | medium |
| `num_slashes` | 3 | 2 | 0.596 | large |
| `num_subdomains` | 1 | 1 | −0.038 | negligible |
| `num_suspicious_words` | 0 | 0 | 0.084 | negligible |
| `entropy` | 4.059 | 3.867 | 0.417 | medium |
| `special_ratio` | 0.192 | 0.192 | −0.083 | negligible |
| `host_entropy` | 3.625 | 3.425 | 0.329 | small |
| `num_hyphens_in_host` | 0 | 0 | 0.246 | small |
| `digit_ratio` | 0 | 0 | 0.454 | medium |

All p-values are below 1e-67 except for `num_subdomains` (8.8e-68) and
`special_ratio` (8.5e-184); at this sample size, significance is not the same
as practical importance. Three features have negligible effect sizes. HTTPS is
strongly associated with class (χ² = 62,232.5, df = 1, p ≈ 0, Cramér's
V = 0.615), which is exactly the shortcut quantified in §11.

Tables: `results/tables/statistical_tests.csv` and
`results/metrics/statistical_tests.json`.

---

## 10. Features

### 10.1 Handcrafted URL features (45)

The canonical extractor is `url_features.py`. It parses the URL as a string,
never performs DNS or HTTP, and returns:

```
url_length, domain_length, is_ip, tld_length, num_subdomains,
num_dots_in_host, num_hyphens_in_host, num_digits_in_host,
longest_host_label, num_letters, letter_ratio, num_digits,
digit_ratio, num_equals, num_qmark, num_ampersand, num_at,
num_other_special, special_ratio, num_slashes, path_length,
query_length, has_query, num_percent, has_obfuscation, is_https,
has_www, has_port, entropy, longest_digit_run,
num_suspicious_words, is_shortener, common_tld, has_path,
has_trailing_slash, num_hash, num_underscore, host_entropy,
num_hyphens, brand_in_subdomain_or_path, has_punycode,
path_depth, query_params, num_tokens, longest_token_length
```

The app recomputes the same 45 features from the submitted string, so it does
not depend on stored dataset columns or a page visit.

### 10.2 Character n-gram TF-IDF

The deployed bundle also uses a character-level text model:

| Parameter | Value |
|---|---|
| Analyzer | character |
| n-gram range | (3, 5) |
| Max features | 120,000 |
| `min_df` | 3 |
| Sublinear TF | yes |
| Classifier | Logistic Regression, C = 3.0, liblinear |
| Training sample | 80,000 stratified augmented rows |

TF-IDF is fitted on training URLs only. The bundle averages the feature
model's probability and the text model's probability before calibration.

### 10.3 Feature ranking

Ranking uses mutual information, chi-square and random-forest importance on
80,000 stratified training rows (after benign augmentation). Features are
ordered by average rank.

| Rank | Feature | Mutual info | χ² | RF importance |
|---:|---|---:|---:|---:|
| 1 | `num_digits` | 0.1049 | 154,378.08 | 0.0300 |
| 2 | `num_digits_in_host` | 0.0915 | 110,876.99 | 0.0306 |
| 3 | `has_www` | 0.2340 | 4,863.72 | 0.2219 |
| 4 | `path_length` | 0.0951 | 24,810.80 | 0.0338 |
| 5 | `is_https` | 0.2041 | 3,794.21 | 0.3206 |
| 6 | `domain_length` | 0.0750 | 21,337.61 | 0.0364 |
| 7 | `longest_digit_run` | 0.0916 | 34,751.78 | 0.0177 |
| 8 | `longest_token_length` | 0.0738 | 81,094.35 | 0.0212 |
| 9 | `digit_ratio` | 0.1085 | 1,651.59 | 0.0288 |
| 10 | `url_length` | 0.0552 | 109,092.28 | 0.0151 |

Full table: `results/tables/feature_ranking.csv`; figure:
`results/figures/feature_ranking_methods.png`.

The ranking is itself evidence of the shortcut: `has_www`, `is_https` and
`path_length` are among the strongest signals. Features such as `has_port`,
`is_ip`, `has_punycode` and `has_query` are rare in this benchmark and rank
low, even though they are meaningful security signals in general.

---

## 11. The dataset shortcut and the robust fix

A standard model trained on the raw split looks excellent on the test set but
learns the wrong rule:

> “A path, a query or a non-HTTPS scheme means phishing.”

This fails on ordinary deep links. For example, `https://www.paypal.com/` is a
legitimate home-page spelling, but a standard model sees a trailing slash as a
path signal and can flag it.

### 11.1 Benign deep-link augmentation

`src/robust_model.py` augments **legitimate training URLs only**:

- every legitimate URL receives a forced trailing-slash variant;
- a second variant appends a harmless path/query chosen deterministically from
  a fixed list (`/about`, `/account/settings`, `/search?q=shoes`, …);
- the label stays legitimate, because appending a harmless path to a
  legitimate registered domain does not make it phishing;
- phishing URLs are not rewritten.

Training then uses 353,549 rows: 164,759 original + 188,790 augmented
legitimate rows. Validation and test are **never** augmented when metrics are
reported.

### 11.2 Why this is not cheating

The augmentation changes only the training distribution. It does not add
labels, does not inspect the test set, and does not use network access. It
encodes a domain fact: benign sites have deep links. The cost is visible on the
standard benchmark: the robust model gives up a small amount of in-distribution
accuracy to avoid a catastrophic false-positive behaviour on benign deep links.
Both models are reported, so the trade-off is auditable.

### 11.3 Measured effect

| Stress test on held-out test rows | Standard model | Robust deployed model |
|---|---:|---:|
| Original legitimate FPR | 0.00069 | 0.00247 |
| **Benign deep-link FPR** | **1.00000** | **0.000346** |
| Original phishing recall | 0.99708 | 0.99509 |
| Phishing host-only recall | 0.98620 | 0.98587 |

The standard model flags **every** benign deep link in the 5,000-row sample.
The robust model flags **7 of 20,228** benign deep links. That is the
difference between a benchmark score and a deployable detector.

The robust model still pays for the fix with slightly more false alarms on the
original distribution and a slightly lower in-distribution recall. The app
states this trade-off rather than hiding it.

---

## 12. Model comparison and tuning

All numeric models use a scikit-learn `Pipeline`; scaling is fitted inside each
training fold. The comparison protocol is **stratified 5-fold CV on a 30,000-row
training sample** (SVM uses 15,000 rows for cost). It is a comparison protocol,
not the final fit.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| Linear SVM | **0.99934** | **0.99937** | 0.99984 | 0.99454 | 0.99718 | 0.31 |
| Logistic Regression | 0.99874 | 0.99898 | 0.99977 | 0.99391 | 0.99683 | 0.87 |
| Random Forest | 0.99872 | 0.99899 | 0.99890 | 0.99563 | 0.99726 | 3.36 |
| Gradient Boosting | 0.99867 | 0.99885 | 0.99883 | 0.99555 | 0.99719 | 13.60 |
| XGBoost | 0.99863 | 0.99891 | 0.99945 | 0.99563 | 0.99754 | 4.39 |
| HistGradientBoosting | 0.99851 | 0.99884 | 0.99937 | 0.99547 | 0.99742 | 3.47 |
| Gaussian Naive Bayes | 0.99785 | 0.99722 | 0.99812 | 0.99446 | 0.99629 | 0.09 |
| Decision Tree | 0.99775 | 0.99789 | 0.99922 | 0.99540 | 0.99730 | 0.15 |

Table: `results/tables/model_comparison.csv`; figure:
`results/figures/model_comparison.png`.

The differences are small because the benchmark is highly separable. The
deployed choice is not the CV winner: it is the **robust feature + text
ensemble**, selected for its benign deep-link behaviour, calibration and
explainability. Accuracy alone is not the selection rule.

### 12.1 Text models

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Char TF-IDF (3, 5) + logistic regression | 0.99798 | 0.99839 | 0.99211 | 0.99707 | 0.99458 |
| Char TF-IDF (3, 5) + linear SVM | 0.99819 | 0.99859 | 0.99350 | 0.99707 | 0.99528 |
| 45 features + char TF-IDF + logistic regression | **0.99852** | **0.99877** | 0.99231 | 0.99713 | 0.99472 |

Table: `results/tables/text_model_comparison.csv`. The deployed ensemble is a
later, augmented and calibrated model, so these comparison numbers are not the
final test numbers.

### 12.2 Hyperparameter tuning

A randomised search over 12 configurations on a 25,000-row sample selected:

```json
{
  "learning_rate": 0.06,
  "l2_regularization": 0.0,
  "max_iter": 180,
  "max_leaf_nodes": 31,
  "min_samples_leaf": 10
}
```

Best CV ROC-AUC: **0.99856**. Source:
`results/metrics/tuning_summary.json`. The final deployed model uses a fixed,
slightly larger configuration (320 iterations, learning rate 0.08) trained on
the full augmented training set, not the tuning sample.

---

## 13. Final model and test results

### 13.1 Selection

- **Model:** robust URL-text ensemble.
  - HistGradientBoosting on 45 URL features.
  - Character TF-IDF (3, 5) + logistic regression (C = 3.0).
  - Mean of the two probabilities.
  - Isotonic calibration fitted on the validation partition.
- **Threshold:** **0.09**, chosen on validation by maximising **F2**
  (recall-weighted, because missed phishing is the costlier error).
- **Artifacts:** `models/phishguard_bundle.joblib`, `models/threshold.json`,
  `models/model_metadata.json`.

### 13.2 Validation at threshold 0.09

| Metric | Value |
|---|---:|
| ROC-AUC | 0.998647 |
| PR-AUC | 0.998768 |
| Precision | 0.997206 |
| Recall | 0.994296 |
| F1 | 0.995749 |
| Accuracy | 0.996374 |
| Brier score | 0.002821 |
| TN / FP / FN / TP | 20,185 / 42 / 86 / 14,992 |

### 13.3 Held-out test at threshold 0.09 (evaluated once)

| Metric | Value |
|---|---:|
| **ROC-AUC** | **0.998684** |
| **PR-AUC** | **0.998710** |
| **Precision** | **0.996679** |
| **Recall** | **0.995092** |
| **F1** | **0.995885** |
| Accuracy | 0.996488 |
| Brier score | 0.002508 |
| TN / FP / FN / TP | 20,178 / 50 / 74 / 15,004 |
| False-positive rate | 0.002472 |
| False-negative rate | 0.004908 |
| Missed phishing / 1,000 | **4.908** |
| False alarms / 1,000 | **2.472** |

Source: `results/metrics/final_test_metrics.json`. Figures:
`results/figures/final_confusion_roc.png`,
`results/figures/final_precision_recall.png`,
`results/figures/calibration_validation.png`,
`results/figures/calibration_test.png`.

> These scores are strong because PhiUSIIL is highly separable on URL shape.
> They are not an estimate of field accuracy. The deep-link stress test and
> domain-disjoint study are the more honest generalisation checks.

---

## 14. Robust versus standard model

Both models use the same 45 features, TF-IDF configuration, calibration and
selection logic. The only difference is benign deep-link augmentation during
training.

| Metric (test) | Standard (no augmentation) | Robust (deployed) |
|---|---:|---:|
| ROC-AUC | **0.999316** | 0.998684 |
| PR-AUC | **0.999254** | 0.998710 |
| Precision | **0.999070** | 0.996679 |
| Recall | **0.997082** | 0.995092 |
| F1 | **0.998075** | 0.995885 |
| Threshold | 0.07 | 0.09 |
| FP / FN | 14 / 44 | 50 / 74 |
| Benign deep-link FPR | **1.000** | **0.000346** |

The standard model is better on the in-distribution test set by about 0.2
percentage points of recall and 0.0006 ROC-AUC. The robust model reduces
the benign deep-link false-positive rate by roughly **2,890×**. For a
deployment, avoiding a false alarm on every ordinary deep link is worth more
than a tiny benchmark gain.

The standard bundle is kept at
`models/standard_bundle.joblib` with
`models/threshold_standard.json` for audit and comparison. It is never loaded
by the app.

---

## 15. RQ1 — feature efficiency

**Question:** *How few features are needed to detect phishing well, and which
ones matter most?*

**Design:** rank features on training data, then train the same
HistGradientBoosting model on 80,000 stratified training rows for each feature
count. Evaluate on validation, tune the threshold on validation, and also
report the benign deep-link stress false-positive rate.

| Features (k) | ROC-AUC | PR-AUC | Recall @ 0.5 | Precision @ 0.5 | F1 @ 0.5 | Tuned recall | Deep-link FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.99271 | 0.99435 | 0.98793 | 1.00000 | 0.99393 | 0.98839 | 0.00000 |
| 10 | 0.99570 | 0.99684 | 0.98892 | 0.99960 | 0.99423 | 0.98926 | 0.00000 |
| 15 | 0.99679 | 0.99757 | 0.98992 | 0.99967 | 0.99477 | 0.99058 | 0.00025 |
| 20 | 0.99668 | 0.99753 | 0.98959 | 0.99960 | 0.99457 | 0.99071 | 0.00025 |
| 30 | 0.99697 | 0.99768 | 0.98992 | 0.99920 | 0.99454 | 0.99052 | 0.00020 |
| **45** | **0.99779** | **0.99818** | **0.98979** | **0.99953** | **0.99464** | **0.99118** | **0.00035** |

Table: `results/tables/rq1_feature_count.csv`; figure:
`results/figures/rq1_feature_count.png`.

**Answer.** Five features already reach ROC-AUC 0.9927, but they are not
enough for a robust deployment. Fifteen features come within **0.001** AUC of
the full 45-feature model (0.99679 vs 0.99779). The top five are
`num_digits`, `num_digits_in_host`, `has_www`, `path_length`, `is_https`.
The next five add `domain_length`, `longest_digit_run`,
`longest_token_length`, `digit_ratio`, `url_length`.

**Caveat.** This is a benchmark-specific statement. The compact subset is
dominated by the same shape signals that encode the dataset shortcut. A
10-feature model is cheap and accurate here, but the deployed model keeps all
45 features and adds augmentation because feature count is not the only
deployment concern.

---

## 16. RQ2 — URL-only versus page-content

**Question:** *Can a URL-only model match a model that also uses page-content
features?*

**Design:** identical HistGradientBoosting training on the same frozen
partitions. Thresholds are tuned on validation by F2; evaluation is on the
untouched test set.

| Model | Features | Val PR-AUC | Test ROC-AUC | Test PR-AUC | Precision | Recall | F1 | Missed / 1k | False alarms / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A. URL-only numeric (45) | 45 | 0.99872 | 0.998954 | 0.999184 | 0.999401 | 0.996352 | 0.997874 | 3.648 | 0.445 |
| B. Page-content + URL (full) | 50 | 1.00000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 1.000000 | 0.000 | 0.000 |
| C. Leakage-controlled | 46 | 0.99999 | 0.999980 | 0.999978 | 0.998476 | 0.999138 | 0.998807 | 0.862 | 1.137 |
| D. Standard URL-text ensemble | 45 | 0.99903 | 0.999316 | 0.999254 | 0.999070 | 0.997082 | 0.998075 | 2.918 | 0.692 |
| **E. Robust URL-text ensemble (deployed)** | **45** | **0.99877** | **0.998684** | **0.998710** | **0.996679** | **0.995092** | **0.995885** | **4.908** | **2.472** |

Table: `results/tables/rq2_model_comparison.csv`; figure:
`results/figures/rq2_comparison.png`; generated answer:
`results/research_questions/rq2_url_only_vs_page_content.json`.

**Answer.** A page-content model reaches a perfect test score, but it is **not
deployable before a visit**: it consumes post-render signals such as line
count, images, forms and redirects. The URL-only numeric model is slightly
weaker (recall 0.99635, 3.65 missed per 1,000). The deployed robust ensemble
is weaker still on the standard test set (recall 0.99509, 4.91 missed per
1,000) because it deliberately trades in-distribution fit for benign deep-link
robustness.

**Quantified difference.** B is ahead of E by 0.49 percentage points of recall
on this benchmark. That gap is bought with information that only exists after
opening the page, which is exactly what a safe pre-visit detector must avoid.
A and D show that a standard URL-only model can look better than the deployed
model; the standard model's deep-link FPR of 1.0 shows why that comparison is
misleading for deployment.

**Leakage-controlled C.** Removing `URLSimilarityIndex`, `IsHTTPS`,
`LineOfCode` and `NoOfImage` leaves performance essentially unchanged
(ROC-AUC 0.99998), confirming that the remaining page-content features are
highly informative. It does **not** make them pre-visit features.

---

## 17. RQ3 — adversarial robustness

**Question:** *How robust is PhishGuard against phishing URLs deliberately
modified to evade detection?*

**Design.** Start from held-out **test** phishing URLs (2,000 sampled) and
legitimate URLs (1,500 sampled). Apply 15 transformations that keep the scheme
and registered domain intact where possible. Score original and modified URLs
with the **same frozen robust bundle** at threshold 0.09. The model is never
retrained on modified URLs, and test labels are never used for tuning.

Transformations are split into two families:

- **Cue-adding:** add sub-domains, hyphens, brand tokens, path/query material,
  suspicious words, prefixes/suffixes, encoding, character substitutions,
  length.
- **Cue-reducing:** force HTTPS, remove `www`, drop path/query, strip suspicious
  words, shorten path.

| Transformation | Family | Applicable to legit? | Original recall | Modified recall | Recall drop | Evasion rate | Legit modified FPR |
|---|---|---:|---:|---:|---:|---:|---:|
| `force_https` | cue-reducing | no | 0.994 | **0.692** | **0.302** | **30.8%** | — |
| `drop_path_query` | cue-reducing | yes | 0.994 | 0.988 | 0.006 | 1.2% | 0.0027 |
| `shorten_path` | cue-reducing | yes | 0.994 | 0.994 | 0.000 | 0.6% | 0.0027 |
| `strip_suspicious_words` | cue-reducing | yes | 0.994 | 0.994 | 0.000 | 0.6% | 0.0027 |
| `remove_www` | cue-reducing | no | 0.994 | 1.000 | −0.006 | 0.0% | — |
| `char_substitution` | cue-adding | yes | 0.994 | 0.9985 | −0.0045 | 0.15% | 0.2153 |
| `add_subdomain` | cue-adding | no | 0.994 | 1.000 | −0.006 | 0.0% | — |
| `add_brand_token` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 1.0000 |
| `add_hyphen_subdomain` | cue-adding | no | 0.994 | 1.000 | −0.006 | 0.0% | — |
| `add_prefix_suffix` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 1.0000 |
| `add_suspicious_words` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 1.0000 |
| `url_encode` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 1.0000 |
| `add_query` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 0.9667 |
| `modify_path` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 0.9993 |
| `increase_length` | cue-adding | yes | 0.994 | 1.000 | −0.006 | 0.0% | 1.0000 |

Tables: `results/tables/rq3_adversarial_robustness.csv`,
`results/tables/rq3_adversarial_examples.csv`; figure:
`results/figures/rq3_adversarial.png`; generated answer:
`results/research_questions/rq3_adversarial_robustness.json`.

**Answer.** PhishGuard is robust to cue-adding edits on phishing URLs: mean
recall across the 10 cue-adding transformations is **0.9999**. It remains
vulnerable to the cue-reducing `force_https` edit: recall falls to **0.692**,
a **30.8%** evasion rate. This is the HTTPS/template shortcut seen from the
attacker's side. `drop_path_query`, `shorten_path` and
`strip_suspicious_words` cause much smaller drops (at most 1.2% evasion).

A second finding is equally important: cue-adding edits push **legitimate**
URLs over the line. For `add_brand_token`, `add_prefix_suffix`,
`add_suspicious_words`, `url_encode`, `modify_path` and `increase_length`,
the modified legitimate FPR is **1.0**. `char_substitution` reaches 0.2153.
The model reacts to “looking like a non-home-page URL”, not to malicious
intent. This is the residual cost of learning URL shape, and the app surfaces
it as a caveat rather than hiding it.

Four transformations (`force_https`, `add_subdomain`,
`add_hyphen_subdomain`, `remove_www`) are marked **not legit-applicable**
because the edited URL may not preserve reachability or the original host.
Their legitimate FPR is therefore blank, and the report does not average it
into a misleading number.

---

## 18. Domain-disjoint generalisation

The main split is URL-disjoint but shares 2,364 registered domains between
train and test. To test domain novelty, a second split groups all rows by
registered domain and assigns whole domains to partitions.

| Property | Value |
|---|---:|
| Train rows | 166,442 |
| Validation rows | 32,169 |
| Test rows | 36,759 |
| Test phishing rate | 44.67% |
| Threshold | 0.05 |
| Test ROC-AUC | **0.998259** |
| Test PR-AUC | **0.998381** |
| Test precision | 0.996827 |
| Test recall | 0.994763 |
| Test F1 | 0.995794 |
| Benign deep-link FPR | 0.0006 |
| Phishing host-only recall | 0.9890 |

Sources: `results/tables/domain_grouped_comparison.csv`,
`results/metrics/domain_grouped_metrics.json`.

**Interpretation.** Performance drops by about **0.0004 ROC-AUC** relative to
the main split, so the model does not depend on memorising exact domains.
However, the domain-grouped split cannot be perfectly stratified: the phishing
rate is 43.17% in train, 38.08% in validation and 44.67% in test. Its absolute
scores are therefore a stress test, not a like-for-like replacement for the
main result. This is stated rather than hidden.

---

## 19. Clustering

**Design.** K-means on 15,000 training phishing URLs using the 45 URL-derived
features. Features are clipped to the 1st–99th percentile before scaling so a
single 4,000-character URL cannot form its own cluster and inflate the
silhouette score. k is chosen by silhouette subject to a minimum 5% cluster
share.

| k | Inertia | Silhouette | Smallest cluster |
|---:|---:|---:|---:|
| **2** | **454,840.0** | **0.5539** | **840** |
| 3 | 384,848.3 | 0.2385 | 484 |
| 4 | 342,033.7 | 0.2396 | 418 |
| 5 | 316,715.5 | 0.1844 | 378 |
| 6 | 297,321.9 | 0.1921 | 324 |

Chosen **k = 2** (silhouette 0.5539; both clusters above 5%). PCA explains
31.96% and 13.27% of variance in the first two components.

| Cluster | Size | Share | Mean URL length | Mean path length | Mean entropy | HTTPS | Suspicious words | Top TLDs |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 14,160 | 94.4% | 38.9 | 6.6 | 4.06 | 47.4% | 0.090 | com, app, co, io, net |
| 1 | 840 | 5.6% | 181.8 | 45.1 | 4.87 | 65.4% | 0.792 | com, top, link, club, io |

Table: `results/tables/cluster_profiles.csv`; figure:
`results/figures/clusters_pca.png`; elbow:
`results/figures/kmeans_elbow.png`.

**Interpretation.** Two exploratory groups emerge: a large group of short,
simple phishing URLs, and a smaller group of long, path-heavy URLs enriched in
`top`, `link` and `club` endings and in lure words. These are **not**
ground-truth phishing categories. They describe URL shape in this dataset,
overlap substantially, and were not validated against real campaign labels.

---

## 20. Streamlit application

**Run:** `python run.py app` → http://localhost:8501

A dark-teal threat-intelligence interface with a fixed grouped sidebar, a
compact top bar, turquoise accents, rounded panels, compact statistic cards,
glowing Plotly charts, a custom SVG risk triangle and a professional detection
table. The palette is defined in `app/theme.py`:

| Token | Value |
|---|---|
| Background | `#062D2B` |
| Sidebar | `#042522` |
| Panels / cards | `#112A29` |
| Primary accent | `#00D9C4` |
| Secondary accent | `#00A98F` |
| Text | `#E5F2F0` |
| Muted text | `#8BA6A1` |

The sidebar is grouped into **Overview**, **Threat Intelligence**,
**Operations** and **Administration**, and every item is a working navigation
button. The Dashboard is the application's only URL submission interface. It
validates the input locally, scores it with the saved calibrated model bundle,
shows the result and URL analysis on the same page, and records successful
scans in a local JSONL history. There is no separate API server: inference is
performed in the Streamlit process, so no CORS or API URL configuration is
needed. Ten pages are implemented:

| Group | Page | Content |
|---|---|---|
| Overview | **Dashboard** | The only URL scanner, live verdict and risk gauge, 45 URL features and explanations, real scan counters, benchmark trends, searchable recent records |
| Overview | **Analytics** | Accuracy/precision/recall/F1, class donut, URL-length histogram, CV model comparison, feature importance |
| Threat Intelligence | **Detected Threats** | Real phishing predictions from the session and held-out sample |
| Threat Intelligence | **Suspicious Domains** | Domain-level aggregation of medium/high-risk records |
| Threat Intelligence | **Detection History** | Session and benchmark history with CSV export and clear |
| Threat Intelligence | **Threat Reports** | RQ3 adversarial table, data-quality counts, report download |
| Operations | **Model Performance** | Confusion matrix, robust-vs-standard table, saved ROC/PR figures, threshold table |
| Operations | **Research Insights** | RQ1–RQ3, clustering and domain-grouped evidence |
| Administration | **Settings** | Session threshold slider, data refresh, history clear, safety rules |
| Administration | **Profile** | Team roles, data → models → product handoff, project facts |

**Real-data policy.** Dashboard scan counters combine persisted live scans with
the deterministic 240-row sample in `results/app/benchmark_activity.csv`;
benchmark rows are labelled **Held-out test sample**, not user traffic. Model
quality cards read `results/metrics/final_test_metrics.json` (35,306 held-out
URLs). The sample generator is `scripts/build_app_activity.py`. No dashboard
number is hard-coded and no prediction is simulated.

**Required behaviours**

| Requirement | Status |
|---|---|
| Grouped sidebar + 10 working pages | yes |
| Single Dashboard URL input + Scan URL button | yes |
| Real-time prediction | yes |
| Phishing and legitimate probabilities | yes |
| Risk classification + threshold display | yes |
| Calibrated probability vs decision margin, clearly distinguished | yes |
| URL feature analysis (45 features) | yes |
| Suspicious-character detection | yes |
| URL-length and HTTPS analysis | yes |
| Domain / sub-domain / IP analysis | yes |
| Explanation of important signals | yes |
| Security recommendations | yes |
| Search across URLs and domains | yes |
| Persisted local analysis history + clear + CSV export | yes |
| Dashboard statistics from real metrics | yes |
| Model performance + confusion matrix | yes |
| Threshold control + data refresh | yes |

**Verdict copy**

- Phishing: **PHISHING DETECTED**, risk score, reasons, and “Do not enter
  credentials or financial information.”
- Legitimate: **LEGITIMATE URL**, risk score, explanation, and a warning that
  the prediction does **not** guarantee the site is safe.

**Safety implementation**

- URLs are parsed as strings only; no `requests`, `urllib.request`, `socket` or
  `webbrowser` in the app or feature code.
- Submitted URLs are rendered with escaped text, never as links.
- All user text inserted into HTML is escaped (`html.escape`).
- Malformed, empty and very long inputs are handled.
- Live history is stored locally as JSONL, capped at 200 entries, and clearable.
- The model is loaded once from disk; the app never trains at startup.
- The app does not display third-party product branding.

**Run and deploy.** Install the pinned runtime dependencies with
`python -m pip install -r requirements.txt`, then run
`python run.py app --port 8501`. For a headless deployment, run
`python run.py app --headless --port 8501` (or set the platform's port in that
command). Keep the `models/`, `results/`, and required `data/` artifacts beside
the application code; the app loads these files by repository-relative paths.
Set `PHISHGUARD_HISTORY_PATH` to a writable persistent file path if deployment
storage should survive restarts; otherwise the default is
`results/app/scan_history.jsonl`. No API keys or secrets are required. The
included `scripts/serve_app.py` launcher disables a Streamlit 1.57/Python 3.14
HTTP gzip edge case and is invoked by `run.py` automatically.

The interface is desktop-first and responsive; panel and sidebar CSS adapts at
1100 px and 760 px. The theme and reusable components live in `app/theme.py`
and `app/utils.py`.

---

## 21. Explainability

Two complementary explanations are shown:

1. **Feature model** — permutation-sampled Shapley values (40 permutations) in
   log-odds units, starting from the median legitimate URL. Positive values
   push towards phishing; negative values push away. This is a sampled
   approximation, not exact SHAP and not causal proof. `shap` is not installed;
   the project uses its own deterministic permutation approximation.
2. **Text model** — TF-IDF character n-grams multiplied by logistic-regression
   coefficients, showing which character patterns pushed the text model towards
   phishing.

The UI labels these as approximate and separates **calibrated probability**
(the model's estimated chance of phishing) from **decision margin** (distance
from the alert threshold), so the margin is not misread as confidence.

---

## 22. Testing

```bash
python run.py test
# 38 passed in 11.09 s
```

| Test module | Coverage |
|---|---|
| `tests/test_data_splitting.py` | Partition sizes, URL overlap, stratification, duplicates, target derivation, split validation |
| `tests/test_preprocessing.py` | Target inversion, duplicate removal, conflicting-label removal, disjointness, quality report |
| `tests/test_url_features.py` | 45 unique features, feature contract, normalisation, host/port parsing, IP detection, batch table, no network imports |
| `tests/test_predictor.py` | Bundle/threshold loading, benign vs phishing scoring, batch prediction, malformed/empty/long inputs, threshold override, risk bands, domain report, recommendations |
| `tests/test_robust_model.py` | Augmentation contract, forced trailing slash, benign labels, no test leakage, deep-link stress |
| `tests/test_app_smoke.py` | Artifacts, imports, no network/link calls in source, Streamlit app startup, verdict rendering, no `href` in rendered markdown |

The Streamlit smoke test uses `streamlit.testing.v1.AppTest`. If the console
cannot print emoji on Windows, set `PYTHONIOENCODING=utf-8`.

---

## 23. Artifacts

### Figures (`results/figures/`)

`class_distribution.png`, `url_length_by_class.png`, `url_length_box.png`,
`feature_distributions.png`, `feature_correlation.png`, `https_by_class.png`,
`special_char_rates.png`, `missing_values.png`, `duplicate_analysis.png`,
`feature_importance.png`, `feature_ranking_methods.png`,
`model_comparison.png`, `rq1_feature_count.png`, `rq2_comparison.png`,
`rq3_adversarial.png`, `clusters_pca.png`, `kmeans_elbow.png`,
`final_confusion_roc.png`, `final_precision_recall.png`,
`calibration_validation.png`, `calibration_test.png`.

`https_ablation.png` and `https_ablation.csv` are retained from the earlier
ablation study; the current RQ2 supersedes them.

### Tables (`results/tables/`)

`split_summary.csv`, `url_feature_summary.csv`,
`url_characteristics_by_class.csv`, `feature_ranking.csv`,
`model_comparison.csv`, `randomized_search.csv`, `rq1_feature_count.csv`,
`rq2_model_comparison.csv`, `text_model_comparison.csv`,
`rq3_adversarial_robustness.csv`, `rq3_adversarial_examples.csv`,
`rq3_adversarial_standard.csv`, `https_ablation.csv`,
`cluster_profiles.csv`, `kmeans_k_choice.csv`, `threshold_table.csv`,
`statistical_tests.csv`, `domain_grouped_comparison.csv`.

### Metrics (`results/metrics/`)

`data_quality.json`, `statistical_tests.json`, `feature_ranking.json`,
`tuning_summary.json`, `final_validation_metrics.json`,
`final_test_metrics.json`, `final_threshold_table.csv`,
`final_shape_stress.json`, `standard_validation_metrics.json`,
`standard_test_metrics.json`, `standard_shape_stress.json`,
`domain_grouped_metrics.json`, `pipeline_summary.json`.

### Research-question answers (`results/research_questions/`)

`rq1_feature_efficiency.json`, `rq2_url_only_vs_page_content.json`,
`rq3_adversarial_robustness.json`, `https_ablation.json`,
`clustering_summary.json`.

### Models (`models/`)

`phishguard_bundle.joblib`, `threshold.json`, `model_metadata.json`,
`feature_config.json`, `url_only_features.json`,
`standard_bundle.joblib`, `threshold_standard.json`, and preserved
`*_legacy.*` files.

### Reports (`results/reports/`)

`PhishGuard_Report.md` — copy of the academic report in `report/`.

### App activity (`results/app/`)

`benchmark_activity.csv` — 240 real predictions from a deterministic stratified
sample of the untouched test partition, scored by the deployed bundle.
`benchmark_activity_summary.json` records counts, risk bands and provenance.
These rows are labelled **Held-out test sample** in the UI and are never treated
as user scans.

---

## 24. Notebooks

### 24.1 Presentation notebooks

`notebooks/` contains exactly three cumulative notebooks. They are the notebooks
used to present and defend the implementation. The code cells are the original
team code; each part opens with an explanation, a list of key variables and a
roadmap.

| Notebook | Contents | Owner order |
|---|---|---|
| `ayesha.ipynb` | Ayesha's complete data work: loading, cleaning, EDA, leakage checks, baselines | Ayesha |
| `sara_mining_work.ipynb` | Ayesha's data work, then Sara's complete mining work | Ayesha → Sara |
| `product.ipynb` | Ayesha's data work, Sara's mining work, then Hassaan's product work | Ayesha → Sara → Hassaan |

All three download PhiUSIIL directly from UCI (`fetch_ucirepo(id=967)`) and run
top-to-bottom in Google Colab without Drive mounting or local paths.
`product.ipynb` writes `results/`, `models/` and `product/`; run its parts in
order because Hassaan's comparison step reads Sara's tables.

### 24.2 Archived notebooks

The original and earlier role notebooks are kept unchanged in
`notebooks_backup/`:

| Files | Purpose |
|---|---|
| `01_data_cleaning_eda.ipynb` … `08_clustering.ipynb` | The eight integrated project notebooks |
| `02_data_lead.ipynb`, `03_mining_lead.ipynb`, `product_lead.ipynb` | Original cumulative team notebooks used to build the three presentation notebooks |
| `ayesha_data_lead.ipynb`, `sara_mining_lead.ipynb`, `hassaan_product_lead.ipynb` | Earlier role-summary notebooks |

`notebooks_backup/build_notebooks.py` documents exactly how the three
presentation notebooks were assembled: Markdown was added, and every code cell
was copied unchanged from the original cumulative notebook.

The notebooks are demonstrations; the authoritative results are the artifacts
written by `scripts/run_pipeline.py`. The original notebooks use 5-fold CV on
50,000-row samples (SVM on 10,000 rows), while the final pipeline uses the frozen
70/15/15 split.

---

## 25. Team contributions

| Member | Role | Contributions |
|---|---|---|
| **Ayesha Alam** | Data lead | Dataset acquisition and audit, cleaning policy, data dictionary, EDA, split design, `ayesha.ipynb` |
| **Sara Ilyas** | Mining lead | Feature selection, leakage investigation, model comparison, clustering, `sara_mining_work.ipynb` |
| **Muhammad Hassaan Adil** | Product lead | URL-text model, calibration, thresholding, robustness study, Streamlit product, `product.ipynb` |

**Shared:** research-question design, results review, report writing.

The repository keeps the three cumulative presentation notebooks in `notebooks/`
and every original working notebook in `notebooks_backup/`, so individual work
and the handoff order remain visible without cluttering the main folder.

---

## 26. Limitations

1. **Benchmark shortcut.** PhiUSIIL legitimate URLs are almost always bare
   `https://www.<domain>` home pages. Benign deep-link augmentation mitigates
   but does not remove this bias. Deep links from domains absent from training
   remain difficult.
2. **Near-ceiling in-distribution metrics.** Test ROC-AUC ≈ 0.9987 reflects
   the benchmark, not field performance.
3. **HTTPS vulnerability.** `force_https` evades 30.8% of held-out phishing
   URLs. A deployed system needs scheme-invariant features or adversarial
   training before claiming resistance.
4. **False positives under edits.** Cue-adding transformations push legitimate
   URLs over the threshold, showing that URL shape rather than intent drives
   much of the signal.
5. **Domain overlap.** 2,364 registered domains are shared between train and
   test in the main split. The domain-disjoint study mitigates but cannot fully
   answer temporal generalisation.
6. **Domain-grouped imbalance.** The domain-disjoint split cannot be perfectly
   stratified (test phishing rate 44.67% versus 43.17% in train), so its
   absolute scores are a stress test.
7. **Sampled CV.** The model comparison uses 30,000 training rows and 5 folds
   (SVM 15,000) for speed, not the full 164,759 rows.
8. **Clustering is exploratory.** K-means groups are URL-shape groups, not
   verified attack families.
9. **No live threat intelligence.** The detector does not consult blocklists,
   WHOIS, certificate transparency or DNS. It is a URL-text model by design.
10. **Explainability is approximate.** Sampled Shapley values and TF-IDF
    coefficients are not causal explanations.
11. **Out-of-distribution domains.** A domain absent from training (for example
    `github.com`) can be scored as phishing. This is a domain-novelty
    limitation, not a hidden bug; the app does not present a low score as proof
    of safety.

---

## 27. Future work

- Train a **scheme-invariant** model and re-run RQ3 to measure the robustness
  gain against `force_https`.
- Add **adversarial training** with cue-reducing transformations, validated on
  a separate untouched test set.
- Compare isotonic and Platt calibration with reliability diagrams on a
  deployment-like distribution.
- Evaluate on a **temporally separated** split and on live benign deep links
  from a domain holdout.
- Add optional reputation signals (blocklists, WHOIS age, TLS certificate) as a
  second stage that still never opens the page.
- Explore transformer URL encoders (CharBERT/URLTran) under the same frozen
  protocol.
- Package the detector as a small API and browser extension.

---

## 28. References

1. PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository, dataset ID
   967. https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
   (CC BY 4.0).
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
   *Journal of Machine Learning Research*, 12, 2825–2830.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45, 5–32.
4. Chen, T. & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
   *KDD '16*.
5. Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting Model
   Predictions. *NeurIPS 2017*.
6. Niculescu-Mizil, A. & Caruana, R. (2005). Predicting Good Probabilities with
   Supervised Learning. *ICML 2005*.
7. Streamlit documentation. https://docs.streamlit.io
8. UCI Machine Learning Repository. https://archive.ics.uci.edu

---

<p align="center"><em>PhishGuard · DS-311 Data Mining · Group 4 · URL-text-only analysis · No network requests</em></p>
