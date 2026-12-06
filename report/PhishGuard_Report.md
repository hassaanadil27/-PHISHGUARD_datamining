# PhishGuard: A Reproducible URL-Text Machine-Learning Study for Phishing Detection

**Course:** DS-311 Data Mining  
**Group:** 4  
**Programme:** BS Artificial Intelligence, Semester 5  
**Team:** Ayesha Alam · Sara Ilyas · Muhammad Hassaan Adil  
**Repository:** https://github.com/ayeshaalamexe/ds311-phishguard  
**Date:** December 2026

---

## 1. Abstract

Phishing remains one of the most common ways to steal credentials and financial
data. Because opening a malicious link is itself the dangerous act, a
deployment-safe detector should decide from the URL string alone. This report
presents PhishGuard, a reproducible study on the PhiUSIIL Phishing URL Dataset
(235,370 cleaned records; 134,850 legitimate, 100,520 phishing). The original
target `label` (1 = legitimate) is preserved and a derived `is_phishing` target
is modelled. A stratified 70/15/15 split with seed 42 yields 164,759 training,
35,305 validation and 35,306 test records, with no URL overlap and a maximum
class-balance gap of 0.0012 percentage points.

We engineer 45 URL-string features, rank them with mutual information,
chi-square and random-forest importance, and compare eight numeric models plus
character n-gram text models. The deployed URL-text ensemble combines a
HistGradientBoosting feature model with character TF-IDF (3, 5) logistic
regression, averages their probabilities, applies isotonic calibration on the
validation partition, and uses an F2-optimised threshold of 0.09. On the
untouched test partition it reaches ROC-AUC 0.998684, PR-AUC 0.998710,
phishing recall 0.995092 and precision 0.996679 (74 missed phishing URLs and
50 false alarms out of 35,306).

The central methodological finding is a dataset shortcut. Every legitimate URL
in PhiUSIIL is a bare HTTPS `www` home page with no path, while many phishing
URLs carry paths or queries. A standard model therefore learns “a path means
phishing”. It scores better on the in-distribution test set (ROC-AUC 0.999316,
recall 0.997082) but flags **100% of benign deep links** in a stress test. The
deployed robust model is trained with benign deep-link augmentation of
legitimate URLs only and reduces that false-positive rate to **0.000346**
(7 of 20,228), at the cost of 0.2 percentage points of recall. RQ1 shows that
five features already reach ROC-AUC 0.9927 and fifteen come within 0.001 AUC of
the full set. RQ2 shows that page-content features reach a perfect test score
but require visiting the page; the URL-only ensemble does not match that score
and does not claim to. RQ3 shows that cue-adding URL edits do not evade the
model (mean recall 0.9999), but forcing HTTPS drops phishing recall to 0.692
(30.8% evasion), and several cue-adding edits push legitimate URLs over the
threshold. A domain-disjoint split gives ROC-AUC 0.998259, showing that the
result is not merely domain memorisation, although the domain split cannot be
perfectly stratified. K-means finds two exploratory phishing-URL groups
(silhouette 0.554): a large short-URL group and a small long, path-heavy group.

The report is explicit about leakage, shortcut learning, adversarial fragility
and the difference between benchmark accuracy and deployment behaviour.

---

## 2. Introduction

Phishing is a social-engineering attack that impersonates a trusted entity to
induce a victim to reveal credentials, card data or money. The link is usually
delivered by email, SMS or a messaging app, and the victim is asked to log in,
verify an account or confirm a payment. Security training helps, but users still
click, and attackers continually refresh their infrastructure.

Detection systems can be grouped into three broad families:

1. **List-based / reputation systems** that consult blocklists and threat feeds.
2. **URL-lexical detectors** that classify the URL string without visiting it.
3. **Content-based detectors** that fetch and render the page, then inspect the
   DOM, forms, scripts, images and redirects.

Content-based detection can be accurate, but it requires contacting the
attacker's server — the very action a cautious system should avoid. It is also
slow, easy to block and privacy-invasive. URL-lexical detection is fast, safe
and deployable at the point of click, but it sees less information.

PhishGuard studies this trade-off empirically. It asks how far URL-only signals
go, how many of them are needed, and how they behave under deliberate evasion.
The project is deliberately reproducible: frozen splits, a fixed seed,
training-only preprocessing, validation-only calibration and threshold
selection, and a single final test evaluation.

A second motivation emerged during the work. The PhiUSIIL benchmark is strongly
shape-biased. A model can obtain near-perfect test scores by learning that
legitimate URLs are bare home pages and phishing URLs often have paths. Such a
model is not deployable: it treats an ordinary deep link as suspicious. We
therefore report two models — a standard model and a robust model trained with
benign deep-link augmentation — and make the trade-off the centre of the
evaluation rather than hiding it.

---

## 3. Problem Statement

Given a URL string \(u\), estimate the probability that \(u\) is phishing. The
decision is a binary classification with an asymmetric cost: a false negative
(missed phishing) can lead to credential theft, while a false positive (a
legitimate URL flagged) causes inconvenience and erodes trust. The detector
must therefore be evaluated with recall, precision, PR-AUC and error rates per
1,000, not accuracy alone.

Three constraints shape the problem:

1. **No page visit.** The deployed model must not open, request, resolve or
   scrape \(u\). Only the string is available.
2. **No leakage.** Features collected after a visit, or features that encode the
   label, must not enter the deployed model. Preprocessing must be fitted on
   training data only.
3. **Adversarial pressure.** An attacker can edit the URL while keeping the
   malicious destination. Robustness must be measured, not assumed.

The project addresses three research questions:

- **RQ1:** How few features are needed to detect phishing well, and which ones
  matter most?
- **RQ2:** Can a URL-only model match a model that also uses page-content
  features?
- **RQ3:** How robust is PhishGuard against phishing URLs deliberately modified
  to evade detection?

---

## 4. Objectives

1. Load and validate the official PhiUSIIL dataset.
2. Document and apply a cleaning policy for duplicates, conflicting labels,
   missing values and invalid records.
3. Build a reproducible stratified 70/15/15 split with seed 42 and prove that
   partitions are disjoint and balanced.
4. Engineer a canonical set of URL-string features that require no network
   access.
5. Rank features with mutual information, chi-square and random-forest
   importance, fitted on training data only.
6. Train and compare baseline, advanced and text-based models under a consistent
   protocol.
7. Diagnose and mitigate the dataset-shortcut failure with benign deep-link
   augmentation, and quantify the cost.
8. Calibrate probabilities and select an F2-oriented decision threshold on
   validation data.
9. Answer RQ1–RQ3 with genuine held-out experiments.
10. Study phishing-URL structure with K-means clustering and test
    domain-disjoint generalisation.
11. Deploy a safe, polished Streamlit application that never opens a URL.
12. Verify data handling, features, prediction, augmentation and app startup
    with automated tests.

---

## 5. Literature and Background

Phishing detection has a long literature spanning list-based reputation,
lexical URL analysis, content analysis and, more recently, learned
representations. List-based systems are fast but lag behind new campaigns.
Content-based systems can inspect forms and scripts but must contact the
attacker's server, which creates safety, privacy and availability problems.
Lexical approaches sit between the two: they are safe before a click but rely
on patterns that attackers can imitate or remove.

Classical URL-lexical work uses handcrafted counts and ratios: URL length,
number of dots, digits, hyphens, sub-domains, presence of an IP address,
presence of `@`, HTTPS, suspicious tokens and entropy. These features are
cheap and interpretable. Their weakness is exactly the weakness observed here:
they describe shape, and shape is correlated with dataset construction.

PhiUSIIL is a large, recent benchmark that mixes URL-string and page-content
features. Its legitimate class is dominated by bare HTTPS home pages, which
makes many models look near-perfect on random splits. The dataset therefore
supports two different studies: (i) how well URL features classify this
benchmark, and (ii) how much of that performance survives when the evaluation
respects deployment conditions. This report focuses on the second question as
well as the first.

Model families used here include decision trees, naive Bayes, logistic
regression, random forests, gradient boosting, histogram gradient boosting,
XGBoost and linear SVM. Tree ensembles handle non-linear interactions but can
overfit dataset artefacts. Linear models on character n-grams capture lexical
patterns without handcrafted features. Probability calibration (Platt scaling,
isotonic regression) is important because a decision threshold is only
meaningful when scores behave like probabilities. F2 weighting is used because
recall matters more than precision for phishing warnings.

Explainability is approximate. Exact Shapley values are exponential in the
number of features; the app uses a deterministic permutation approximation.
TF-IDF coefficients provide a second, text-level view. Neither is a causal
explanation.

---

## 6. Dataset and Methodology

### 6.1 Dataset

| Property | Value |
|---|---|
| Name | PhiUSIIL Phishing URL Dataset |
| Source | UCI Machine Learning Repository, ID 967 |
| Licence | CC BY 4.0 |
| Raw records | 235,795 |
| Cleaned records | 235,370 |
| Legitimate (`label = 1`) | 134,850 |
| Phishing (`label = 0`) | 100,520 |
| Raw SHA-256 | `A236549CD369CD80BD478FF8E1779CBF44C58D5C3F79F7A51A1ADBED7D06D1C6` |

The original target is preserved. The pipeline derives
`is_phishing = 1 − label`, so a positive output always means phishing. All
reported precision, recall and confusion-matrix cells use this convention.

### 6.2 Cleaning policy

1. Derive the target; never overwrite `label`.
2. Remove URLs with conflicting labels (none found).
3. Remove exact duplicate URLs, keeping the first occurrence.
4. Check missing and infinite values (none found).
5. Clean before splitting.

The raw file has 425 duplicate URL rows. After removal the dataset has 235,370
rows, no missing values, no duplicate URLs and no conflicting labels. The 425
removed rows all carry the phishing label; the legitimate count is unchanged.

### 6.3 Splits

The main split is stratified 70/15/15 on `is_phishing`, seed 42:

| Partition | Rows | Phishing | Legitimate | Phishing % |
|---|---:|---:|---:|---:|
| Train | 164,759 | 70,364 | 94,395 | 42.7072 |
| Validation | 35,305 | 15,078 | 20,227 | 42.7078 |
| Test | 35,306 | 15,078 | 20,228 | 42.7066 |

There is no URL overlap between partitions and no duplicate URL inside a
partition. The maximum class-balance gap is 0.0012 percentage points. The test
partition is evaluated once, after model and threshold selection.

A second, domain-disjoint split groups rows by registered domain: 166,442
training, 32,169 validation and 36,759 test rows. It is used only for the
generalisation study in §14. It cannot be perfectly stratified because whole
domains are assigned to partitions; the phishing rate is 43.17%, 38.08% and
44.67% respectively.

### 6.4 Handcrafted URL features

The canonical extractor `url_features.py` computes 45 features from the URL
string only:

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

Normalisation removes surrounding whitespace, adds a scheme only when the
string is ambiguous, preserves the original host case for counting, and never
performs DNS, WHOIS or HTTP. The app recomputes the same 45 features from the
submitted text, so it does not depend on stored dataset columns.

### 6.5 Character TF-IDF

The text model uses a character-level TF-IDF representation:

- analyzer: character;
- n-gram range: (3, 5);
- maximum features: 120,000;
- `min_df = 3`;
- sublinear term frequency.

A logistic regression with C = 3.0 and the liblinear solver is fitted on a
stratified 80,000-row sample of the augmented training pool. TF-IDF is fitted
on training URLs only. The model captures sub-word patterns such as `login`,
`verify`, `secure`, hyphenated brand strings, punycode fragments and encoded
paths.

### 6.6 Models

The comparison includes:

- Decision Tree;
- Gaussian Naive Bayes;
- Logistic Regression;
- Random Forest;
- Gradient Boosting;
- HistGradientBoosting;
- XGBoost;
- Linear SVM.

All numeric models use a scikit-learn pipeline so scaling is fitted inside each
cross-validation fold. SVM is trained on a 15,000-row sample for cost; the
others use 30,000 rows and 5 folds.

### 6.7 Robust training

The robust model is trained on the original training rows plus two benign
deep-link variants of every legitimate URL:

1. a forced trailing-slash variant;
2. a variant with a harmless path or query from a fixed list.

The label remains legitimate. Phishing URLs are not rewritten. The augmented
training pool has 353,549 rows (164,759 original + 188,790 augmented
legitimate rows). Validation and test are never augmented for reported metrics.
This is a training-time intervention only; it uses no network access and no
test information.

### 6.8 Calibration and threshold

Raw ensemble scores are calibrated with isotonic regression fitted on the
validation partition:

\[
p_{\text{cal}} = f_{\text{isotonic}}(p_{\text{raw}}).
\]

The decision threshold is chosen on validation by maximising F2:

\[
F_2 = \frac{5 \cdot TP}{5 \cdot TP + 4 \cdot FN + FP},
\]

which weights recall more heavily than precision. The robust model selects
threshold 0.09; the standard model selects 0.07. The test partition is not used
for either step.

### 6.9 Metrics

The report uses ROC-AUC, PR-AUC, precision, recall, F1, accuracy, Brier score,
confusion-matrix cells, false-positive rate, false-negative rate and errors per
1,000. Accuracy is reported for completeness but is not the selection criterion.
PR-AUC and recall receive particular attention because the positive class is
phishing.

---

## 7. Data Preprocessing and Quality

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

The cleaning removes 425 exact duplicate URLs, all carrying the phishing label.
No legitimate record is lost. The original file is never modified.

The split validation also checks:

- URL overlap: train/validation 0, train/test 0, validation/test 0;
- duplicate URLs within each partition: 0;
- class-balance gap: 1.2 × 10⁻⁵ (0.0012 percentage points);
- shared registered domains between train and test: 2,364.

The last point is a limitation of the random split. It is addressed by the
domain-disjoint experiment, not hidden.

---

## 8. Exploratory Data Analysis

Figures are stored in `results/figures/`. Every figure has a title, axis labels
and a legend where applicable.

### 8.1 Class and URL shape

The strongest observation is the construction of the legitimate class:

| Characteristic | Legitimate | Phishing |
|---|---:|---:|
| Share with a path | 0.000 | 0.271 |
| Share HTTPS | 1.000 | 0.486 |
| Share with `www` | 1.000 | 0.416 |
| Share with an IP host | 0.000 | 0.006 |
| Share with a shortener | 0.00002 | 0.007 |
| Mean suspicious words | 0.009 | 0.127 |
| Mean sub-domains | 1.161 | 1.160 |
| Mean URL length | 27.24 | 46.32 |

Every legitimate training URL is HTTPS and contains `www`; none has a
non-empty path. Phishing URLs are longer, more path-heavy and less
template-like. This is not a realistic sample of the web, and it is the source
of the shortcut discussed in §9 and §13.

### 8.2 Statistical hypothesis tests

Mann–Whitney U tests (two-sided, asymptotic) were run on the training
partition; effect size is Cliff's δ. A chi-square test checked HTTPS versus
class.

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

All p-values are below 10⁻⁶⁷ except for `num_subdomains` (8.8 × 10⁻⁶⁸) and
`special_ratio` (8.5 × 10⁻¹⁸⁴). At this sample size, statistical significance
is not practical importance: three features have negligible effect sizes.
HTTPS is strongly associated with class (χ² = 62,232.5, df = 1, p ≈ 0,
Cramér's V = 0.615).

Tables: `results/tables/statistical_tests.csv` and
`results/metrics/statistical_tests.json`.

---

## 9. Model Development

### 9.1 Feature ranking

Ranking uses mutual information, chi-square and random-forest importance on
80,000 stratified augmented training rows. Features are ordered by average rank.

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

The ranking is itself evidence of the shortcut: `has_www`, `is_https` and
`path_length` dominate. Rare security signals such as `has_port`, `is_ip`,
`has_punycode` and `has_query` rank low because they are rare in this benchmark,
not because they are unimportant in general.

Full table: `results/tables/feature_ranking.csv`.
Figures: `results/figures/feature_importance.png`,
`results/figures/feature_ranking_methods.png`.

### 9.2 Cross-validated model comparison

Protocol: stratified 5-fold CV on 30,000 training rows (SVM 15,000) using the
45 URL features. This is a comparison protocol, not the final fit.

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

Differences are small because the benchmark is highly separable. The deployed
model is not the CV winner. It is the robust feature + text ensemble, selected
for benign deep-link behaviour, calibration and explainability. Accuracy alone
is not the selection rule.

### 9.3 Hyperparameter tuning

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

Best CV ROC-AUC: 0.99856. Source:
`results/metrics/tuning_summary.json`. The final deployed model uses a fixed,
slightly larger configuration (320 iterations, learning rate 0.08) trained on
the full augmented training set, not the tuning sample.

### 9.4 Text models

| Model | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Char TF-IDF (3, 5) + logistic regression | 0.99798 | 0.99839 | 0.99211 | 0.99707 | 0.99458 |
| Char TF-IDF (3, 5) + linear SVM | 0.99819 | 0.99859 | 0.99350 | 0.99707 | 0.99528 |
| 45 features + char TF-IDF + logistic regression | **0.99852** | **0.99877** | 0.99231 | 0.99713 | 0.99472 |

Table: `results/tables/text_model_comparison.csv`. These are comparison models;
the deployed model is a later, augmented and calibrated ensemble.

### 9.5 Final architecture

The deployed bundle contains:

1. `HistGradientBoostingClassifier` on 45 URL features:
   `max_iter=320`, `learning_rate=0.08`, `max_leaf_nodes=31`,
   `l2_regularization=0.5`, early stopping.
2. Character TF-IDF (3, 5) + logistic regression (`C=3.0`, liblinear),
   trained on an 80,000-row stratified sample of the augmented pool.
3. Mean of the two probabilities.
4. Isotonic calibrator fitted on the validation partition.
5. Decision threshold 0.09, chosen by F2 on validation.

The model is URL-only and performs no network access.

---

## 10. Experimental Results

### 10.1 Validation

| Metric | Value |
|---|---:|
| n | 35,305 |
| ROC-AUC | 0.998647 |
| PR-AUC | 0.998768 |
| Precision | 0.997206 |
| Recall | 0.994296 |
| F1 | 0.995749 |
| Accuracy | 0.996374 |
| Brier score | 0.002821 |
| TN / FP / FN / TP | 20,185 / 42 / 86 / 14,992 |

### 10.2 Held-out test

| Metric | Value |
|---|---:|
| n | 35,306 |
| ROC-AUC | **0.998684** |
| PR-AUC | **0.998710** |
| Precision | **0.996679** |
| Recall | **0.995092** |
| F1 | **0.995885** |
| Accuracy | 0.996488 |
| Brier score | 0.002508 |
| TN / FP / FN / TP | 20,178 / 50 / 74 / 15,004 |
| False-positive rate | 0.002472 |
| False-negative rate | 0.004908 |
| Missed phishing / 1,000 | **4.908** |
| False alarms / 1,000 | **2.472** |

The test partition was evaluated once. Sources:
`results/metrics/final_test_metrics.json`,
`results/figures/final_confusion_roc.png`,
`results/figures/final_precision_recall.png`,
`results/figures/calibration_test.png`.

### 10.3 Standard versus robust model

Both models use the same features, TF-IDF configuration, calibration and
selection logic. Only training augmentation differs.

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
percentage points of recall and 0.0006 ROC-AUC. It flags every benign deep link
in the 5,000-row stress sample. The robust model flags 7 of 20,228 benign deep
links. The robust model pays a small in-distribution price to avoid a
catastrophic deployment failure.

The standard bundle is retained at
`models/standard_bundle.joblib` and
`models/threshold_standard.json` for audit; the app never loads it.

---

## 11. Research Question 1 — Feature Efficiency

**Question:** How few features are needed to detect phishing well, and which
ones matter most?

**Design.** Rank features on training data, then train the same
HistGradientBoosting model on 80,000 stratified augmented training rows for
each feature count. Evaluate on validation, tune the threshold on validation,
and report the benign deep-link stress false-positive rate.

| Features (k) | ROC-AUC | PR-AUC | Recall @ 0.5 | Precision @ 0.5 | F1 @ 0.5 | Tuned recall | Deep-link FPR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.99271 | 0.99435 | 0.98793 | 1.00000 | 0.99393 | 0.98839 | 0.00000 |
| 10 | 0.99570 | 0.99684 | 0.98892 | 0.99960 | 0.99423 | 0.98926 | 0.00000 |
| 15 | 0.99679 | 0.99757 | 0.98992 | 0.99967 | 0.99477 | 0.99058 | 0.00025 |
| 20 | 0.99668 | 0.99753 | 0.98959 | 0.99960 | 0.99457 | 0.99071 | 0.00025 |
| 30 | 0.99697 | 0.99768 | 0.98992 | 0.99920 | 0.99454 | 0.99052 | 0.00020 |
| 45 | **0.99779** | **0.99818** | 0.98979 | 0.99953 | 0.99464 | **0.99118** | 0.00035 |

Table: `results/tables/rq1_feature_count.csv`; figure:
`results/figures/rq1_feature_count.png`; generated answer:
`results/research_questions/rq1_feature_efficiency.json`.

**Answer.** Five features reach ROC-AUC 0.9927, but they are not enough for a
robust deployment. Fifteen features come within 0.001 AUC of the full
45-feature model (0.99679 versus 0.99779). The top five are `num_digits`,
`num_digits_in_host`, `has_www`, `path_length`, `is_https`. The next five add
`domain_length`, `longest_digit_run`, `longest_token_length`, `digit_ratio`,
`url_length`.

**Caveat.** This is a benchmark-specific statement. The compact subset is
dominated by the same shape signals that encode the dataset shortcut. A
10-feature model is cheap and accurate here, but the deployed model keeps all
45 features and adds augmentation because feature count is not the only
deployment concern.

---

## 12. Research Question 2 — URL-Only versus Page-Content

**Question:** Can a URL-only model match a model that also uses page-content
features?

**Design.** Identical HistGradientBoosting training on the same frozen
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

**Answer.** A page-content model reaches a perfect test score, but it is not
deployable before a visit: it consumes post-render signals such as line count,
images, forms and redirects. The URL-only numeric model is slightly weaker
(recall 0.99635, 3.65 missed per 1,000). The deployed robust ensemble is weaker
still on the standard test set (recall 0.99509, 4.91 missed per 1,000) because
it deliberately trades in-distribution fit for benign deep-link robustness.

B is ahead of E by 0.49 percentage points of recall on this benchmark. That gap
is bought with information that only exists after opening the page, which is
exactly what a safe pre-visit detector must avoid. A and D show that a standard
URL-only model can look better than the deployed model on the standard test
set; D's deep-link FPR of 1.0 shows why that comparison is misleading for
deployment.

The leakage-controlled model C, with `URLSimilarityIndex`, `IsHTTPS`,
`LineOfCode` and `NoOfImage` removed, still reaches ROC-AUC 0.99998. The
remaining page-content features are themselves highly informative. Removing
named shortcut features does not make a model pre-visit.

---

## 13. Research Question 3 — Adversarial Robustness

**Question:** How robust is PhishGuard against phishing URLs deliberately
modified to evade detection?

**Design.** Start from held-out test phishing URLs (2,000 sampled) and
legitimate URLs (1,500 sampled). Apply 15 transformations that keep the scheme
and registered domain intact where possible. Score original and modified URLs
with the same frozen robust bundle at threshold 0.09. The model is never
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
recall across the 10 cue-adding transformations is 0.9999. It remains
vulnerable to the cue-reducing `force_https` edit: recall falls to 0.692, a
30.8% evasion rate. This is the HTTPS/template shortcut seen from the
attacker's side. `drop_path_query`, `shorten_path` and
`strip_suspicious_words` cause much smaller drops (at most 1.2% evasion).

A second finding is equally important: cue-adding edits push legitimate URLs
over the line. For `add_brand_token`, `add_prefix_suffix`,
`add_suspicious_words`, `url_encode`, `modify_path` and `increase_length`, the
modified legitimate FPR is 1.0. `char_substitution` reaches 0.2153. The model
reacts to “looking like a non-home-page URL”, not to malicious intent. This is
the residual cost of learning URL shape, and the app surfaces it as a caveat.

Four transformations (`force_https`, `add_subdomain`,
`add_hyphen_subdomain`, `remove_www`) are marked not legit-applicable because
the edited URL may not preserve reachability or the original host. Their
legitimate FPR is blank and is not averaged into a misleading number.

**Interpretation.** High benchmark accuracy does not imply adversarial
robustness. A real deployment needs scheme-invariant features, adversarial
training and an explicit warning that URL shape can be gamed.

---

## 14. Domain-Disjoint Generalisation

The main split is URL-disjoint but shares 2,364 registered domains between
train and test. To test domain novelty, a second split assigns whole registered
domains to partitions.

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

Performance drops by about 0.0004 ROC-AUC relative to the main split, so the
model does not depend on memorising exact domains. However, the domain-grouped
split cannot be perfectly stratified: the phishing rate is 43.17% in train,
38.08% in validation and 44.67% in test. Its absolute scores are therefore a
stress test, not a like-for-like replacement for the main result. Validation
and test construction details are stated rather than hidden.

---

## 15. Clustering Results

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

Chosen k = 2 (silhouette 0.5539; both clusters above 5%). PCA explains 31.96%
and 13.27% of variance in the first two components.

| Cluster | Size | Share | Mean URL length | Mean path length | Mean entropy | HTTPS | Suspicious words | Top TLDs |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 14,160 | 94.4% | 38.9 | 6.6 | 4.06 | 47.4% | 0.090 | com, app, co, io, net |
| 1 | 840 | 5.6% | 181.8 | 45.1 | 4.87 | 65.4% | 0.792 | com, top, link, club, io |

Table: `results/tables/cluster_profiles.csv`; figure:
`results/figures/clusters_pca.png`; elbow:
`results/figures/kmeans_elbow.png`.

**Interpretation.** Two exploratory groups emerge: a large group of short,
simple phishing URLs, and a smaller group of long, path-heavy URLs enriched in
`top`, `link` and `club` endings and in lure words. These are not ground-truth
phishing categories. They describe URL shape in this dataset, overlap
substantially, and were not validated against real campaign labels.

---

## 16. Discussion

### 16.1 Benchmark accuracy is not deployment quality

The standard model's test ROC-AUC of 0.9993 and recall of 0.9971 look better
than the deployed model's 0.9987 and 0.9951. On a random split, the standard
model is indeed better. But the same model flags **every** benign deep link in
a simple stress test. A user who pastes an ordinary product page or account
settings URL would receive a phishing warning. That is a product failure even
though the benchmark metric improved.

The robust model was introduced for this reason. Its training distribution
contains legitimate URLs with harmless paths, so a path is no longer a
sufficient phishing cue. The cost is visible and small on the benchmark, but
the benefit is large in the deployment scenario the app actually faces.

### 16.2 The shortcut is structural

The shortcut is not a bug in one model. It is a property of the dataset:
legitimate URLs are generated as bare home pages and phishing URLs frequently
contain paths or queries. Every model tested learns some of it. Feature ranking
shows `has_www`, `is_https` and `path_length` near the top. RQ3 shows that
forcing HTTPS evades 30.8% of phishing URLs. The correct response is to report
the shortcut, mitigate the worst deployment failure, and avoid claiming
field-level accuracy.

### 16.3 URL-only versus page-content

Page-content features reach a perfect test score, but they cannot be used before
a visit. The project does not claim that the URL-only model is equivalent. It
claims that the URL-only model is the right tool for a safe pre-visit warning,
and it quantifies the gap. The leakage-controlled model shows that removing
four named suspect features is not enough to make page-content features
pre-visit.

### 16.4 Adversarial asymmetry

Cue-adding edits do not evade the phishing classifier; they make phishing URLs
look more suspicious. Cue-reducing edits are different: forcing HTTPS removes a
strong cue and is the single most effective evasion in the study. At the same
time, cue-adding edits cause false positives on legitimate URLs. The model's
decision boundary follows URL shape, and shape can be manipulated in both
directions.

### 16.5 Safety

The deployed app treats URLs as text. It does not make network requests, resolve
DNS, open a browser or render a submitted URL as a link. This protects the user
and the analyst. It also means the detector cannot use live reputation,
certificate or content signals; that is a deliberate scope decision, not an
oversight.

### 16.6 Product interface

The deployed Streamlit product is a dark-teal threat-intelligence interface
rather than a single demo page. It has grouped sidebar navigation (Overview,
Threat Intelligence, Operations, Administration), a compact top bar with search
and refresh, statistic cards, chart panels, a custom SVG risk triangle and a
detection table. Twelve pages are implemented: Dashboard, URL Scanner,
Analytics, Detected Threats, Suspicious Domains, Detection History, Threat
Reports, Batch URL Analysis, Model Performance, Research Insights, Settings and
Profile.

Every displayed number is traceable. Headline cards read the held-out test
metrics; trend and risk-distribution panels read
`results/app/benchmark_activity.csv`, a deterministic 240-row sample of the
untouched test partition scored by the deployed bundle. The UI labels those rows
as a **held-out test sample** and never presents them as user traffic. The URL
scanner calls the same frozen bundle through `app/predictor.py`; no prediction is
simulated. The app remains URL-text-only: URLs are escaped and shown as text,
never as active links.

The team hierarchy is documented in three cumulative presentation notebooks:
`ayesha.ipynb` (Ayesha's data quality, EDA and baselines),
`sara_mining_work.ipynb` (Ayesha's work followed by Sara's feature and model
work), and `product.ipynb` (Ayesha, then Sara, then Hassaan's product work).
Each part opens with a roadmap, key-variable table and beginner-friendly
explanations, while the code cells remain the original implementation.

---

## 17. Limitations

1. **Benchmark shortcut.** PhiUSIIL legitimate URLs are almost always bare
   `https://www.<domain>` home pages. Benign deep-link augmentation mitigates
   but does not remove this bias. Domains absent from training remain
   out-of-distribution.
2. **Near-ceiling in-distribution metrics.** Test ROC-AUC ≈ 0.9987 reflects the
   benchmark, not field performance.
3. **HTTPS vulnerability.** `force_https` evades 30.8% of held-out phishing
   URLs. Scheme-invariant features or adversarial training are needed before
   claiming resistance.
4. **False positives under edits.** Cue-adding transformations push legitimate
   URLs over the threshold, showing that URL shape rather than intent drives
   much of the signal.
5. **Domain overlap.** The main split shares 2,364 registered domains between
   train and test. The domain-disjoint study mitigates but cannot fully answer
   temporal generalisation.
6. **Domain-grouped imbalance.** The domain-disjoint split cannot be perfectly
   stratified (test phishing rate 44.67% versus 43.17% in train), so its
   absolute scores are a stress test.
7. **Sampled CV.** The model comparison uses 30,000 training rows and 5 folds
   (SVM 15,000) for speed, not the full 164,759 rows.
8. **Clustering is exploratory.** K-means groups are URL-shape groups, not
   verified attack families.
9. **No live threat intelligence.** The detector does not consult blocklists,
   WHOIS, certificate transparency or DNS.
10. **Explainability is approximate.** Sampled Shapley values and TF-IDF
    coefficients are not causal explanations.
11. **Out-of-distribution domains.** A domain absent from training (for example
    `github.com`) can be scored as phishing. This is a domain-novelty
    limitation; the app does not present a low score as proof of safety.

---

## 18. Conclusion

PhishGuard demonstrates that URL-only phishing detection can be highly accurate
on the PhiUSIIL benchmark, but that benchmark accuracy is not the same as
deployment quality. The deployed robust URL-text ensemble reaches test ROC-AUC
0.998684, PR-AUC 0.998710, recall 0.995092 and precision 0.996679 at a
validation-tuned threshold of 0.09. A standard model scores slightly higher on
the same test set but flags 100% of benign deep links; the robust model reduces
that false-positive rate to 0.000346. The trade-off is explicit and measured.

The research questions have clear answers. Fifteen features come within 0.001
AUC of the full 45-feature model (RQ1). Page-content features are stronger but
cannot be used before a visit (RQ2). Cue-adding edits do not evade the model,
but forcing HTTPS evades 30.8% of phishing URLs, and cue-adding edits can push
legitimate URLs over the threshold (RQ3). Domain-disjoint testing gives
ROC-AUC 0.998259, showing that the result is not merely exact-domain
memorisation, while also exposing class-balance drift. K-means finds two
exploratory URL-shape groups.

The most useful contribution is not the near-ceiling score. It is the
demonstration that a benchmark can reward a shortcut, that the shortcut can be
measured, and that a small, honest training intervention can remove the worst
deployment failure while preserving a transparent comparison with the model
that does not.

---

## 19. References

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

## Appendix A — Reproducibility

- Seed: 42 (`src/config.py`).
- Split fractions: 0.70 / 0.15 / 0.15, stratified on `is_phishing`.
- Full pipeline command: `python scripts/run_pipeline.py`.
- Full pipeline duration on the reporting machine: **573.5 s**.
- Test partition evaluated once; no test row enters training, calibration,
  threshold selection or augmentation.
- TF-IDF, scaling and feature ranking fitted on training data only.
- Augmentation applied to training legitimate URLs only.
- The raw CSV is never modified.
- Environment: Python 3.14.4; scikit-learn 1.8.0; pandas 3.0.2; numpy 2.4.4;
  streamlit 1.57.0; xgboost 3.4.0.
- Tests: `python run.py test` → 38 passed.
- Presentation notebooks (`ayesha.ipynb`, `sara_mining_work.ipynb`,
  `product.ipynb`) are cumulative, Colab-compatible and keep the original code
  and saved results; the original notebooks are archived unchanged in
  `notebooks_backup/`.
- Dashboard trend and risk-distribution panels use
  `results/app/benchmark_activity.csv`, generated by
  `scripts/build_app_activity.py` from the untouched test partition.
- Legacy artifacts from before the robust fix are preserved under
  `results/legacy_before_robust_fix/` and `models/*_legacy.*`.

## Appendix B — Artifact Index

| Artifact | Path |
|---|---|
| Deployed bundle | `models/phishguard_bundle.joblib` |
| Threshold | `models/threshold.json` |
| Model metadata | `models/model_metadata.json` |
| Standard comparison bundle | `models/standard_bundle.joblib` |
| Final test metrics | `results/metrics/final_test_metrics.json` |
| Final validation metrics | `results/metrics/final_validation_metrics.json` |
| Shape stress | `results/metrics/final_shape_stress.json` |
| Standard test metrics | `results/metrics/standard_test_metrics.json` |
| Standard shape stress | `results/metrics/standard_shape_stress.json` |
| Domain-grouped metrics | `results/metrics/domain_grouped_metrics.json` |
| Pipeline summary | `results/metrics/pipeline_summary.json` |
| RQ1 answer | `results/research_questions/rq1_feature_efficiency.json` |
| RQ2 answer | `results/research_questions/rq2_url_only_vs_page_content.json` |
| RQ3 answer | `results/research_questions/rq3_adversarial_robustness.json` |
| Clustering summary | `results/research_questions/clustering_summary.json` |
| Dashboard activity sample | `results/app/benchmark_activity.csv` |
| Dashboard activity summary | `results/app/benchmark_activity_summary.json` |
| Presentation notebooks | `notebooks/ayesha.ipynb`, `notebooks/sara_mining_work.ipynb`, `notebooks/product.ipynb` |
| Archived original notebooks | `notebooks_backup/` |
| Report copy | `results/reports/PhishGuard_Report.md` |

---

<p align="center"><em>PhishGuard · DS-311 Data Mining · Group 4 · URL-text-only analysis · No network requests</em></p>
