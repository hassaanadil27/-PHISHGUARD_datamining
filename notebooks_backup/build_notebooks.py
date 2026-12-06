"""Build the three presentation notebooks from the original cumulative notebooks.

The code cells are copied exactly as they are. Only Markdown title, part,
explanation and handoff cells are added, plus the old Colab badge is replaced.
Run from the repository root:  python notebooks_backup/build_notebooks.py
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "notebooks_backup"
OUT = ROOT / "notebooks"


def md(text):
    """Create a Markdown cell."""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def load(name):
    return json.loads((SRC / name).read_text(encoding="utf-8"))


def build(source_name, output_name, replace, before, after):
    """Copy a source notebook, replacing/inserting Markdown cells around code."""
    notebook = load(source_name)
    cells = []
    for index, cell in enumerate(notebook["cells"]):
        source_text = "".join(cell.get("source", []))
        if index in replace:
            cells.append(md(replace[index]))
            continue
        if index in before:
            cells.append(md(before[index]))
        # Drop the empty trailing code cell in product_lead.ipynb.
        if cell["cell_type"] == "code" and source_text.strip() == "":
            continue
        cells.append(copy.deepcopy(cell))
        if index in after:
            cells.append(md(after[index]))
    notebook["cells"] = cells
    # The original product notebook has one stream output with an empty
    # metadata field that nbformat 4.0 does not allow. Removing it does not
    # change the output text.
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            if output.get("output_type") in ("stream", "error"):
                output.pop("metadata", None)
    (OUT / output_name).write_text(
        json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("wrote", output_name, "cells:", len(cells))


# ---------------------------------------------------------------------------
# Shared Ayesha explanations
# ---------------------------------------------------------------------------
AYESHA_TITLE = """# PhishGuard — Phishing URL Detection (DS-311)

**Part 1 of 3 — Data Lead: Ayesha Alam**

This notebook contains Ayesha's complete data work for PhishGuard: loading the
PhiUSIIL dataset, auditing and cleaning it, exploring the features, testing for
data leakage, and training the first baseline models.

## How to run this notebook in Google Colab

1. Open the notebook in Google Colab.
2. Choose **Runtime → Run all**.
3. The dataset is downloaded directly from the UCI repository, so no Google
   Drive mount and no local file paths are needed.
4. The notebook writes its output files (`clean_data.csv`, `leakage_scan.csv`,
   `sample_5000.csv`, `data_dictionary.csv`) into the current Colab folder.

## What this notebook answers

- What does the raw dataset look like, and is it clean?
- Which columns can be computed from the URL text alone?
- Are any columns leaking the answer?
- How strong are simple baseline models?

> **Label convention:** in the original dataset `label = 1` means legitimate and
> `label = 0` means phishing. The notebooks add `is_phish = 1` for phishing so
> that every model score has the same meaning: higher = more suspicious.
"""

CUMULATIVE_TITLE_2 = """# PhishGuard — Phishing URL Detection (DS-311)

**Cumulative notebook — Part 1: Ayesha Alam (Data Lead) · Part 2: Sara Ilyas (Mining Lead)**

This notebook contains Ayesha's complete data work followed by Sara's complete
mining work. The code cells are the original project code, kept unchanged.

## How to run this notebook in Google Colab

1. Open the notebook in Google Colab.
2. Choose **Runtime → Run all**. Run the parts in order: Ayesha first, then Sara.
3. The dataset is downloaded directly from the UCI repository, so no Google
   Drive mount and no local file paths are needed.
4. Output files (`clean_data.csv`, `results/`, `models/`) are written into the
   current Colab folder.

## Contents

- **Part 1 — Ayesha Alam (Data Lead):** loading, cleaning, EDA, leakage checks,
  baselines and the cleaned data handoff.
- **Part 2 — Sara Ilyas (Mining Lead):** feature ranking, model comparison,
  leakage checks, clustering, tuning and the saved URL-only model.

> **Label convention:** in the original dataset `label = 1` means legitimate and
> `label = 0` means phishing. The notebooks add `is_phish = 1` for phishing so
> that every model score has the same meaning: higher = more suspicious.
"""

CUMULATIVE_TITLE_3 = """# PhishGuard — Phishing URL Detection (DS-311)

**Cumulative notebook — Part 1: Ayesha Alam (Data Lead) · Part 2: Sara Ilyas (Mining Lead) · Part 3: Hassaan Adil (Product Lead)**

This notebook contains the complete project work in presentation order: Ayesha's
data work, then Sara's mining work, then Hassaan's product work. The code cells
are the original project code, kept unchanged.

## How to run this notebook in Google Colab

1. Open the notebook in Google Colab.
2. Choose **Runtime → Run all**. Run the parts in order: Ayesha → Sara → Hassaan.
3. The dataset is downloaded directly from the UCI repository, so no Google
   Drive mount and no local file paths are needed.
4. Output files (`clean_data.csv`, `results/`, `models/`, `product/`) are written
   into the current Colab folder.

## Contents

- **Part 1 — Ayesha Alam (Data Lead):** loading, cleaning, EDA, leakage checks,
  baselines and the cleaned data handoff.
- **Part 2 — Sara Ilyas (Mining Lead):** feature ranking, model comparison,
  leakage checks, clustering, tuning and the saved URL-only model.
- **Part 3 — Hassaan Adil (Product Lead):** URL-text models, explanation and
  robustness analysis, the deployable bundle and the Streamlit app.

> **Label convention:** in the original dataset `label = 1` means legitimate and
> `label = 0` means phishing. The notebooks add `is_phish = 1` for phishing so
> that every model score has the same meaning: higher = more suspicious.
"""

AYESHA_PART = """# Part 1 — Ayesha Alam (Data Lead)

Ayesha owns the data stage. Everything in this part is about getting a clean,
trustworthy table before any model is trained.

### Key variables used in this part

| Variable | Meaning |
|---|---|
| `df` | the raw dataset exactly as downloaded from UCI |
| `df_clean` | one row per unique URL, with the added `is_phish` target |
| `LABEL` | the original column name, `label` (1 = legitimate, 0 = phishing) |
| `is_phish` | our modelling target (1 = phishing, 0 = legitimate) |
| `group_a` | the 19 features that can be computed from URL text alone |
| `num_cols` | every numeric feature, including the leakage suspects |
| `no_suspect` | the 43 numeric features left after removing suspects |
| `train`, `test` | the 80/20 stratified split used for the baselines |
"""

AYESHA_STEPS = {
    1: """## Step 1 — Install the UCI dataset loader

`ucimlrepo` is the small helper library published by the UCI Machine Learning
Repository. It lets us download a dataset by its ID instead of shipping a CSV
file with the project. The `!pip install` command works in Google Colab; if the
library is already installed, Colab simply reports that the requirement is
satisfied.
""",
    2: """## Step 2 — Import libraries and set a random seed

We import the tools used throughout the project:

- **pandas / numpy** — tables and numerical work.
- **matplotlib / seaborn** — charts.
- **scipy.stats** — the Mann–Whitney U hypothesis test.
- **scikit-learn** — train/test splitting, cross-validation and baseline models.

`SEED = 42` is used everywhere a random choice is made, so another student can
rerun the notebook and get the same split and the same scores.
""",
    3: """## Step 3 — Load the PhiUSIIL phishing URL dataset

`fetch_ucirepo(id=967)` downloads the **PhiUSIIL Phishing URL Dataset** from UCI.
The function returns features (`X`) and labels (`y`); we join them into one
DataFrame called `df`.

The DataFrame has 235,795 rows and 55 columns (54 features plus the label).
`label` is **1 for legitimate** and **0 for phishing**. We print the shape and the
class counts so the first output already tells us how balanced the data is.
""",
    4: """## Step 4 — First audit: data types, unique values and missing values

This table is a quick health check for every column. For each column we show its
data type, how many different values it has, how many values are missing, and one
example value. A column with only one unique value cannot help a model, and a
column with many missing values needs special handling.
""",
    5: """## Step 5 — Check duplicate rows, duplicate URLs and conflicting labels

Two different rows can describe the same URL. That matters because the same URL
could land in both the training and the test set and make the model look better
than it really is. We also check whether any URL appears with two different
labels, which would be a contradiction in the data.
""",
    6: """## Step 6 — Remove duplicate URLs and create the target column

We keep the first copy of each URL, so every URL appears exactly once. Then we
create `is_phish`:

- `is_phish = 1` when the original `label` is 0 (phishing)
- `is_phish = 0` when the original `label` is 1 (legitimate)

All later models predict `is_phish`, which keeps the meaning of a "high score"
consistent across the whole project.
""",
    7: """## Step 7 — Separate numeric features and look for constant columns

`text_cols` lists the text columns (`URL`, `Domain`, `TLD`, `Title`). `num_cols`
lists every numeric column except the label columns, because those are the
candidate model inputs. Constant columns are reported separately: they contain
no information and can be dropped without changing a model.
""",
    8: """## Step 8 — Check the class balance

We print the proportion of each class and draw a bar chart. A roughly balanced
dataset means plain accuracy is meaningful, but we still report phishing recall,
precision and ROC-AUC later because the cost of missing a phishing site is
different from the cost of a false alarm.
""",
    9: """## Step 9 — Build the data dictionary and flag leakage risk

Not every column can be computed from a URL string. Some describe the web page
behind the URL, and some may have been produced with knowledge of the label.

We record for every column:

- `url_computable` — can it be calculated from the URL text alone?
- `use` — keep it, use it only as text, treat it as a leakage suspect, or treat
  it as the target.
- `meaning` — an empty column ready for human notes.

The 19 columns in `group_a` are the **URL-only features**. They are the safest
features for a real scanner because they need nothing except the URL text.
`URLSimilarityIndex` is marked as a leakage suspect and will be tested below.
The finished dictionary is saved as `data_dictionary.csv`.
""",
    10: """## Step 10 — Compare feature averages by class and draw histograms

`groupby(label).mean()` shows how the average URL-only feature differs between
phishing and legitimate URLs. The four histograms use a 50,000-row sample so the
plot stays readable; each class is normalised separately, which lets us compare
shapes rather than raw counts.

These plots describe the data. They do not prove that a feature causes phishing.
""",
    11: """## Step 11 — Correlation heatmap and highly correlated pairs

The heatmap shows how strongly numeric features move together. We also print
every pair whose absolute correlation is above 0.9. Highly correlated features
carry almost the same information, so a model may not need all of them. This
motivates Sara's feature-selection work in the next part.
""",
    12: """## Step 12 — Hypothesis test: are phishing URLs longer?

We compare URL length for the two classes with the **Mann–Whitney U test**. This
is a non-parametric test, so it does not assume that URL lengths follow a normal
distribution.

The p-value says whether the difference is statistically significant. The effect
size `U / (n_phishing × n_legitimate)` says how large the difference is. With
more than 200,000 rows a tiny difference can produce a very small p-value, so the
effect size is the more useful number for a presentation.
""",
    13: """## Step 13 — Leakage scan: test every feature on its own

For each numeric feature we train a very small decision tree (depth 3) using only
that feature and measure 5-fold cross-validated ROC-AUC on a 50,000-row sample.
A feature that scores above 0.95 by itself is suspicious: it may contain
information that would not be available for a brand-new URL. The list of
`suspects` is passed to the next step.
""",
    14: """## Step 14 — Does removing the suspects hurt performance?

We compare four feature sets with the same small decision tree:

1. all numeric features,
2. all numeric features except `URLSimilarityIndex`,
3. all numeric features except every leakage suspect,
4. only the 19 URL-only features.

If a suspect can be removed with almost no loss in ROC-AUC, it was not adding
unique signal. The URL-only score is the important one for a deployable scanner.
""",
    15: """## Step 15 — Is `IsHTTPS` a shortcut?

In this dataset every legitimate URL uses HTTPS, so `IsHTTPS` may simply identify
the class instead of describing suspicious behaviour. We compare the URL-only
score with and without that single column. This is a useful warning for the
report: a model can be accurate for the wrong reason.
""",
    16: """## Step 16 — Honest train/test split and baseline models

We hold out 20% of the cleaned rows for testing and train on the other 80%. The
split is **stratified**, so both parts keep the same phishing/legitimate ratio.

The helper function `evaluate` fits a model, predicts the test rows and prints:

- precision, recall and F1 for both classes,
- the confusion matrix,
- ROC-AUC.

We try a decision tree and Gaussian Naive Bayes on all features, on the no-suspect
features and on the URL-only features. These are deliberately simple baselines;
Sara's part compares stronger models on the same kind of data.
""",
    17: """## Step 17 — Save the cleaned data and diagnostic files

`clean_data.csv` is the main handoff file: one row per unique URL with the cleaned
columns and `is_phish`. We also save the leakage scan and a 5,000-row sample that
is small enough to share or open quickly.

In Colab these files are written to the current working directory (usually
`/content`). No local path from the author's computer is used.
""",
}

AYESHA_SUMMARY = """## Part 1 summary — what Ayesha hands to the team

- The raw PhiUSIIL data has **235,795 rows and 55 columns**, with no missing values.
- **425 duplicate URL rows** are removed, leaving **235,370 unique URLs**.
- No URL has conflicting labels, so the cleaning decision is unambiguous.
- The cleaned data contains **100,520 phishing URLs (42.7%)** and
  **134,850 legitimate URLs (57.3%)**.
- `group_a` contains the **19 URL-only features** that a real scanner can compute
  without opening a link.
- `URLSimilarityIndex` and `IsHTTPS` are investigated as possible shortcuts.
- Baseline models are trained and measured on an 80/20 stratified split.

**Handoff:** `df_clean`, `group_a`, `num_cols`, `no_suspect`, `train`, `test` and
the saved CSV files are ready for Sara's mining work.
"""

AYESHA_HANDOFF_SHORT = """## Part 1 summary — handoff from Ayesha

- 235,795 raw rows and 55 columns; no missing values.
- 425 duplicate URL rows removed, leaving 235,370 unique URLs.
- 100,520 phishing (42.7%) and 134,850 legitimate (57.3%) URLs.
- `group_a` = 19 URL-only features; `no_suspect` = 43 numeric features.
- `df_clean`, `train`, `test` and the saved CSV files are ready for mining.
"""

# ---------------------------------------------------------------------------
# Sara explanations
# ---------------------------------------------------------------------------
SARA_PART = """# Part 2 — Sara Ilyas (Mining Lead)

Sara starts from Ayesha's cleaned DataFrame. Nothing above this line needs to be
changed; run Part 1 first so that `df_clean`, `group_a`, `no_suspect`, `ev_data`
and the helper functions exist.

## What this part covers

| Step | Question | Main output |
|---|---|---|
| 1 | Which rows are used for ranking, and which for evaluation? | two disjoint 50k samples |
| 2 | Which features matter most? | `results/feature_ranking.csv` |
| 3 | How few features are enough? | `results/topk_curve.csv` |
| 4 | Which model and feature set works best? | `results/model_comparison.csv` |
| 5 | Are the scores inflated by leakage? | `results/leakage_check.csv` |
| 6–7 | What kinds of phishing URLs exist? | cluster profiles and PCA plot |
| 8 | How do hyper-parameters change the result? | `results/tuning.csv` |
| 9 | What do the errors look like? | confusion matrix, ROC, missed URLs |
| 10 | Does scaling change Naive Bayes? | scaling check |
| 11–12 | Which model is saved for the app? | `models/url_only_gb.joblib` |

### Key variables used in this part

| Variable | Meaning |
|---|---|
| `FEATS` | the 43 numeric features left after removing leakage suspects |
| `fs_data` | 50,000 rows used only to rank features |
| `ev_data` | 50,000 different rows used only to evaluate models |
| `cv5` | stratified 5-fold cross-validation splitter |
| `ranking` | table of the three feature rankings and their average |
| `K_BEST`, `K_URL` | chosen number of features for the all-feature and URL-only pools |
| `TOP_FEATS`, `URL_TOP_FEATS` | the chosen feature lists |
| `comparison` | model × feature-set result table |
| `profile` | average feature values and examples for each K-means cluster |

> **Important:** the ranking sample and the evaluation sample are different rows.
> This prevents feature selection from peeking at the rows used to report scores.
"""

SARA_STEPS = {
    19: """## Step 1 — Imports, result folder and two separate samples

We import the extra mining tools and create `results/`, the folder used for every
table and figure in this part.

Two samples are created:

- `fs_data` — 50,000 rows used **only** to rank features.
- `ev_data` — 50,000 different rows used **only** to evaluate models.

Because the two samples do not overlap, a feature cannot be chosen because it
happens to fit the evaluation rows. `FEATS = no_suspect` is the 43-feature pool
that remains after Ayesha removed the leakage suspects. `cv5` is the stratified
5-fold splitter used throughout.
""",
    20: """## Step 2 — Rank features with three different methods

A single importance measure can be misleading, so we combine three:

1. **Mutual information** — how much information a feature shares with the label.
2. **Chi-square** — a classical test for categorical targets; the features are
   first scaled to 0–1 because chi-square requires non-negative values.
3. **Random-forest importance** — how much each feature reduces impurity in a
   forest of 100 trees.

Each method produces its own ranking. We average the three ranks and sort by the
average, which is more stable than trusting one method. The result is saved as
`results/feature_ranking.csv`.
""",
    21: """## Step 3 — How few features are enough?

We train a random forest on the top `k` features for several values of `k`, once
for all 43 features and once for the 19 URL-only features. For each `k` we record
5-fold cross-validated ROC-AUC and phishing recall.

The code then chooses the **smallest `k` whose ROC-AUC is within 0.001 of the
best score**. This is a simple, defensible rule: it keeps almost all of the
performance while using as few features as possible. The chosen lists are stored
in `TOP_FEATS` and `URL_TOP_FEATS` for the model comparison.
""",
    22: """## Step 4 — Compare models and feature sets with 5-fold cross-validation

We compare four model families:

- a depth-5 decision tree (baseline),
- Gaussian Naive Bayes (baseline),
- a 100-tree random forest,
- histogram gradient boosting.

Each is tried on four feature sets: all 43 features, the top `K_BEST` features,
the 19 URL-only features, and the top `K_URL` URL-only features.

The scaler is placed **inside a pipeline**, so it is fitted only on the training
folds of each cross-validation split. This avoids a common mistake where scaling
uses information from the test fold.

The support-vector machine is slow, so it is trained on a separate 10,000-row
sample; the table records the sample size. Besides ROC-AUC, we report missed
phishing URLs and false alarms per 1,000 URLs, which are easier to explain to a
non-technical audience.
""",
    23: """## Step 5 — Explicit leakage check

A normal random split can put two URLs from the same website in both the training
and the test fold. The model may then memorise the domain instead of learning a
general pattern.

We compare two validation schemes:

- **normal 5-fold CV** — rows are split randomly.
- **domain-grouped 5-fold CV** — all rows from one domain stay in the same fold.

If the grouped score is much lower, the normal score was partly inflated by
domain memorisation. We run this check for several feature sets, including the
full 50 numeric features, the 43 no-suspect features and the URL-only sets.
""",
    24: """## Step 6 — K-means clustering of phishing URLs

This is unsupervised learning: we do not use the labels to form the clusters. We
take only the phishing rows, standardise the 19 URL-only features, and clip
extreme values to ±3 so a few outliers do not dominate the distance calculation.

We try `k = 2 ... 8` and record inertia and silhouette score. The silhouette score
measures how well separated the clusters are. The best `k` is chosen from the
silhouette score, with a safe fallback if the sample is too small to compute it.

The final clusters are profiled with average feature values, common TLDs and two
example URLs per cluster. A PCA projection gives a two-dimensional picture. The
example URLs are **printed as text only and are never opened**.
""",
    25: """## Step 7 — Name the clusters and package the results

The cluster numbers from K-means are arbitrary: a rerun can swap cluster 0 and
cluster 1. To avoid attaching the wrong name, the code first checks that the
cluster sizes match the recorded run. If they match, the descriptive names are
added; if not, it prints a warning instead of silently mislabelling the clusters.

Finally, the whole `results/` folder is zipped so it can be downloaded or shared.
""",
    26: """## Step 8 — Parameter effects on the URL-only features

A model can look good because of a lucky default setting. Here we vary the most
important hyper-parameters:

- random forest: number of trees and maximum depth,
- gradient boosting: learning rate and number of iterations,
- SVM: the `C` regularisation value (on the 10,000-row sample).

Every setting is scored with the same 5-fold CV and the same URL-only features, so
the comparison is fair. The table is saved as `results/tuning.csv`.
""",
    27: """## Step 9 — Confusion matrix, ROC curve and error analysis

We generate **out-of-fold** predictions: each row is predicted by a model that did
not see it during training. That is the closest we can get to honest test
predictions without touching the final test set.

The confusion matrix shows how many legitimate and phishing URLs are classified
correctly. The ROC curve shows the trade-off between catching phishing and
raising false alarms. We then save the phishing URLs that the model missed so we
can inspect their text patterns. They are stored as text only; never open them.
""",
    28: """## Step 10 — Does scaling change Naive Bayes?

Gaussian Naive Bayes assumes that each feature is normally distributed. It is
sometimes said that scaling does not matter for Naive Bayes, but scaling can still
change the result when features have very different units. We compare the same
model with and without `StandardScaler` on the 43-feature set.
""",
    29: """## Step 11 — Save the URL-only model for the app

We train the final mining model on **all** cleaned rows, not just the 50,000-row
evaluation sample. The model is a pipeline of `StandardScaler` and histogram
gradient boosting using the 19 URL-only features.

Two files are saved:

- `models/url_only_gb.joblib` — the trained pipeline.
- `models/url_only_features.json` — the exact feature order, so the app builds
  the input columns in the same order.

This is the model Sara hands over. Hassaan's part later compares it with a
URL-text ensemble and chooses the bundle that is deployed.
""",
    30: """## Step 12 — Record library versions

The saved model must be loaded with compatible library versions. Printing the
versions here makes the environment reproducible and helps diagnose a loading
error later.
""",
}

SARA_SUMMARY = """## Part 2 summary — what Sara hands to the team

- Two disjoint 50,000-row samples are used: one for feature ranking, one for
  evaluation.
- Three ranking methods are combined into one stable feature ranking.
- The top-k curve identifies a small feature set that keeps almost all of the
  ROC-AUC.
- Random forest and gradient boosting clearly outperform the simple baselines.
- Domain-grouped cross-validation is used to check whether random splits inflate
  the scores.
- Phishing URLs form distinct clusters that can be described in plain language.
- Hyper-parameter and scaling checks make the model choice defensible.
- `models/url_only_gb.joblib` is saved with its feature list for the product.

**Handoff:** the comparison tables, cluster profiles, tuning results and the saved
URL-only model are ready for Hassaan's product work.
"""

# ---------------------------------------------------------------------------
# Hassaan explanations
# ---------------------------------------------------------------------------
HASSAAN_PART = """# Part 3 — Hassaan Adil (Product Lead)

Hassaan turns the mining results into a product. The key idea is that the scanner
uses **URL text only**: it never opens, downloads or visits a link. That makes the
tool safe to run on a suspicious URL and easy to deploy.

## What this part covers

| Step | Work | Output |
|---|---|---|
| 1 | Imports and product folders | `product/` structure |
| 2 | Write the shared URL feature module | `product/url_features.py` |
| 3–5 | Test and validate the 33 URL-text features | sanity tables |
| 6 | Describe the features and save a dashboard sample | `product/data/sample_urls.csv` |
| 7 | Rank the new features on Sara's evaluation rows | feature ranking |
| 8–9 | Compare feature, text and combined models | `url_model_comparison.csv` |
| 10 | Measure how much the URL "shape" helps | `shortcut_check.csv` |
| 11 | Choose the scoring rule and thresholds | `threshold_table.csv` |
| 12 | Confusion matrix, ROC and error examples | figures and CSV |
| 13 | Robustness to URL transformations | `robustness_table.csv` |
| 14 | Train the final bundle | `phishguard_bundle.joblib` |
| 15–16 | Load, score and explain real URLs | live predictions |
| 17–21 | Write and package the Streamlit app | `product/app.py` |

### Key variables used in this part

| Variable | Meaning |
|---|---|
| `feat` | the 33 URL-text features for every cleaned URL |
| `y_all` | the target for every cleaned URL (1 = phishing) |
| `X_feat`, `X_url` | the evaluation rows in feature form and text form |
| `y_ev` | the evaluation labels, identical to Sara's rows |
| `oof` | out-of-fold probability for each model |
| `USE` | the scoring rule chosen by ROC-AUC (`features`, `tfidf` or `both`) |
| `final_feat`, `final_text` | models trained on all cleaned rows |
| `bundle` | one file containing both models and the explanation metadata |
| `final_oof` | out-of-fold scores of the chosen rule, used for the final figures |

> **Run Parts 1 and 2 first.** Hassaan's comparison step reads
> `results/model_comparison.csv`, which Sara creates.
"""

HASSAAN_STEPS = {
    31: """## Step 1 — Imports and product folder structure

We import the modelling and text tools, then create the folders used by the app:

- `product/models/` — the saved bundle and config.
- `product/results/` — comparison tables and figures.
- `product/data/` — the dashboard sample.
- `product/tests/` — space for checks.

Creating folders with `os.makedirs(..., exist_ok=True)` is safe to rerun: it does
nothing if the folder already exists.
""",
    32: """## Step 2 — Write the shared URL feature module

This cell uses the notebook magic `%%writefile product/url_features.py`. It writes
the cell body to a real Python file, so the **same** feature code can be imported
by the notebook and by the Streamlit app.

The module implements 33 features that can be computed from the URL string alone:

- length and character counts,
- domain and sub-domain structure,
- digits, special characters and encoded characters,
- query and path information,
- simple risk signals such as suspicious words, shorteners and IP-address hosts.

It also contains the scoring and explanation helpers used later. Nothing in this
file opens a URL or makes a network request.
""",
    33: """## Step 3 — Quick test of the feature code

We import the freshly written module and compute features for three very different
URLs: a normal site, a long look-alike login URL and an IP-address URL. Displaying
selected features as a table makes it easy to check that the values are sensible
before running the code on 235,000 rows.
""",
    34: """## Step 4 — Compute the 33 features for every cleaned URL

`features_table` applies the same function to every URL in `df_clean`. The result
`feat` has one row per URL and one column per feature. `y_all` is the matching
target vector (`1 = phishing`, `0 = legitimate`).

This is the feature matrix used by the product models. The timer is printed so we
know how long a full scan takes.
""",
    35: """## Step 5 — Cross-check the new features against the dataset columns

Several of our features have a direct equivalent in the original dataset (for
example `url_length` and `URLLength`). We compare them with two numbers:

- **exact match percentage** — how often the two values are identical,
- **correlation** — how closely they move together.

This is a sanity check on our implementation. A low match would mean a parsing
bug, not a modelling result.
""",
    36: """## Step 6 — Describe the features by class and save a dashboard sample

We show the average feature value for legitimate and phishing URLs. The four
histograms compare the distributions of URL length, digit count, sub-domain count
and special-character ratio. The top 1% of each feature is clipped so a few
extreme URLs do not squash the plot.

We also save a stratified 5,000-row sample with URLs, features and labels. The
Streamlit dashboard uses this real sample instead of inventing numbers.
""",
    37: """## Step 7 — Use exactly the same evaluation rows as Sara

To compare fairly, Hassaan's models must be scored on the same rows Sara used.
`ev_data.index` gives those row positions, and we select the matching rows from
`feat` and the URL text.

We then rank the 33 new features with mutual information, the same measure Sara
used. This shows which URL-text traits carry the most signal. The ranking is saved
for the report.
""",
    38: """## Step 8 — Cross-validate the feature, text and combined models

We define two model builders:

- **feature model** — histogram gradient boosting on the 33 numeric URL features.
- **text model** — character n-gram TF-IDF followed by logistic regression. The
  character n-grams let the model learn suspicious fragments such as `login`,
  `verify` or a long random token.

Five variants are scored with the same 5-fold split:

1. feature model,
2. feature model without `is_https` (to test the shortcut),
3. text model,
4. text model without the scheme (`http://` / `https://`),
5. the average of the feature and text probabilities.

`score_table` reports ROC-AUC, precision, recall, F1, missed phishing per 1,000
and false alarms per 1,000. The comparison is saved as a CSV.
""",
    39: """## Step 9 — Put the new models next to Sara's models

This table reads Sara's `results/model_comparison.csv` and places her random
forest and gradient-boosting results beside Hassaan's URL-text models. The `who`
column makes ownership explicit.

The comparison is descriptive: the models use different feature sets and, for the
SVM, a smaller sample, so the table explains the progression from mining to
product rather than declaring a single winner.
""",
    40: """## Step 10 — How much of the score comes from the URL "shape"?

PhiUSIIL has a strong pattern: almost every legitimate URL looks like
`https://www.name` with nothing after the domain. A model can therefore learn the
shape of the URL instead of learning phishing behaviour.

We measure this in three ways:

1. **Template share** — what percentage of each class has each shape trait.
2. **Three URL versions** — full URL, URL without scheme/www/trailing slash, and
   host only. If the score survives when the shape is removed, the model is
   learning more than the template.
3. **Mimic recall** — among phishing URLs that copy the legitimate shape, how many
   are still caught?

This is an honest limitation analysis, not a performance claim.
""",
    41: """## Step 11 — Choose the scoring rule and inspect thresholds

We compare the ROC-AUC of the feature model, the text model and their average. The
best rule is stored in `USE`; the app will use the same rule, so the notebook and
the product cannot drift apart.

The threshold table shows what happens at different cut-offs. A lower threshold
catches more phishing but raises more false alarms. This is the trade-off a real
security team would choose based on its risk tolerance.
""",
    42: """## Step 12 — Confusion matrix, ROC curve and the actual mistakes

We apply a 0.5 cut-off to the out-of-fold scores and draw the confusion matrix and
ROC curve. We then list the URLs the model got wrong, split into "missed phishing"
and "false alarm".

Looking at real mistakes is more useful than a single accuracy number: it shows
which URL patterns are genuinely hard. The examples are stored as text only.
""",
    43: """## Step 13 — Robustness to common URL transformations

Attackers change URLs to evade scanners. We test nine transformations:

- force HTTPS,
- remove the path and query (homepage only),
- add `www.`,
- add extra sub-domains,
- replace `o`/`l` with `0`/`1` in the domain (homoglyphs),
- add a random query,
- toggle a trailing slash,
- replace the URL with a shortener.

For each change we report how many phishing URLs are still caught and how many
legitimate URLs are wrongly flagged. A good scanner should not collapse when a
single harmless change is made.
""",
    44: """## Step 14 — Train the final models and save the deployable bundle

Now that the scoring rule and features are fixed, we train on **all** cleaned rows:

- the feature model on the 33 URL features,
- the text model on the raw URL strings.

The bundle stores both models, the chosen scoring rule, the feature order and the
median legitimate feature values used by the explanation helper. Saving everything
in one `joblib` file means the app loads one artifact and cannot mix versions.

`config.json` stores the chosen rule and the low/medium/high thresholds. This is
the bundle produced by this notebook; the repository's final production artifact
is described at the end of the notebook.
""",
    45: """## Step 15 — Load the saved bundle and score real URLs

We reload the bundle from disk, exactly as the app does, and score four examples:
a normal site, a look-alike login URL, an IP-address login page and a GitHub page.

The output also explains the second URL: which features pushed the score up or
down, compared with a typical legitimate URL. Finally, `template_notes` warns when
a URL does not look like the legitimate URLs in the training data. In the saved
output the GitHub deep link is flagged as high risk, which is exactly the template
limitation explained in Step 16.
""",
    46: """## Step 16 — Sanity check on 16 well-known sites

We score a hand-picked list of real, well-known websites. This is **not** a
benchmark: the list is small and deliberately easy, and the output is kept
exactly as the original run produced it.

The result also makes the main limitation visible. Bare home pages such as
`google.com`, `microsoft.com` and `apple.com` score LOW, but deep links such as
a GitHub repository, a Wikipedia article or a YouTube watch page are often
flagged HIGH. The reason is the PhiUSIIL template: legitimate training URLs were
bare `https://www.name` pages, so a path or query looks unusual to the model.

The table is saved as `product/results/realworld_sanity.csv` and is discussed as
a limitation, not presented as a success rate.
""",
    47: """## Step 17 — Write the Streamlit application

`%%writefile product/app.py` writes the product interface to a real file. The app
has four tabs:

- **Check a URL** — paste a URL and get a risk score with an explanation.
- **Dashboard** — real sample statistics and charts.
- **Cluster explorer** — Sara's phishing clusters.
- **About** — model card, limitations and safety notes.

The app imports the same `url_features.py` module, so the notebook and the product
compute features in exactly the same way. It only reads the URL as text.
""",
    48: """## Step 18 — Pin the app requirements

The saved model contains scikit-learn objects, and those objects must be loaded
with a compatible scikit-learn version. The requirements file pins the versions
used in this project so the app behaves the same on another machine.

`streamlit` is left with a minimum version because the UI works with newer
releases; the modelling libraries are pinned exactly.
""",
    49: """## Step 19 — Check that the app has every file it needs

Before launching the app, we verify that each required file exists: the app code,
the feature module, the model bundle, the dashboard sample and the result tables.
A missing file is reported as `MISSING` instead of producing a confusing error
inside Streamlit.
""",
    50: """## Step 20 — Generate Markdown tables for the report

The report needs the same numbers as the notebook. This small helper converts the
main result tables into Markdown so they can be pasted into the report without
retyping values. Copying the output avoids transcription mistakes.
""",
    51: """## Step 21 — Package the product files

We zip the `product/` folder so it can be submitted or shared as one file. In
Google Colab the zip is also offered as a download. The download is wrapped in a
`try/except` block, so the notebook still finishes normally in a local Jupyter
environment where `google.colab` is not available.
""",
}

FINAL_SUMMARY = """# Project summary

PhishGuard is an end-to-end phishing URL detector built from the PhiUSIIL dataset.

| Stage | Owner | Main result |
|---|---|---|
| Data | Ayesha Alam | Cleaned 235,370 unique URLs, audited leakage, built baselines |
| Mining | Sara Ilyas | Ranked features, compared models, checked leakage, clustered phishing URLs |
| Product | Hassaan Adil | URL-text models, explanations, robustness study, Streamlit app |

## What this notebook builds

The notebook's product bundle combines:

- histogram gradient boosting on **33 URL-text features**, and
- character `(2,4)` TF-IDF with logistic regression on the raw URL string.

Their probabilities are combined according to the rule chosen in Step 11: the app
uses the feature model, the text model, or their average, whichever had the best
ROC-AUC. The bundle is saved in `product/models/` and is what the app in this
notebook loads.

## The repository's final deployed model

After this notebook, the production artifact in `models/` was refined further:

- **45** URL-text features (the original 33 plus path, host, brand and token
  features),
- character `(3,5)` TF-IDF,
- mean of the feature-model and text-model probabilities,
- isotonic calibration fitted on the validation partition,
- an F2-selected threshold of **0.09**.

On the held-out test set (35,306 URLs) it reaches **99.65% accuracy**,
**0.9987 ROC-AUC** and **0.9987 PR-AUC**. These numbers come from
`results/metrics/final_test_metrics.json`; they are not recalculated or invented
in this notebook. The deployed bundle is `models/phishguard_bundle.joblib` and
the Streamlit interface in `app/` uses it.

## Limitations to state in the presentation

- PhiUSIIL legitimate URLs follow a strong `https://www.name` template, so the
  model can learn URL shape as well as phishing behaviour.
- Deep links and URLs with paths or queries are harder than bare home pages.
- A URL scanner cannot see page content, JavaScript or redirects.
- The tool is a decision aid, not a guarantee.

## Safety

Every URL in this project is handled as **text only**. The notebooks and the app
never open, request or visit a URL.
"""

# ---------------------------------------------------------------------------
# Build the three notebooks
# ---------------------------------------------------------------------------
OUT.mkdir(exist_ok=True)

# Combine the part heading with the first step explanation so both appear
# before the first code cell of that part.
ayesha_before = dict(AYESHA_STEPS)
ayesha_before[1] = AYESHA_PART + "\n\n" + AYESHA_STEPS[1]

hassaan_before = dict(HASSAAN_STEPS)
hassaan_before[31] = HASSAAN_PART + "\n\n" + HASSAAN_STEPS[31]

# 1. Ayesha only
build(
    source_name="02_data_lead.ipynb",
    output_name="ayesha.ipynb",
    replace={0: AYESHA_TITLE},
    before=ayesha_before,
    after={17: AYESHA_SUMMARY},
)

# 2. Ayesha + Sara
build(
    source_name="03_mining_lead.ipynb",
    output_name="sara_mining_work.ipynb",
    replace={0: CUMULATIVE_TITLE_2, 18: SARA_PART},
    before={**ayesha_before, **SARA_STEPS},
    after={17: AYESHA_HANDOFF_SHORT, 30: SARA_SUMMARY},
)

# 3. Ayesha + Sara + Hassaan
build(
    source_name="product_lead.ipynb",
    output_name="product.ipynb",
    replace={0: CUMULATIVE_TITLE_3, 18: SARA_PART},
    before={**ayesha_before, **SARA_STEPS, **hassaan_before},
    after={17: AYESHA_HANDOFF_SHORT, 30: SARA_SUMMARY, 51: FINAL_SUMMARY},
)
