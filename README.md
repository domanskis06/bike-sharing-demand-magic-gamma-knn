# Bike Sharing Demand & MAGIC Gamma Telescope k-NN

Two end-to-end scikit-learn case studies in one notebook:

1. **Bike sharing demand** — hourly rental prediction, temporal generalization, and demand-level classification on Capital Bikeshare data (Washington, D.C.).
2. **MAGIC gamma/hadron classification** — distance-based k-NN on Cherenkov telescope Hillas features, with scaling, metric/`k` selection, indexing benchmarks, and a curse-of-dimensionality experiment.

**Stack:** Python · pandas · NumPy · scikit-learn · matplotlib · statsmodels · Jupyter

Notebook: [`bike_sharing_and_magic_gamma_knn.ipynb`](bike_sharing_and_magic_gamma_knn.ipynb)

---

## Results at a glance

### Part 1 — Bike sharing demand

| Model | MAE (random 80/20) | MAE (train 2011 → test 2012) |
|---|---:|---:|
| Linear Regression | 105.1 | 130.9 |
| Decision Tree (`max_depth=5`) | 70.2 | 103.1 |
| Poisson GLM | 35.5 | 93.5 |
| Negative Binomial GLM | 38.2 | 91.7 |
| **Random Forest** | **28.2** | **88.8** |

- Hour (`hr`) dominates Random Forest importance (~0.61), followed by temperature (~0.14).
- A year-based split roughly triples MAE versus a random split: models that see both years look strong, but 2011→2012 exposes a level shift the forest cannot extrapolate.
- Demand tercile classification (low / medium / high) with Random Forest reaches **0.88 accuracy** on the held-out random split.

![Temporal demand patterns](assets/a1_temporal_patterns.png)

![Feature importance](assets/a1_feature_importance.png)

![2013-style extrapolation](assets/a1_2013_extrapolation.png)

### Part 2 — MAGIC gamma vs hadron

| Setup | Accuracy | ROC AUC |
|---|---:|---:|
| k-NN, raw features (`k=5`) | 0.808 | 0.845 |
| k-NN, `StandardScaler` (`k=5`) | 0.836 | 0.880 |
| **Manhattan k-NN (`k=31`, scaled)** | **0.838** | **0.907** |

- Classes are imbalanced (`g` ≈ 12.3k, `h` ≈ 6.7k). ROC AUC is the primary metric because mistaking background for signal is the costly error in Cherenkov imaging.
- Standardization changes the neighbor set of a query and lifts both accuracy and AUC.
- Across Euclidean / Manhattan / Chebyshev and `k ∈ {1…51}`, Manhattan with moderate `k` (~31) plateaus near **0.91 AUC**; `k=1` is unstable (~0.78).
- For this `d=10`, `k=31`, Manhattan setting, **brute-force queries beat kd-tree** across training sizes; a Euclidean `k=5` check narrows the gap but does not reverse it.
- Adding Gaussian noise features from `d=10` → `d=90` drops AUC to ~**0.78** and makes kd-tree queries much slower than brute force. PCA on the noisy data does **not** recover the original AUC.

![ROC AUC vs k](assets/a2_roc_auc_vs_k.png)

![Query time vs n / leaf size](assets/a2_query_time_vs_n_leaf.png)

![Curse of dimensionality](assets/a2_curse_of_dimensionality.png)

![PCA recovery check](assets/a2_pca_recovery.png)

---

## Problems

### Bike sharing

Predict hourly rental counts (`cnt`) from calendar and weather features. Extra questions:

- How much does a random train/test split overstate performance when demand grows between years?
- Can the same features support a coarse low/medium/high demand classifier?
- How do count GLMs (Poisson / NegBin) compare with tree ensembles?

### MAGIC telescope

Classify shower images as gamma (**signal**) or hadron (**background**) from 10 continuous Hillas parameters. Extra questions:

- How does feature scaling reshape nearest-neighbor geometry?
- Which distance and `k` trade off bias and variance under ROC AUC?
- When does a kd-tree help (or fail to help) versus brute force?
- What happens to quality and query time as dimension grows with pure noise?

---

## Method

### Part 1 pipeline

1. Drop leakage / index columns (`instant`, `casual`, `registered`) and redundant fields (`dteday`, `weekday`, `atemp`).
2. EDA on hourly patterns, working day vs weekend, weather, and year effects.
3. Two evaluation protocols: random 80/20 and train-on-2011 / test-on-2012.
4. Compare Linear Regression, shallow Decision Tree, Random Forest, Poisson GLM, NegBin GLM (MAE / RMSE).
5. Inspect Random Forest importances; classify demand terciles; check bias when projecting beyond the observed year range.

### Part 2 pipeline

1. Load MAGIC data; confirm no missing values; encode `g=1`, `h=0`.
2. Stratified 80/20 split; fit `StandardScaler` on train only.
3. Grid over metrics × `k`; select Manhattan, `k=31` on ROC AUC.
4. Time brute force vs `kd_tree` over training size and `leaf_size`; mini case study with Euclidean `k=5`.
5. Append noise dimensions; re-measure AUC and query time; attempt PCA recovery.

---

## Repository layout

```text
bike-sharing-demand-magic-gamma-knn/
├── README.md
├── requirements.txt
├── bike_sharing_and_magic_gamma_knn.ipynb
├── assets/                  # selected figures for this README
└── data/
    ├── hour.csv
    ├── magic04.data
    ├── bike_sharing_readme.txt
    └── magic_gamma_readme.txt
```

---

## How to run

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook bike_sharing_and_magic_gamma_knn.ipynb
```

Run all cells top to bottom. Paths assume the notebook is started from the repository root so `data/` resolves correctly.

---

## Data sources

- **Bike Sharing Dataset** — Fanaee-T & Gama (2013), Capital Bikeshare hourly aggregates. See `data/bike_sharing_readme.txt`.
- **MAGIC Gamma Telescope** — Bock et al. / UCI, Monte Carlo Cherenkov shower images. See `data/magic_gamma_readme.txt`.

---

## Design takeaways

- **Evaluation protocol matters more than the headline MAE.** Random splits mix years; a chronological split shows the Random Forest still wins among candidates, but absolute error jumps.
- **Distance models need scaled coordinates.** Without standardization, large-range Hillas features dominate neighborhoods.
- **Indexing is not free quality.** The best predictive setup (Manhattan, larger `k`) is not automatically the fastest spatial index in scikit-learn at moderate dimension.
- **Noise dimensions hurt both ranking quality and tree pruning.** PCA cannot undo isotropic noise that matches the scale of real features.

---

## Limitations

- Bike models use encoded categoricals as integers for the linear baseline on purpose; a stronger linear model would one-hot encode.
- MAGIC results are from one stratified split (no nested CV); the metric/`k` grid is exploratory.
- Timing numbers depend on hardware and scikit-learn’s kd-tree implementation; absolute seconds will vary.
- No production serving layer — this repo is an analysis notebook with reproducible experiments.
