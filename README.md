# AMID - Adaptive Mutual Information Diagnostics

A Python library for diagnosing machine learning model weaknesses using geometry and mutual information scoring.

## Overview

AMID helps you understand **where** and **why** your machine learning models fail by analyzing the data space through two complementary lenses:

1. **Geometry (CARF)**: How typical or unusual each sample is in the feature space
2. **Mutual Information (RF-MI)**: How predictable the target is from the features locally

By combining these perspectives, AMID identifies regions where models struggle and provides actionable insights for improvement.

## Installation

```bash
pip install amid-1.0.0-cp313-cp313-win_amd64.whl
```

### Dependencies
- Python >= 3.8
- numpy >= 1.20.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- scipy >= 1.7.0
- matplotlib >= 3.4.0

## Methodology

### The AMID Framework

AMID partitions your data into a 2D grid based on two scores:

```
                    Mutual Information Score
                    Low            High
                ┌─────────────┬─────────────┐
           High │  Very Hard  │   Hard      │
Geometry        │  (rare +    │  (rare but  │
Score           │   noisy)    │  learnable) │
                ├─────────────┼─────────────┤
           Low  │    Hard     │    Easy     │
                │  (common    │  (common +  │
                │   + noisy)  │   clear)    │
                └─────────────┴─────────────┘
```

### Score Interpretation

| Score | Low Value | High Value |
|-------|-----------|------------|
| **Geometry** | Typical, dense region | Unusual, sparse region (outliers) |
| **Mutual Information** | Weak feature-target relationship | Strong feature-target relationship |

### Component Details

#### CARF (Conditional Adversarial Random Forest)
- Unsupervised density estimation using random forests
- Identifies samples in sparse/unusual regions of feature space
- High scores indicate potential coverage gaps in training data

#### RF-MI (Random Forest Mutual Information)
- Estimates local mutual information between features and target
- Uses cross-validated random forest to avoid leakage
- Low scores indicate regions where features don't discriminate well

## Quick Start

```python
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# AMID imports
from amid import CARF, RFMIClassifier, amid_split_classification
from amid import compute_region_stats, find_weak_regions_from_stats
from amid import plot_region_heatmaps_side_by_side, rank_features_by_js

# 1. Load your data
data = fetch_openml(name="vehicle", version=1, as_frame=True)
X = data.data
y = LabelEncoder().fit_transform(data.target)

# 2. Compute AMID scores
carf = CARF(n_estimators=150, max_depth=10, random_state=42)
carf.fit(X)
g_scores = carf.score_dataframe(X)

rfmi = RFMIClassifier(n_estimators=200, random_state=42)
m_scores, feature_mi = rfmi.fit_scores(X, y)

# 3. Create AMID-stratified split
idx = amid_split_classification(
    X, y, g_scores, m_scores,
    bins=8,
    fractions={"train": 0.7, "val": 0.15, "test": 0.15}
)

# 4. Train your model
model = XGBClassifier(max_depth=2, n_estimators=100)
model.fit(X.iloc[idx["train"]], y[idx["train"]])

# 5. Analyze regional performance
y_pred = model.predict(X.iloc[idx["test"]])
# ... see tutorial for full analysis
```

## API Reference

### Core Classes

#### `CARF(n_estimators=200, max_depth=12, min_samples_leaf=20, random_state=0, ...)`
Geometry scoring using Conditional Adversarial Random Forest.

**Methods:**
- `fit(X)`: Fit the CARF model on data
- `score_dataframe(X)`: Return geometry scores for each sample
- `score_points(X)`: Score encoded points directly

**Parameters:**
- `n_estimators`: Number of trees in the ensemble
- `max_depth`: Maximum depth of trees
- `min_samples_leaf`: Minimum samples required at leaf nodes
- `temperature`: Controls sampling diversity (higher = more diverse)
- `max_rounds`: Number of iterative refinement rounds

#### `RFMIClassifier(n_estimators=300, max_depth=None, min_samples_leaf=20, n_splits=5, random_state=0)`
Mutual information scoring for classification tasks.

**Methods:**
- `fit_scores(X, y)`: Returns (point_scores, feature_importances)

#### `RFMIRegressor(...)`
Same as RFMIClassifier but for regression tasks.

### Splitting Functions

#### `amid_split_classification(X, y, geom_scores, mi_scores, bins=10, fractions={"train": 0.7, "val": 0.15, "test": 0.15}, random_state=0)`
Stratified split that maintains distribution across AMID bins.

#### `amid_split_regression(...)`
Same for regression tasks (no class stratification).

### Diagnostic Functions

#### `compute_region_stats(y_true, geom_scores, mi_scores, bins=10, task="classification", metric="accuracy", y_pred=None, min_count=20, sample_mask=None)`
Compute performance metrics for each (geometry, MI) bin.

#### `find_weak_regions_from_stats(stats, metric, fraction=0.2, higher_is_better=True)`
Identify the worst-performing bins.

#### `extract_indices_of_regions(g_bins, m_bins, target_bins)`
Get sample indices belonging to specified bins.

#### `rank_features_by_js(X, weak_mask, bins=30)`
Rank features by Jensen-Shannon divergence between weak and normal regions.

### Visualization Functions

#### `plot_region_heatmaps_side_by_side(stats_a, stats_b, value, labels, bins=10, cmap="viridis", ...)`
Side-by-side heatmaps comparing two sets of regional stats (e.g., train vs test).

#### `plot_region_heatmap(stats, value, bins=10, ...)`
Single heatmap of regional performance.

#### `plot_feature_histograms(X, weak_mask, features, bins=30)`
Overlay histograms comparing feature distributions in weak vs normal regions.

### Utility Functions

#### `quantile_bins(values, q=10)`
Assign samples to quantile-based bins.

#### `ensure_dataframe(X, columns=None)`
Convert array to DataFrame if needed.

## Example Workflow

See `examples/vehicle_classification_tutorial.ipynb` for a complete walkthrough including:

1. Loading and exploring data
2. Computing AMID scores with visualizations
3. Training a model with proper regularization
4. Creating performance heatmaps (train vs test)
5. Identifying and analyzing weak regions
6. Feature divergence analysis
7. Actionable recommendations

## Interpreting Results

### Weak Region Analysis

When you identify weak regions, consider:

| Weak Region Type | Characteristics | Recommended Actions |
|-----------------|-----------------|---------------------|
| Low Geometry, Low MI | Common samples, noisy labels | Check for label errors, add features |
| Low Geometry, High MI | Common samples, clear patterns | Increase model capacity |
| High Geometry, Low MI | Rare samples, noisy | Accept limitations or collect more data |
| High Geometry, High MI | Rare but learnable | Oversample or augment training data |

### Feature Divergence

High Jensen-Shannon divergence indicates features that differ most between weak and normal regions. These are candidates for:
- Feature engineering
- Domain-specific preprocessing
- Targeted data collection

## Citation

If you use AMID in your research, please cite:

```
@software{amid2024,
  title={AMID: Adaptive Mutual Information Diagnostics for ML Models},
  year={2024},
  url={https://github.com/asudjianto-xml/amid}
}
```

## License

MIT License

## Contributing

Contributions are welcome! Please open an issue or pull request on GitHub.
