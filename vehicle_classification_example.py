"""
AMIF Classification Example: Vehicle Dataset with XGBoost (depth=2)
Demonstrates finding model weaknesses using geometry (CARF) and mutual information (RF-MI)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

from amif.carf import CARF
from amif.rf_mi import RFMIClassifier
from amif.split import amif_split_classification
from amif.diagnostics import (
    compute_region_stats,
    find_weak_regions_from_stats,
    extract_indices_of_regions,
    rank_features_by_js,
    plot_region_heatmap,
)
from amif.utils import quantile_bins


def main():
    print("=" * 60)
    print("AMIF Classification: Vehicle Silhouettes Dataset")
    print("Base Model: XGBoost (max_depth=2)")
    print("=" * 60)

    # 1. Load Vehicle dataset from OpenML
    print("\n[1] Loading Vehicle dataset from OpenML...")
    vehicle = fetch_openml(name="vehicle", version=1, as_frame=True, parser="auto")
    X = vehicle.data
    y_raw = vehicle.target

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    class_names = le.classes_

    print(f"    Dataset shape: {X.shape}")
    print(f"    Classes: {list(class_names)}")
    print(f"    Class distribution: {dict(zip(class_names, np.bincount(y)))}")

    # 2. Fit CARF for geometry scores
    print("\n[2] Fitting CARF (geometry scoring)...")
    carf = CARF(
        n_estimators=150,
        max_depth=10,
        min_samples_leaf=15,
        random_state=42,
        max_rounds=3,
        temperature=1.0
    )
    carf.fit(X)
    g_scores = carf.score_dataframe(X)
    print(f"    Geometry scores: min={g_scores.min():.2f}, max={g_scores.max():.2f}, mean={g_scores.mean():.2f}")

    # 3. Fit RF-MI for mutual information scores
    print("\n[3] Fitting RF-MI (mutual information scoring)...")
    rfmi = RFMIClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_leaf=10,
        n_splits=5,
        random_state=42
    )
    m_scores, feature_mi = rfmi.fit_scores(X, y)
    print(f"    MI scores: min={m_scores.min():.2f}, max={m_scores.max():.2f}, mean={m_scores.mean():.2f}")

    # Show top features by MI
    feature_ranking = pd.DataFrame({
        "feature": X.columns,
        "MI_importance": feature_mi
    }).sort_values("MI_importance", ascending=False)
    print("\n    Top 5 features by MI:")
    for _, row in feature_ranking.head(5).iterrows():
        print(f"      {row['feature']}: {row['MI_importance']:.1f}")

    # 4. AMIF-stratified split
    print("\n[4] Creating AMIF-stratified train/val/test split...")
    bins = 8
    idx = amif_split_classification(
        X, y, g_scores, m_scores,
        bins=bins,
        fractions={"train": 0.7, "val": 0.15, "test": 0.15},
        random_state=42
    )
    print(f"    Train: {len(idx['train'])}, Val: {len(idx['val'])}, Test: {len(idx['test'])}")

    # 5. Train XGBoost (depth=2) with regularization
    print("\n[5] Training XGBoost (max_depth=2) with regularization...")
    model = XGBClassifier(
        max_depth=2,
        n_estimators=50,
        learning_rate=0.1,
        random_state=42,
        eval_metric="mlogloss",
        reg_lambda=3.0,
        min_child_weight=10,
        subsample=0.6,
        colsample_bytree=0.6
    )
    model.fit(X.iloc[idx["train"]], y[idx["train"]])
    print(f"    Trees: {model.n_estimators}")

    # Predictions
    y_pred_train = model.predict(X.iloc[idx["train"]])
    y_pred_test = model.predict(X.iloc[idx["test"]])
    y_proba_test = model.predict_proba(X.iloc[idx["test"]])

    acc_train = accuracy_score(y[idx["train"]], y_pred_train)
    acc_test = accuracy_score(y[idx["test"]], y_pred_test)
    print(f"    Train accuracy: {acc_train:.3f}")
    print(f"    Test accuracy:  {acc_test:.3f}")

    # 6. Compute region-level performance
    print("\n[6] Computing per-region accuracy (Geometry x MI grid)...")

    # Create full prediction array (NaN for non-test)
    y_pred_full = np.full(len(X), np.nan)
    y_pred_full[idx["test"]] = y_pred_test

    # Create test mask
    test_mask = np.zeros(len(X), dtype=bool)
    test_mask[idx["test"]] = True

    stats = compute_region_stats(
        y_true=y,
        geom_scores=g_scores,
        mi_scores=m_scores,
        bins=bins,
        task="classification",
        metric="accuracy",
        y_pred=y_pred_full,
        min_count=5,
        sample_mask=test_mask
    )

    print(f"    Computed stats for {len(stats)} bins")
    print("\n    Region stats (sample):")
    print(stats.head(10).to_string(index=False))

    # 7. Find weak regions
    print("\n[7] Identifying weak regions (bottom 20% accuracy)...")
    weak_bins = find_weak_regions_from_stats(
        stats, metric="accuracy", fraction=0.2, higher_is_better=True
    )
    print(f"    Weak bins (g, m): {weak_bins}")

    if weak_bins:
        # Get indices of weak region samples
        g_bins = quantile_bins(g_scores, q=bins)
        m_bins = quantile_bins(m_scores, q=bins)
        weak_mask = extract_indices_of_regions(g_bins, m_bins, weak_bins)

        n_weak = weak_mask.sum()
        print(f"    Total samples in weak regions: {n_weak} ({100*n_weak/len(X):.1f}%)")

        # 8. Feature analysis: what distinguishes weak regions?
        print("\n[8] Feature divergence analysis (weak vs rest)...")
        js_ranking = rank_features_by_js(X, weak_mask, bins=25)
        print("\n    Top features distinguishing weak regions (by Jensen-Shannon):")
        print(js_ranking.head(10).to_string(index=False))

        # Show weak region class distribution
        weak_class_dist = pd.Series(y[weak_mask]).value_counts()
        print("\n    Class distribution in weak regions:")
        for cls_idx, count in weak_class_dist.items():
            print(f"      {class_names[cls_idx]}: {count}")

    # 9. Summary statistics by region
    print("\n[9] Performance summary by region type...")
    if not stats.empty:
        median_g = stats["g"].median()
        median_m = stats["m"].median()

        # Categorize regions
        stats["region_type"] = "typical"
        stats.loc[(stats["g"] >= median_g) & (stats["m"] < median_m), "region_type"] = "unusual+low_MI"
        stats.loc[(stats["g"] >= median_g) & (stats["m"] >= median_m), "region_type"] = "unusual+high_MI"
        stats.loc[(stats["g"] < median_g) & (stats["m"] < median_m), "region_type"] = "typical+low_MI"
        stats.loc[(stats["g"] < median_g) & (stats["m"] >= median_m), "region_type"] = "typical+high_MI"

        summary = stats.groupby("region_type").agg({
            "accuracy": ["mean", "std", "min"],
            "n": "sum"
        }).round(3)
        print(summary.to_string())

    # 10. Classification report on weak vs strong regions
    print("\n[10] Classification report comparison...")

    if weak_bins:
        # Test samples in weak regions
        weak_test_mask = weak_mask & test_mask
        strong_test_mask = (~weak_mask) & test_mask

        if weak_test_mask.sum() > 0:
            print("\n    WEAK REGIONS:")
            print(classification_report(
                y[weak_test_mask],
                y_pred_full[weak_test_mask].astype(int),
                labels=list(range(len(class_names))),
                target_names=class_names,
                zero_division=0
            ))

        if strong_test_mask.sum() > 0:
            print("    STRONG REGIONS:")
            print(classification_report(
                y[strong_test_mask],
                y_pred_full[strong_test_mask].astype(int),
                labels=list(range(len(class_names))),
                target_names=class_names,
                zero_division=0
            ))

    print("\n" + "=" * 60)
    print("AMIF Analysis Complete")
    print("=" * 60)


if __name__ == "__main__":
    main()
