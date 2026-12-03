import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (
    adjusted_rand_score,
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    precision_score,
    recall_score,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy import stats


MEASUREMENTS = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]


def get_column_names():
    names = ["id", "diagnosis"]
    for statistic in ("mean", "standard_error", "worst"):
        names.extend(f"{measurement}_{statistic}" for measurement in MEASUREMENTS)
    return names


def get_measurement_columns(data):
    return [
        column
        for column in data.select_dtypes(include=np.number).columns
        if column != "id"
    ]


def load_data(path):
    data = pd.read_csv(path, header=None, names=get_column_names())

    if data.shape[1] != 32:
        raise ValueError(
            f"Expected 32 columns, but found {data.shape[1]} in {path}"
        )
    if set(data["diagnosis"].dropna().unique()) - {"M", "B"}:
        raise ValueError("The diagnosis column contains values other than M or B")

    return data


def save_diagnosis_chart(data, output_dir):
    counts = data["diagnosis"].value_counts().reindex(["B", "M"])
    labels = ["Benign", "Malignant"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, counts.values, color=["#59A14F", "#E45756"])
    ax.set_title("Diagnosis Distribution")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Number of samples")
    ax.grid(axis="y", alpha=0.2)

    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            str(count),
            ha="center",
            va="bottom",
        )

    fig.tight_layout()
    fig.savefig(output_dir / "diagnosis_distribution.png", dpi=150)
    plt.close(fig)


def save_histogram(data, output_dir, column):
    values = data[column].dropna()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(values, bins=30, color="#4C78A8", edgecolor="white")
    ax.axvline(
        values.mean(),
        color="#E45756",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {values.mean():.2f}",
    )
    ax.axvline(
        values.median(),
        color="#59A14F",
        linestyle=":",
        linewidth=2,
        label=f"Median: {values.median():.2f}",
    )
    title = column.replace("_", " ").title()
    ax.set_title(f"Distribution of {title}")
    ax.set_xlabel(title)
    ax.set_ylabel("Number of samples")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_dir / f"{column}_histogram.png", dpi=150)
    plt.close(fig)


def save_feature_comparison(data, output_dir):
    mean_columns = [f"{measurement}_mean" for measurement in MEASUREMENTS]
    benign = data[data["diagnosis"] == "B"][mean_columns]
    malignant = data[data["diagnosis"] == "M"][mean_columns]

    # Compare the difference in class means as a percentage of the benign mean.
    benign_means = benign.mean()
    percentage_difference = (
        (malignant.mean() - benign_means) / benign_means.abs().replace(0, np.nan)
        * 100
    )
    ranked = percentage_difference.abs().sort_values(ascending=False).head(8)

    labels = [column.replace("_mean", "").replace("_", " ").title() for column in ranked.index]
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.barh(labels, ranked.values, color="#4C78A8")
    ax.invert_yaxis()
    ax.set_title("Largest Mean Differences by Diagnosis")
    ax.set_xlabel("Absolute difference between malignant and benign means (%)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "top_feature_differences.png", dpi=150)
    plt.close(fig)

    ranked_output = percentage_difference.loc[ranked.index].rename(
        "malignant_minus_benign_percent"
    )
    ranked_output.to_csv(output_dir / "top_feature_differences.csv")


def save_correlation_heatmap(data, output_dir):
    measurement_columns = get_measurement_columns(data)
    correlations = data[measurement_columns].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlations.columns)))
    ax.set_yticks(range(len(correlations.columns)))
    labels = [column.replace("_", " ") for column in correlations.columns]
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Correlation Between Cell Measurements")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def save_strongest_correlations(data, output_dir, top_n=10):
    measurement_columns = get_measurement_columns(data)
    correlations = data[measurement_columns].corr(method="pearson")
    row_indices, column_indices = np.triu_indices(len(measurement_columns), k=1)
    pairs = pd.DataFrame(
        {
            "feature_1": correlations.columns[row_indices],
            "feature_2": correlations.columns[column_indices],
            "pearson_r": correlations.to_numpy()[row_indices, column_indices],
        }
    )
    strongest = (
        pairs.assign(abs_pearson_r=pairs["pearson_r"].abs())
        .nlargest(top_n, "abs_pearson_r")
        .drop(columns="abs_pearson_r")
        .reset_index(drop=True)
    )
    strongest.to_csv(output_dir / "strongest_correlations.csv", index=False)
    return strongest


def save_correlation_diagnostics(data, strongest, output_dir, top_n=4):
    pairs = strongest.head(top_n)
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    for ax, pair in zip(axes.flat, pairs.itertuples(index=False)):
        x = data[pair.feature_1]
        y = data[pair.feature_2]
        ax.scatter(x, y, alpha=0.55, s=22, color="#4C78A8")
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(x.min(), x.max(), 100)
        ax.plot(line_x, slope * line_x + intercept, color="#E45756")
        ax.set_xlabel(pair.feature_1)
        ax.set_ylabel(pair.feature_2)
        ax.set_title(f"Pearson r = {pair.pearson_r:.3f}")
        ax.grid(alpha=0.2)

    for ax in list(axes.flat)[len(pairs):]:
        ax.set_visible(False)

    fig.suptitle("Scatterplots for strongest correlations")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_assumption_scatterplots.png", dpi=150)
    plt.close(fig)


def evaluate_cluster_stability(measurements, scaled, reference_labels, cluster_count):
    initialization_scores = []
    subsample_scores = []
    sample_size = int(0.8 * len(measurements))

    for seed in range(10):
        labels = KMeans(
            n_clusters=cluster_count,
            random_state=seed,
            n_init=10,
        ).fit_predict(scaled)
        initialization_scores.append(
            adjusted_rand_score(reference_labels, labels)
        )

        sample_indices = np.random.default_rng(seed).choice(
            len(measurements),
            size=sample_size,
            replace=False,
        )
        sample = measurements.iloc[sample_indices]
        sample_scaler = StandardScaler().fit(sample)
        sample_model = KMeans(
            n_clusters=cluster_count,
            random_state=seed,
            n_init=10,
        ).fit(sample_scaler.transform(sample))
        subsample_labels = sample_model.predict(sample_scaler.transform(measurements))
        subsample_scores.append(
            adjusted_rand_score(reference_labels, subsample_labels)
        )

    mean_features = [
        column for column in measurements.columns if column.endswith("_mean")
    ]
    mean_scaled = StandardScaler().fit_transform(measurements[mean_features])
    mean_labels = KMeans(
        n_clusters=cluster_count,
        random_state=42,
        n_init=10,
    ).fit_predict(mean_scaled)
    alternative_labels = AgglomerativeClustering(
        n_clusters=cluster_count
    ).fit_predict(scaled)

    return {
        "initialization_ari_mean": float(np.mean(initialization_scores)),
        "initialization_ari_min": float(np.min(initialization_scores)),
        "subsample_ari_mean": float(np.mean(subsample_scores)),
        "subsample_ari_min": float(np.min(subsample_scores)),
        "mean_features_ari": adjusted_rand_score(reference_labels, mean_labels),
        "agglomerative_ari": adjusted_rand_score(
            reference_labels, alternative_labels
        ),
    }


def save_kmeans_visualization(data, output_dir, max_clusters=8):
    features = get_measurement_columns(data)
    measurements = data[features].dropna()
    if len(measurements) < 3:
        raise ValueError("At least three complete rows are required for clustering")

    scaled = StandardScaler().fit_transform(measurements)
    best_model = None
    best_labels = None
    best_score = float("-inf")
    scores = []
    for cluster_count in range(2, min(max_clusters, len(measurements) - 1) + 1):
        model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
        labels = model.fit_predict(scaled)
        score = silhouette_score(scaled, labels)
        scores.append((cluster_count, score))
        if score > best_score:
            best_model = model
            best_labels = labels
            best_score = score

    fig, ax = plt.subplots(figsize=(8, 5))
    cluster_counts, silhouette_scores = zip(*scores)
    ax.plot(cluster_counts, silhouette_scores, marker="o", color="#4C78A8")
    ax.scatter(
        [best_model.n_clusters],
        [best_score],
        color="#E45756",
        s=90,
        zorder=3,
        label=f"Selected k={best_model.n_clusters}",
    )
    ax.set_xticks(cluster_counts)
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Average silhouette score")
    ax.set_title("K-means cluster-count check (higher is better)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "kmeans_silhouette_scores.png", dpi=150)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(scaled)
    centers = pca.transform(best_model.cluster_centers_)
    stability = evaluate_cluster_stability(
        measurements, scaled, best_labels, best_model.n_clusters
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = plt.get_cmap("tab10")
    cluster_sizes = np.bincount(best_labels, minlength=best_model.n_clusters)
    for cluster, size in enumerate(cluster_sizes):
        points = coordinates[best_labels == cluster]
        ax.scatter(
            points[:, 0],
            points[:, 1],
            s=24,
            alpha=0.65,
            color=colors(cluster),
            label=f"Cluster {cluster} (n={size})",
        )
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        s=180,
        color="black",
        edgecolor="white",
        linewidth=0.8,
        label="Cluster centers",
    )
    explained = pca.explained_variance_ratio_ * 100
    ax.set_xlabel(f"Principal component 1 ({explained[0]:.1f}% variance)")
    ax.set_ylabel(f"Principal component 2 ({explained[1]:.1f}% variance)")
    ax.set_title(
        f"K-means clusters (k={best_model.n_clusters}; "
        f"silhouette={best_score:.3f})"
    )
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "kmeans_clusters.png", dpi=150)
    plt.close(fig)

    return {
        "cluster_count": best_model.n_clusters,
        "silhouette_score": best_score,
        "cluster_sizes": cluster_sizes.tolist(),
        "feature_count": len(features),
        "row_count": len(measurements),
        "silhouette_scores": scores,
        "stability": stability,
    }


def save_regression_diagnostics(y_test, predictions, target_column, output_dir):
    residuals = y_test - predictions
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    actual_ax, residual_ax, qq_ax, spread_ax = axes.flat

    actual_ax.scatter(y_test, predictions, alpha=0.7, color="#4C78A8")
    limits = [
        min(y_test.min(), predictions.min()),
        max(y_test.max(), predictions.max()),
    ]
    actual_ax.plot(limits, limits, linestyle="--", color="#E45756")
    actual_ax.set_xlim(limits)
    actual_ax.set_ylim(limits)
    actual_ax.set_xlabel(f"Actual {target_column}")
    actual_ax.set_ylabel(f"Predicted {target_column}")
    actual_ax.set_title("Actual vs. predicted (test set)")
    actual_ax.grid(alpha=0.2)

    residual_ax.scatter(predictions, residuals, alpha=0.7, color="#59A14F")
    residual_ax.axhline(0, linestyle="--", color="#E45756")
    residual_ax.set_xlabel(f"Predicted {target_column}")
    residual_ax.set_ylabel("Prediction error (actual - predicted)")
    residual_ax.set_title("Test-set residuals")
    residual_ax.grid(alpha=0.2)

    stats.probplot(residuals, dist="norm", plot=qq_ax)
    qq_ax.set_title("Residual normal Q-Q plot")
    qq_ax.grid(alpha=0.2)

    spread_ax.scatter(
        predictions,
        np.sqrt(np.abs(residuals)),
        alpha=0.7,
        color="#59A14F",
    )
    spread_ax.set_xlabel(f"Predicted {target_column}")
    spread_ax.set_ylabel("Square root of absolute residual")
    spread_ax.set_title("Residual spread")
    spread_ax.grid(alpha=0.2)

    fig.suptitle(f"Linear regression diagnostics: {target_column}")
    fig.tight_layout()
    path = output_dir / f"{target_column}_regression_diagnostics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_group_comparison_plot(data, number_column, group_column, output_dir):
    groups = list(data.groupby(group_column, sort=True)[number_column])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.boxplot(
        [values.dropna() for _, values in groups],
        showmeans=True,
    )
    ax.set_xticks(
        range(1, len(groups) + 1),
        [str(name) for name, _ in groups],
    )
    ax.set_title(f"{number_column} distribution by {group_column}")
    ax.set_xlabel(group_column)
    ax.set_ylabel(number_column)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = output_dir / f"{number_column}_by_{group_column}_boxplot.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def compare_groups(data, number_column, group_column):
    if number_column not in get_measurement_columns(data):
        raise ValueError(f"'{number_column}' must be a numeric measurement column")
    if group_column not in data.columns:
        raise ValueError(f"Unknown group column '{group_column}'")

    comparison = data[[number_column, group_column]].dropna()
    grouped = list(comparison.groupby(group_column, sort=True)[number_column])
    if len(grouped) < 2:
        raise ValueError(
            f"At least two non-missing groups are required in '{group_column}'"
        )
    if any(len(values) < 2 for _, values in grouped):
        raise ValueError("Each group must have at least two numeric observations")

    summaries = [
        (name, len(values), values.mean(), values.std())
        for name, values in grouped
    ]
    if len(grouped) == 2:
        result = stats.ttest_ind(
            grouped[0][1], grouped[1][1], equal_var=False
        )
        test_name = "Welch's independent-samples t-test"
        statistic_name = "t"
        degrees_of_freedom = result.df
    else:
        result = stats.f_oneway(*(values for _, values in grouped))
        test_name = "One-way ANOVA"
        statistic_name = "F"
        degrees_of_freedom = (len(grouped) - 1, len(comparison) - len(grouped))

    return {
        "number_column": number_column,
        "group_column": group_column,
        "test_name": test_name,
        "statistic_name": statistic_name,
        "statistic": result.statistic,
        "p_value": result.pvalue,
        "degrees_of_freedom": degrees_of_freedom,
        "summaries": summaries,
    }


def make_logistic_model(random_state=42):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=random_state),
    )


def classification_scores(y_true, predictions, positive_probabilities, labels):
    positive_label = "M" if "M" in labels else labels[-1]
    negative_label = next(label for label in labels if label != positive_label)
    positive_index = list(labels).index(positive_label)
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, pos_label=positive_label, zero_division=0
        ),
        "sensitivity": recall_score(y_true, predictions, pos_label=positive_label),
        "specificity": recall_score(y_true, predictions, pos_label=negative_label),
        "brier_score": brier_score_loss(
            (np.asarray(y_true) == positive_label).astype(int),
            positive_probabilities[:, positive_index],
        ),
    }


def evaluate_classification(data, target_column, test_size=0.2, random_state=42):
    features = [
        column
        for column in get_measurement_columns(data)
        if column != target_column
    ]
    model_data = data[features + [target_column]].dropna()
    target = model_data[target_column]
    if target.nunique() != 2:
        raise ValueError("Classification evaluation requires exactly two categories")

    x_train, x_test, y_train, y_test = train_test_split(
        model_data[features],
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    model = make_logistic_model(random_state)
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)
    labels = model.classes_.tolist()
    test_metrics = classification_scores(
        y_test, predictions, probabilities, labels
    )
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    positive_label = "M" if "M" in labels else labels[-1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    fold_metrics = []
    for train_indices, validation_indices in cv.split(
        model_data[features], target
    ):
        fold_model = make_logistic_model(random_state)
        fold_model.fit(
            model_data[features].iloc[train_indices],
            target.iloc[train_indices],
        )
        fold_predictions = fold_model.predict(
            model_data[features].iloc[validation_indices]
        )
        fold_probabilities = fold_model.predict_proba(
            model_data[features].iloc[validation_indices]
        )
        fold_metrics.append(
            classification_scores(
                target.iloc[validation_indices],
                fold_predictions,
                fold_probabilities,
                fold_model.classes_.tolist(),
            )
        )

    cv_metrics = {
        name: (
            float(np.mean([metrics[name] for metrics in fold_metrics])),
            float(np.std([metrics[name] for metrics in fold_metrics], ddof=1)),
        )
        for name in test_metrics
    }
    return {
        "features": features,
        "train_count": len(x_train),
        "test_count": len(x_test),
        "labels": labels,
        "matrix": matrix,
        "test_metrics": test_metrics,
        "cv_metrics": cv_metrics,
        "positive_label": positive_label,
        "test_actual_positive": (y_test == positive_label).astype(int),
        "test_positive_probabilities": probabilities[:, labels.index(positive_label)],
    }


def save_calibration_plot(classification, output_dir):
    observed_fraction, mean_probability = calibration_curve(
        classification["test_actual_positive"],
        classification["test_positive_probabilities"],
        n_bins=5,
        strategy="quantile",
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(
        mean_probability,
        observed_fraction,
        marker="o",
        color="#4C78A8",
        label=f"Model on test samples ({classification['positive_label']})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#E45756", label="Ideal match")
    ax.set_xlabel(
        f"Model's estimated chance of {classification['positive_label']}"
    )
    ax.set_ylabel(f"Share actually labeled {classification['positive_label']}")
    ax.set_title("Probability calibration (held-out test samples)")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = output_dir / "diagnosis_calibration.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def evaluate_regression_models(
    data, target_column, output_dir, test_size=0.2, random_state=42
):
    features = [
        column
        for column in get_measurement_columns(data)
        if column != target_column
    ]
    model_data = data[features + [target_column]].dropna()
    target = model_data[target_column]

    model_specs = [
        (
            "Linear regression (all measurements)",
            LinearRegression(),
            features,
        ),
        (
            "Ridge regression (all measurements)",
            make_pipeline(
                StandardScaler(),
                RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0]),
            ),
            features,
        ),
        (
            "Random forest (all measurements)",
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=2,
                random_state=random_state,
                n_jobs=1,
            ),
            features,
        ),
    ]
    if target_column == "area_mean":
        size_features = [
            "radius_mean",
            "perimeter_mean",
            "radius_worst",
            "perimeter_worst",
            "area_worst",
        ]
        model_specs.insert(
            1,
            (
                "Linear regression (5 size measurements)",
                LinearRegression(),
                size_features,
            ),
        )

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    results = []
    for name, estimator, model_features in model_specs:
        x = model_data[model_features]
        x_train, x_test, y_train, y_test = train_test_split(
            x,
            target,
            test_size=test_size,
            random_state=random_state,
        )
        estimator.fit(x_train, y_train)
        predictions = estimator.predict(x_test)
        cv_results = cross_validate(
            estimator,
            x,
            target,
            cv=cv,
            scoring={
                "r2": "r2",
                "mae": "neg_mean_absolute_error",
            },
            n_jobs=1,
        )
        results.append(
            {
                "model": name,
                "predictor_count": len(model_features),
                "test_r2": r2_score(y_test, predictions),
                "test_mae": mean_absolute_error(y_test, predictions),
                "cv_r2_mean": float(cv_results["test_r2"].mean()),
                "cv_r2_std": float(cv_results["test_r2"].std(ddof=1)),
                "cv_mae_mean": float(-cv_results["test_mae"].mean()),
                "cv_mae_std": float(cv_results["test_mae"].std(ddof=1)),
            }
        )

    comparison_path = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path = output_dir / "regression_model_comparison.csv"
        pd.DataFrame(results).to_csv(comparison_path, index=False)
    return results, comparison_path


def fit_prediction_model(
    data, target_column, output_dir, test_size=0.2, random_state=42
):
    if target_column not in data.columns:
        raise ValueError(f"Unknown prediction target '{target_column}'")
    if target_column == "id":
        raise ValueError("'id' cannot be used as a prediction target")

    features = [
        column
        for column in get_measurement_columns(data)
        if column != target_column
    ]
    if not features:
        raise ValueError("At least one numeric measurement is required for prediction")

    model_data = data[features + [target_column]].dropna()
    if model_data.empty:
        raise ValueError("No complete rows are available for prediction")

    target = model_data[target_column]
    is_classification = not pd.api.types.is_numeric_dtype(target)
    if is_classification and target.nunique() < 2:
        raise ValueError("Classification requires at least two target categories")

    x_train, x_test, y_train, y_test = train_test_split(
        model_data[features],
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target if is_classification else None,
    )

    if is_classification:
        classification = evaluate_classification(
            data, target_column, test_size, random_state
        )
        calibration_plot = save_calibration_plot(classification, output_dir)
        metrics = classification["test_metrics"]
        cv_metrics = classification["cv_metrics"]
        matrix = classification["matrix"]
        positive_label = classification["positive_label"]
        negative_label = next(
            label for label in classification["labels"] if label != positive_label
        )
        lines = [
            f"Target: {target_column} (categorical)",
            "Model: logistic regression",
            "Split: 80% training / 20% test, stratified by target; random_state=42",
            f"Training rows: {classification['train_count']}",
            f"Test rows: {classification['test_count']}",
            f"Predictor columns ({len(features)}): {', '.join(features)}",
            f"Test accuracy: {metrics['accuracy']:.1%}",
            f"Test precision ({positive_label}): {metrics['precision']:.1%}",
            f"Test sensitivity ({positive_label} found): {metrics['sensitivity']:.1%}",
            f"Test specificity ({negative_label} correctly identified): "
            f"{metrics['specificity']:.1%}",
            f"Test Brier score (lower is better): {metrics['brier_score']:.4f}",
            "5-fold stratified cross-validation (mean +/- standard deviation):",
            f"- Accuracy: {cv_metrics['accuracy'][0]:.1%} "
            f"+/- {cv_metrics['accuracy'][1]:.1%}",
            f"- Precision ({positive_label}): {cv_metrics['precision'][0]:.1%} "
            f"+/- {cv_metrics['precision'][1]:.1%}",
            f"- Sensitivity ({positive_label} found): "
            f"{cv_metrics['sensitivity'][0]:.1%} "
            f"+/- {cv_metrics['sensitivity'][1]:.1%}",
            f"- Specificity ({negative_label} correctly identified): "
            f"{cv_metrics['specificity'][0]:.1%} +/- "
            f"{cv_metrics['specificity'][1]:.1%}",
            f"- Brier score: {cv_metrics['brier_score'][0]:.4f} "
            f"+/- {cv_metrics['brier_score'][1]:.4f}",
            "R-squared: not applicable to categorical classification",
            f"Confusion matrix (rows = actual, columns = predicted; labels "
            f"{classification['labels']}):",
        ]
        lines.extend(
            f"- {label}: {', '.join(str(int(value)) for value in row)}"
            for label, row in zip(classification["labels"], matrix)
        )
        lines.extend(
            [
                f"Calibration plot: {calibration_plot.name}",
                f"Interpretation: sensitivity is the share of {positive_label} "
                f"cases found; specificity is the share of {negative_label} "
                "cases correctly identified. "
                "Brier score summarizes probability error (lower is better).",
                "Limitations: this is one random split of this dataset, not an "
                "independent validation. No external dataset or person-level "
                "identifier is available here, and this model is not a medical "
                "diagnostic tool.",
            ]
        )
    else:
        if target.nunique() < 2:
            raise ValueError("Linear regression requires at least two target values")
        model = LinearRegression()
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        regression_plot = save_regression_diagnostics(
            y_test, predictions, target_column, output_dir
        )
        regression_comparison, comparison_path = evaluate_regression_models(
            data, target_column, output_dir, test_size, random_state
        )
        lines = [
            f"Target: {target_column} (numeric)",
            "Model: linear regression",
            "Split: 80% training / 20% test; random_state=42",
            f"Training rows: {len(x_train)}",
            f"Test rows: {len(x_test)}",
            f"Predictor columns ({len(features)}): {', '.join(features)}",
            f"Test R-squared: {r2_score(y_test, predictions):.4f}",
            f"Test mean absolute error (typical absolute error): "
            f"{mean_absolute_error(y_test, predictions):.4f} {target_column} units",
            f"Diagnostic plot: {regression_plot.name}",
            "Model comparison using 5-fold cross-validation (mean +/- standard deviation):",
        ]
        lines.extend(
            f"- {row['model']}: R-squared {row['cv_r2_mean']:.4f} "
            f"+/- {row['cv_r2_std']:.4f}; mean absolute error "
            f"{row['cv_mae_mean']:.2f} +/- {row['cv_mae_std']:.2f}"
            for row in regression_comparison
        )
        lines.extend(
            [
                f"Model comparison table: {comparison_path.name}",
                "Limitations: cross-validation reuses this dataset and is not "
                "external validation. Strongly related predictors may make "
                "individual coefficients hard to interpret; R-squared does not "
                "establish causation.",
            ]
        )

    future_scope = [
        "",
        "Future scope:",
        "- Evaluate the chosen model on a genuinely separate dataset; "
        "cross-validation on these same rows is not external validation.",
        "- If multiple samples can come from the same person or source, obtain "
        "that grouping information and split by group. This dataset has no "
        "confirmed person-level identifier.",
    ]
    if is_classification:
        future_scope.append(
            f"- Review the misclassified test samples, especially cases labeled "
            f"{positive_label} that the model missed, and check probability "
            "calibration and decision thresholds with appropriate domain experts."
        )
    else:
        future_scope.append(
            "- Investigate the largest prediction errors. On independent data, "
            "compare transformations or non-linear models with the current "
            "linear and regularized approaches."
        )
    future_scope.append(
        "- Reassess the model if the data collection process, measurement "
        "definitions, or intended use changes; do not treat these results as "
        "evidence of cause and effect."
    )
    lines.extend(future_scope)

    report_path = output_dir / "prediction_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def analyze(
    data,
    output_dir,
    histogram_column,
    number_column,
    group_column,
    target_column,
):
    output_dir.mkdir(parents=True, exist_ok=True)

    missing = data.isna().sum()
    missing = missing[missing > 0]

    diagnosis_counts = data["diagnosis"].value_counts().reindex(["B", "M"])
    measurement_columns = get_measurement_columns(data)
    summary = data[measurement_columns].describe().T
    summary.to_csv(output_dir / "measurement_summary.csv")

    save_diagnosis_chart(data, output_dir)
    save_histogram(data, output_dir, histogram_column)
    save_feature_comparison(data, output_dir)
    save_correlation_heatmap(data, output_dir)
    strongest_correlations = save_strongest_correlations(data, output_dir)
    save_correlation_diagnostics(data, strongest_correlations, output_dir)
    clustering = save_kmeans_visualization(data, output_dir)
    group_comparison = compare_groups(data, number_column, group_column)
    group_plot = save_group_comparison_plot(
        data, number_column, group_column, output_dir
    )
    prediction_report = fit_prediction_model(data, target_column, output_dir)

    lines = [
        "Health Data Analysis Report",
        "============================",
        f"Rows: {len(data)}",
        f"Columns: {len(data.columns)}",
        f"Missing values: {int(data.isna().sum().sum())}",
        f"Duplicate rows: {int(data.duplicated().sum())}",
        f"Duplicate IDs: {int(data['id'].duplicated().sum())}",
        "",
        "Diagnosis counts:",
        f"- Benign (B): {int(diagnosis_counts['B'])}",
        f"- Malignant (M): {int(diagnosis_counts['M'])}",
        "",
        "Generated charts:",
        "- diagnosis_distribution.png",
        f"- {histogram_column}_histogram.png",
        "- top_feature_differences.png",
        "- correlation_heatmap.png",
        "- correlation_assumption_scatterplots.png",
        "- kmeans_clusters.png",
        "- kmeans_silhouette_scores.png",
        f"- {group_plot.name}",
    ]
    if pd.api.types.is_numeric_dtype(data[target_column]):
        lines.append(f"- {target_column}_regression_diagnostics.png")
        lines.append("- regression_model_comparison.csv (5-fold cross-validation)")
    else:
        lines.append("- diagnosis_calibration.png")
    lines.extend(
        [
            "",
            "K-means clustering:",
            "- Uses scaled numeric measurements, excluding ID and diagnosis.",
            f"- Chosen clusters: {clustering['cluster_count']} "
            f"(best silhouette score among k=2 to "
            f"{min(8, clustering['row_count'] - 1)}: "
            f"{clustering['silhouette_score']:.3f})",
            f"- Cluster sizes: {', '.join(str(size) for size in clustering['cluster_sizes'])}",
            "- kmeans_clusters.png shows a two-dimensional PCA view; clustering "
            "itself used all numeric measurements.",
            "- Compare candidate cluster counts in kmeans_silhouette_scores.png; "
            "higher silhouette scores indicate better separation.",
            "- Stability checks (adjusted Rand index; 1 means matching groups, "
            "around 0 means chance-level agreement; negative scores are possible):",
            f"  - Different starts: mean {clustering['stability']['initialization_ari_mean']:.3f}, "
            f"lowest {clustering['stability']['initialization_ari_min']:.3f}",
            f"  - Different 80% samples: mean {clustering['stability']['subsample_ari_mean']:.3f}, "
            f"lowest {clustering['stability']['subsample_ari_min']:.3f}",
            f"  - Mean-only features: {clustering['stability']['mean_features_ari']:.3f}",
            f"  - Alternative hierarchical clustering: "
            f"{clustering['stability']['agglomerative_ari']:.3f}",
        ]
    )
    lines.append("")
    lines.append("Strongest Pearson correlations between numeric measurements:")
    lines.extend(
        f"- {row.feature_1} and {row.feature_2}: r = {row.pearson_r:.3f}"
        for row in strongest_correlations.itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "Correlation is not the same as cause and effect. Pearson correlation "
            "measures linear association, but it does not show that one measurement "
            "causes another. Shared underlying factors or confounding variables can "
            "make measurements move together, and the direction of influence may "
            "not be clear. Establishing causation requires appropriate study design "
            "and additional evidence.",
        ]
    )
    lines.extend(
        [
            "",
            "Assumption checks:",
            "- correlation_assumption_scatterplots.png helps spot nonlinear "
            "patterns and influential points in the strongest Pearson pairs.",
            f"- {group_plot.name} shows group spread and outliers for the "
            "Welch comparison; Welch's test does not require equal group variances.",
            "- For numeric targets, the regression diagnostics show residual "
            "patterns, spread, and a normal Q-Q plot. Look for curves, funnels, "
            "or large deviations from the Q-Q line.",
            "- These plots cannot verify independent observations. Confirm from "
            "the sampling process that rows are independent; if observations "
            "share a person or source, use a grouped split.",
            "- If using logistic regression, these plots do not check linearity "
            "of the log-odds; inspect feature effects and probability calibration "
            "separately.",
        ]
    )
    lines.extend(
        [
            "",
            "Group comparison:",
            f"- Measurement: {group_comparison['number_column']}",
            f"- Groups: {group_comparison['group_column']}",
            f"- Test: {group_comparison['test_name']}",
        ]
    )
    lines.extend(
        f"- {name}: n = {count}, mean = {mean:.4f}, SD = {std:.4f}"
        for name, count, mean, std in group_comparison["summaries"]
    )
    degrees_of_freedom = group_comparison["degrees_of_freedom"]
    if isinstance(degrees_of_freedom, tuple):
        degrees_text = f"{degrees_of_freedom[0]}, {degrees_of_freedom[1]}"
    else:
        degrees_text = f"{degrees_of_freedom:.2f}"
    lines.extend(
        [
            f"- {group_comparison['statistic_name']}({degrees_text}) = "
            f"{group_comparison['statistic']:.4f}",
            f"- p-value = {group_comparison['p_value']:.6g}",
            "- Interpretation: under the null hypothesis that the groups have "
            "equal means, this is the probability of getting a result at least "
            "this extreme. A small p-value is evidence against equal means; it "
            "is not the probability that the null hypothesis is true.",
            "- A p-value does not measure how large or important a difference is, "
            "prove what caused it, or account for study-design problems. The "
            "two-group test uses Welch's method (which does not assume equal "
            "variances); one-way ANOVA assumes independent observations and "
            "similar within-group variances.",
        ]
    )
    lines.extend(
        [
            "",
            "Generated data:",
            "- measurement_summary.csv",
            "- top_feature_differences.csv",
            "- strongest_correlations.csv",
            f"- {prediction_report.name}",
        ]
    )
    if pd.api.types.is_numeric_dtype(data[target_column]):
        lines.append("- regression_model_comparison.csv")

    if missing.empty:
        lines.insert(6, "Missing values by column: none")
    else:
        lines.insert(6, "Missing values by column:")
        lines.insert(7, "\n".join(f"- {column}: {int(count)}" for column, count in missing.items()))

    (output_dir / "analysis_report.txt").write_text("\n".join(lines), encoding="utf-8")

    print(f"Analyzed {len(data)} rows and {len(data.columns)} columns.")
    print(f"Results saved in: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze the WDBC breast-cell health dataset."
    )
    parser.add_argument(
        "input",
        nargs="?",
        default="wdbc_data.csv",
        help="Path to the headerless CSV file",
    )
    parser.add_argument(
        "--histogram-column",
        default="radius_mean",
        help="Measurement column to plot as a histogram",
    )
    parser.add_argument(
        "--number-column",
        default="radius_mean",
        help="Numeric measurement to compare between groups",
    )
    parser.add_argument(
        "--group-column",
        default="diagnosis",
        help="Column defining groups for the statistical comparison",
    )
    parser.add_argument(
        "--target-column",
        default="diagnosis",
        help="Column to predict with a train/test split",
    )
    parser.add_argument(
        "--output-dir",
        default="health_analysis_output",
        help="Directory for charts and summary files",
    )
    args = parser.parse_args()

    if args.histogram_column not in get_column_names():
        print(
            f"Error: unknown histogram column '{args.histogram_column}'",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        data = load_data(args.input)
        analyze(
            data,
            Path(args.output_dir),
            args.histogram_column,
            args.number_column,
            args.group_column,
            args.target_column,
        )
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
