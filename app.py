from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from health_data_analysis import (
    compare_groups,
    evaluate_classification,
    evaluate_cluster_stability,
    evaluate_regression_models,
    get_measurement_columns,
    load_data,
)


DATA_PATH = Path(__file__).with_name("wdbc_data.csv")


@st.cache_data
def get_data(path: str):
    return load_data(path)


@st.cache_data
def get_diagnosis_model_results(data):
    return evaluate_classification(data, "diagnosis")


@st.cache_data
def get_area_model_comparison(data):
    results, _ = evaluate_regression_models(data, "area_mean", None)
    return results


@st.cache_data
def get_cluster_projection(data):
    features = get_measurement_columns(data)
    scaled = StandardScaler().fit_transform(data[features])
    model = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = model.fit_predict(scaled)
    pca = PCA(n_components=2, random_state=42)
    projection = pca.fit_transform(scaled)
    stability = evaluate_cluster_stability(
        data[features], scaled, clusters, model.n_clusters
    )
    return (
        pd.DataFrame(
            {
                "Summary axis 1": projection[:, 0],
                "Summary axis 2": projection[:, 1],
                "Cluster": [f"Cluster {cluster}" for cluster in clusters],
            }
        ),
        silhouette_score(scaled, clusters),
        pca.explained_variance_ratio_.sum(),
        np.bincount(clusters).tolist(),
        stability,
    )


st.set_page_config(page_title="Breast Cell Measurements", layout="wide")
st.title("Breast Cell Measurements")
st.write(
    "This dashboard explores 569 breast-mass samples. Each row is one sample, "
    "with measurements describing the cells. **Benign (B)** means non-cancerous; "
    "**malignant (M)** means cancerous. These are patterns in this dataset, not "
    "a medical diagnosis."
)

if not DATA_PATH.exists():
    st.error(f"Could not find the dataset: {DATA_PATH}")
    st.stop()

data = get_data(str(DATA_PATH))

diagnosis_options = {
    "All diagnoses": None,
    "Benign": "B",
    "Malignant": "M",
}
selection = st.sidebar.selectbox(
    "Which samples should we show?",
    list(diagnosis_options),
    help="Choose all samples or focus the charts on one diagnosis group.",
)
diagnosis = diagnosis_options[selection]
filtered = data if diagnosis is None else data[data["diagnosis"] == diagnosis]
counts = filtered["diagnosis"].value_counts().reindex(["B", "M"], fill_value=0)

st.subheader("At a glance")
metric_columns = st.columns(5)
metric_columns[0].metric(
    "Samples shown",
    f"{len(filtered):,}",
    help="Number of rows included after applying the diagnosis filter.",
)
metric_columns[1].metric(
    "Benign samples",
    f"{counts['B']:,}",
    help="Samples labeled benign (non-cancerous) in this dataset.",
)
metric_columns[2].metric(
    "Malignant samples",
    f"{counts['M']:,}",
    help="Samples labeled malignant (cancerous) in this dataset.",
)
metric_columns[3].metric(
    "Typical radius",
    f"{filtered['radius_mean'].mean():.2f}",
    help="Average of the recorded mean-radius measurements for samples shown.",
)
metric_columns[4].metric(
    "Typical area",
    f"{filtered['area_mean'].mean():.1f}",
    help="Average of the recorded mean-area measurements for samples shown.",
)

left, right = st.columns(2)

with left:
    st.subheader("How many samples?")
    diagnosis_counts = counts.rename(index={"B": "Benign", "M": "Malignant"})
    st.bar_chart(diagnosis_counts)
    st.caption(
        "Each bar counts samples in the selected group. Change the filter on the "
        "left to focus the dashboard."
    )

    st.subheader("How do radius measurements vary?")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(filtered["radius_mean"], bins=25, color="#4C78A8", edgecolor="white")
    ax.set_xlabel("Recorded mean radius")
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Radius measurements - {selection.lower()}")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        "Each bar shows how many samples have a radius measurement in that range. "
        "A wider spread means the samples vary more."
    )

with right:
    st.subheader("Do larger radii go with larger areas?")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"B": "#59A14F", "M": "#E45756"}
    labels = {"B": "Benign", "M": "Malignant"}
    for group, samples in filtered.groupby("diagnosis"):
        ax.scatter(
            samples["radius_mean"],
            samples["area_mean"],
            alpha=0.65,
            s=24,
            color=colors[group],
            label=labels[group],
        )
    ax.set_xlabel("Recorded mean radius")
    ax.set_ylabel("Recorded mean area")
    ax.set_title(f"Measurements - {selection.lower()}")
    ax.legend(title="Diagnosis")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        "Each dot is one sample. Dots tending up and right means larger radius "
        "measurements often appear with larger area measurements. This does not "
        "mean one causes the other."
    )

    st.subheader("How do radius measurements compare?")
    groups = [
        filtered.loc[filtered["diagnosis"] == code, "radius_mean"]
        for code in ("B", "M")
    ]
    visible_groups = [
        (label, values)
        for label, values in zip(("Benign", "Malignant"), groups)
        if not values.empty
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(
        [values for _, values in visible_groups],
        showmeans=True,
    )
    ax.set_xticks(
        range(1, len(visible_groups) + 1),
        [label for label, _ in visible_groups],
    )
    ax.set_ylabel("Recorded mean radius")
    ax.set_title("Radius measurements in the selected group")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        "The line is the middle value; the box covers the middle half of samples. "
        "Points beyond the whiskers are unusual values, not necessarily errors."
    )

st.subheader("Which measurements tend to move together?")
mean_columns = [column for column in get_measurement_columns(filtered) if column.endswith("_mean")]
correlations = filtered[mean_columns].corr()
fig, ax = plt.subplots(figsize=(10, 7))
image = ax.imshow(correlations, cmap="coolwarm", vmin=-1, vmax=1)
friendly_names = [column.replace("_", " ").title() for column in mean_columns]
ax.set_xticks(range(len(mean_columns)), friendly_names, rotation=90, fontsize=8)
ax.set_yticks(range(len(mean_columns)), friendly_names, fontsize=8)
ax.set_title(f"Measurement relationships - {selection.lower()}")
fig.colorbar(image, ax=ax, label="How closely they move together")
fig.tight_layout()
st.pyplot(fig, clear_figure=True)
plt.close(fig)
pairs = correlations.where(
    np.triu(np.ones(correlations.shape, dtype=bool), k=1)
).stack()
if not pairs.empty:
    strongest_pair = pairs.abs().idxmax()
    strongest_value = correlations.loc[strongest_pair[0], strongest_pair[1]]
    direction = "rise together" if strongest_value >= 0 else "move in opposite directions"
    st.info(
        f"In the selected samples, **{strongest_pair[0].replace('_', ' ')}** and "
        f"**{strongest_pair[1].replace('_', ' ')}** most strongly tend to {direction} "
        f"(r = {strongest_value:.2f})."
    )
st.caption(
    "Near +1 means two measurements tend to rise together; near -1 means one "
    "tends to rise as the other falls. Near 0 means no clear straight-line "
    "pattern. This is association, not proof of cause and effect."
)

st.subheader("Choose two measurements to compare")
measurement_options = get_measurement_columns(filtered)
pair_columns = st.columns(2)
x_feature = pair_columns[0].selectbox(
    "First measurement",
    measurement_options,
    index=measurement_options.index("radius_mean"),
    format_func=lambda column: column.replace("_", " "),
)
y_feature = pair_columns[1].selectbox(
    "Second measurement",
    measurement_options,
    index=measurement_options.index("area_mean"),
    format_func=lambda column: column.replace("_", " "),
)
if x_feature == y_feature:
    st.info("Choose two different measurements to see how they relate.")
else:
    pair_correlation = filtered[[x_feature, y_feature]].corr().iloc[0, 1]
    fig, ax = plt.subplots(figsize=(8, 5))
    for group, samples in filtered.groupby("diagnosis"):
        ax.scatter(
            samples[x_feature],
            samples[y_feature],
            alpha=0.6,
            s=24,
            color={"B": "#59A14F", "M": "#E45756"}[group],
            label={"B": "Benign", "M": "Malignant"}[group],
        )
    ax.set_xlabel(x_feature.replace("_", " "))
    ax.set_ylabel(y_feature.replace("_", " "))
    ax.set_title(f"Selected samples (Pearson r = {pair_correlation:.2f})")
    ax.legend(title="Diagnosis")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        "Each dot is one sample. The correlation summarizes a straight-line "
        "relationship; it does not show that one measurement causes the other."
    )

with st.expander("Compare any measurement between diagnoses"):
    comparison_feature = st.selectbox(
        "Measurement to compare",
        get_measurement_columns(data),
        index=get_measurement_columns(data).index("radius_mean"),
        format_func=lambda column: column.replace("_", " "),
        key="diagnosis_comparison_feature",
    )
    comparison = compare_groups(data, comparison_feature, "diagnosis")
    comparison_groups = comparison["summaries"]
    comparison_columns = st.columns(len(comparison_groups))
    for column, (label, count, mean, standard_deviation) in zip(
        comparison_columns, comparison_groups
    ):
        friendly_label = {"B": "Benign", "M": "Malignant"}.get(
            label, str(label)
        )
        column.metric(
            f"{friendly_label} average",
            f"{mean:.3f}",
            help=f"Average among {count} samples; within-group SD is {standard_deviation:.3f}.",
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    grouped_values = [
        data.loc[data["diagnosis"] == label, comparison_feature].dropna()
        for label in ("B", "M")
    ]
    ax.boxplot(grouped_values, showmeans=True)
    ax.set_xticks([1, 2], ["Benign", "Malignant"])
    ax.set_ylabel(comparison_feature.replace("_", " "))
    ax.set_title("Compare the spread of values")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        f"Welch's test p-value: {comparison['p_value']:.3g}. A small p-value "
        "suggests the group averages differ in this dataset; it does not show "
        "why they differ or prove cause and effect. This comparison uses all "
        "samples, regardless of the filter."
    )

with st.expander("Can measurements predict the recorded diagnosis?"):
    model_results = get_diagnosis_model_results(data)
    test_metrics = model_results["test_metrics"]
    cv_metrics = model_results["cv_metrics"]
    matrix = model_results["matrix"]
    labels = model_results["labels"]
    positive_label = model_results["positive_label"]
    positive_row = labels.index(positive_label)
    model_columns = st.columns(4)
    model_columns[0].metric(
        "Correct test predictions",
        f"{int(np.trace(matrix))} of {model_results['test_count']}",
        help=f"{test_metrics['accuracy']:.1%} of held-out samples were classified correctly.",
    )
    model_columns[1].metric(
        "Malignant samples found",
        f"{matrix[positive_row, positive_row]} of {matrix[positive_row].sum()}",
        help=f"Sensitivity: {test_metrics['sensitivity']:.1%} of malignant test samples were found.",
    )
    model_columns[2].metric(
        "Malignant samples missed",
        f"{matrix[positive_row, 1 - positive_row]}",
        help="Malignant samples the model labeled benign in the test set.",
    )
    model_columns[3].metric(
        "Benign samples correctly identified",
        f"{test_metrics['specificity']:.1%}",
        help="Specificity: share of benign test samples correctly identified.",
    )
    friendly_labels = [
        {"B": "benign", "M": "malignant"}.get(label, str(label))
        for label in labels
    ]
    matrix = pd.DataFrame(
        matrix,
        index=[f"Actually {label}" for label in friendly_labels],
        columns=[f"Predicted {label}" for label in friendly_labels],
    )
    st.write("Actual vs. predicted labels")
    st.dataframe(matrix)
    st.write("Five-fold cross-validation (average score across five test folds)")
    evaluation_rows = [
        {
            "Measure": name.replace("_", " ").title(),
            "Held-out test": test_metrics[name],
            "Five-fold average": mean,
            "Fold-to-fold variation": spread,
        }
        for name, (mean, spread) in cv_metrics.items()
    ]
    st.dataframe(pd.DataFrame(evaluation_rows), hide_index=True)
    st.caption(
        "Precision is the share of the model's malignant calls that were correct. "
        "The Brier score measures probability error; lower is better."
    )

    observed, predicted = calibration_curve(
        model_results["test_actual_positive"],
        model_results["test_positive_probabilities"],
        n_bins=5,
        strategy="quantile",
    )
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(predicted, observed, marker="o", color="#4C78A8", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#E45756", label="Ideal")
    ax.set_xlabel("Estimated chance of malignant")
    ax.set_ylabel("Share actually malignant")
    ax.set_title("Do predicted chances match observed outcomes?")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)
    st.caption(
        "We trained on 80% of the samples and tested on the other 20%, which the "
        "model had not seen during training. Cross-validation repeats this check "
        "across five different splits. These results use all samples, not the "
        "diagnosis filter. There is no separate external dataset or person ID "
        "for a stronger independent check. This is not a medical diagnostic tool."
    )

with st.expander("Compare ways to predict area"):
    area_models = get_area_model_comparison(data)
    comparison_table = pd.DataFrame(
        [
            {
                "Model": result["model"],
                "Measurements used": result["predictor_count"],
                "Test R-squared": result["test_r2"],
                "Test average error": result["test_mae"],
                "5-fold average R-squared": result["cv_r2_mean"],
                "5-fold average error": result["cv_mae_mean"],
            }
            for result in area_models
        ]
    )
    st.dataframe(comparison_table, hide_index=True)
    st.caption(
        "R-squared closer to 1 means predictions tracked the test values well. "
        "Average error is in area units; lower is better. The table compares all "
        "measurements, a smaller size-only set, regularized regression, and a "
        "non-linear random forest. Cross-validation is a more stable comparison "
        "than relying on one split, but still uses this same dataset."
    )

with st.expander("Explore groups of similar samples"):
    (
        projection,
        silhouette,
        explained_variance,
        cluster_sizes,
        stability,
    ) = get_cluster_projection(data)
    st.scatter_chart(
        projection,
        x="Summary axis 1",
        y="Summary axis 2",
        color="Cluster",
    )
    st.caption(
        f"The computer grouped samples by similarity across 30 measurements, "
        f"without using diagnosis labels. It found 2 groups with "
        f"{cluster_sizes[0]} and {cluster_sizes[1]} samples. The separation score "
        f"is {silhouette:.3f} (closer to 1 means cleaner separation; this score "
        f"suggests overlap). The chart compresses the measurements into two "
        f"summary axes and shows {explained_variance:.1%} of their variation. "
        "These groups are exploratory, not diagnoses."
    )
    st.write("Do the groups stay similar when the analysis changes?")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Check": "Different starting points",
                    "Similarity to original groups": stability[
                        "initialization_ari_mean"
                    ],
                },
                {
                    "Check": "Different 80% sample",
                    "Similarity to original groups": stability["subsample_ari_mean"],
                },
                {
                    "Check": "Mean measurements only",
                    "Similarity to original groups": stability["mean_features_ari"],
                },
                {
                    "Check": "Hierarchical clustering",
                    "Similarity to original groups": stability["agglomerative_ari"],
                },
            ]
        ),
        hide_index=True,
    )
    st.caption(
        "Adjusted Rand similarity is 1 for identical groups, around 0 for "
        "chance-level agreement, and can be negative for worse-than-chance agreement. "
        "Results are most similar across different samples and starting points; "
        "changing the measurements or clustering method changes some assignments."
    )
