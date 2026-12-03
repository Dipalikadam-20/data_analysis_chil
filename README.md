# Health Data Analysis

This project analyzes a headerless breast-cell health dataset (`wdbc_data.csv`).

Install the Python packages:

```bash
python -m pip install -r requirements.txt
```

Run the analysis:

```bash
python health_data_analysis.py wdbc_data.csv --histogram-column radius_mean --output-dir health_analysis_output
```

Launch the interactive dashboard:

```bash
streamlit run app.py
```

By default, the report compares `radius_mean` across `diagnosis` groups using
Welch's t-test for two groups or one-way ANOVA for more than two. Choose other
columns with `--number-column` and `--group-column`.

The analysis also predicts `diagnosis` by default, using logistic regression
for categorical targets and linear regression for numeric targets. It evaluates
the model on a held-out test split and saves metrics and the predictor columns to
`prediction_report.txt`. Binary categorical targets also get five-fold
cross-validation metrics and a probability-calibration chart. Numeric targets
get a comparison of linear, ridge, and random-forest models using five-fold
cross-validation. Choose another target with `--target-column`.
The K-means chart chooses the cluster count with the best silhouette score
between 2 and 8. When the target is numeric, a diagnostics chart compares
held-out predictions with actual values and shows prediction residuals.
The analysis report also summarizes cluster stability across different starts,
sample subsets, feature sets, and a hierarchical-clustering alternative.
The analysis also saves scatterplots for the strongest correlations, a
group-comparison boxplot, and charts for checking cluster separation and
regression residual assumptions. These are diagnostic aids, not proof that
assumptions hold; independence must be justified from the sampling design.

The program creates:

- `diagnosis_distribution.png`: counts for benign and malignant records
- `<column>_histogram.png`: distribution for a selected measurement
- `top_feature_differences.png`: mean features that differ most by diagnosis
- `correlation_heatmap.png`: relationships among the measurements
- `correlation_assumption_scatterplots.png`: scatterplots for the strongest correlations
- `kmeans_clusters.png`: K-means groups shown in a two-dimensional PCA projection
- `kmeans_silhouette_scores.png`: silhouette scores across candidate cluster counts
- `diagnosis_calibration.png`: predicted versus observed malignant shares for a categorical target
- `<number-column>_by_<group-column>_boxplot.png`: group distributions and outliers
- `<numeric-target>_regression_diagnostics.png`: actual-vs-predicted values and residuals for a numeric target
- `measurement_summary.csv`: descriptive statistics
- `top_feature_differences.csv`: ranked feature differences
- `strongest_correlations.csv`: top 10 numeric measurement pairs by absolute Pearson correlation
- `regression_model_comparison.csv`: held-out and five-fold cross-validation metrics for numeric prediction models
- `analysis_report.txt`: descriptive summary, correlation results, and group-comparison results with interpretation notes
- `prediction_report.txt`: held-out and cross-validation metrics, predictor columns, limitations, and target-specific future scope
- `plain_language_report.md`: beginner-friendly overview of the data, methods, results, limitations, and next steps

The Streamlit dashboard (`app.py`) includes a diagnosis filter, sample and
measurement metrics, diagnosis counts, descriptive charts, a Pearson-correlation
heatmap, and selectors for choosing a measurement pair or a measurement to
compare between diagnosis groups. Expanders show class-specific prediction
metrics, five-fold validation, probability calibration, numeric model
comparisons, and cluster stability. Plain-language captions explain the charts
and limits of the findings. The diagnosis filter updates descriptive charts;
model scores and clusters use the full dataset.

Cross-validation reuses this dataset, so it is not external validation. The
included data has no confirmed person-level grouping information. These
educational models are not medical diagnostic tools.