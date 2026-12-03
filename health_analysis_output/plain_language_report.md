# Breast Cell Data Analysis: A Plain-Language Report

## 1. Main takeaway

This project explored measurements from **569 breast-mass samples**. The data
contains 357 samples labeled benign and 212 labeled malignant. In this dataset,
malignant-labeled samples tended to have larger and more irregular-looking
measurements. Several size measurements moved together strongly.

The models found patterns in these data, but they do **not** prove what causes
those patterns or provide a medical diagnosis.

## 2. What is in the data?

Each row represents one sample. The file has 32 columns:

- An ID and a diagnosis label: **B** means benign (non-cancerous); **M** means
  malignant (cancerous).
- 30 numeric measurements: 10 characteristics of cell nuclei, each recorded
  as a mean, standard error, and worst value. Examples include radius, area,
  texture, compactness, and concavity.

The analysis found no missing values or duplicate rows. The ID was not used as
a measurement. Diagnosis was used as a known group label for comparisons and
prediction, but was excluded when K-means formed groups.

## 3. What we did, in order

### A. Looked at the data

We counted diagnoses, summarized the numeric measurements, and made charts of
the diagnosis counts and `radius_mean` distribution. The dashboard also lets
viewers filter descriptive charts by diagnosis.

### B. Compared benign and malignant samples

We compared `radius_mean` using Welch's t-test:

- Benign average: **12.15**
- Malignant average: **17.46**
- p-value: **1.68 × 10⁻⁶⁴**

In plain language, the average radius measurement differed substantially
between the two labeled groups in this dataset. The very small p-value is
evidence against the groups having equal average radius measurements; it is not
the probability that the result is true, and it does not explain why the groups
differ.

The feature comparison also found larger differences in mean concavity
(about **249% higher**) and mean concave points (about **242% higher**) in the
malignant-labeled group, relative to the benign group's average. These are
group-average comparisons, not predictions about any one sample.

### C. Checked which measurements moved together

We used Pearson correlation, which measures how closely two measurements follow
a straight-line pattern. Some of the strongest pairs were:

| Measurements | Correlation |
|---|---:|
| `radius_mean` and `perimeter_mean` | 0.998 |
| `radius_worst` and `perimeter_worst` | 0.994 |
| `radius_mean` and `area_mean` | 0.987 |

These are strong positive relationships: samples with larger values for one
measurement generally had larger values for the other. The
[correlation heatmap](./correlation_heatmap.png) and
[scatterplots](./correlation_assumption_scatterplots.png) show these patterns.
Correlation does not show that one measurement causes another; related
measurements may reflect the same underlying cell size.

### D. Grouped samples with K-means

K-means compared the 30 scaled measurement columns and grouped samples by
similarity. It did not use diagnosis labels to make the groups. We compared
cluster counts from 2 to 8 and chose **2 groups**, which had the highest
silhouette score (**0.343**) in that range. The score suggests some overlap,
not perfectly separate groups.

- **Group 0: 375 samples.** Its average radius was about 12.43, and its average
  area was about 487. Its average concavity was lower.
- **Group 1: 194 samples.** Its average radius was about 17.41, and its average
  area was about 980. Its average concavity was higher.

Only after creating the groups, we compared them with the known diagnoses:
about 90% of Group 0 was benign-labeled, and about 91% of Group 1 was
malignant-labeled. This is a description of these groups, not proof that
K-means can diagnose samples. See the [cluster view](./kmeans_clusters.png)
and [cluster-count comparison](./kmeans_silhouette_scores.png).

We also checked whether group assignments changed when we repeated K-means:

- Different starting points: average agreement **0.986**
- Different 80% samples: average agreement **0.950**
- Using only mean measurements: agreement **0.816**
- Using a different grouping method: agreement **0.810**

An adjusted Rand score of 1 means identical assignments; around 0 means
chance-level agreement, and negative values mean worse-than-chance agreement.
The groups were fairly stable when samples or starting points changed, but
changed more when the features or grouping method changed.

### E. Tested prediction models

**Predicting diagnosis:** Because diagnosis is a category, we used logistic
regression. It used the 30 numeric measurements and a stratified 80/20 split:
455 samples for training and 114 held aside for testing. The measurements were
standardized before fitting so their different numeric scales would not
dominate the model.

- Correctly classified: **110 of 114** test samples (**96.5%**)
- Malignant-labeled samples found: **39 of 42**
- Malignant-labeled samples missed: **3**
- Benign-labeled samples incorrectly called malignant: **1**

We also repeated evaluation using **5-fold cross-validation**. The average
accuracy was **97.4% (±1.9%)**, sensitivity was **94.4% (±5.9%)**, specificity
was **99.2% (±1.3%)**, and precision was **98.6% (±2.0%)**. The average Brier
score was **0.0200 (±0.0087)**; lower is better. The ± values describe how much
the scores varied between folds. These are five splits of the same dataset,
not validation on an independent population.

**Predicting area:** Because `area_mean` is numeric, we used linear regression
with the other 29 numeric measurements. On the 114 test samples:

- R-squared: **0.9958**
- Mean absolute error: about **13.89 area units**

R-squared describes how closely predictions matched the test values in this
split. The mean absolute error means predictions were typically about 13.89
area units away from the actual value. Area is closely related to other size
measurements, which likely makes it easier to predict here. One test case had
an error of about 138 area units, so the typical error does not describe every
case. The
[regression diagnostics](./area_mean_regression_diagnostics.png) help show
prediction errors and unusual cases.

We also compared several approaches using 5-fold cross-validation:

| Model | Average R-squared | Average absolute error (area units) |
|---|---:|---:|
| Linear regression, all 29 measurements | 0.9939 ± 0.0050 | 15.05 ± 1.90 |
| Linear regression, 5 size measurements | 0.9942 ± 0.0014 | 16.89 ± 1.10 |
| Ridge regression, all 29 measurements | 0.9941 ± 0.0044 | 15.08 ± 1.65 |
| Random forest, all 29 measurements | 0.9887 ± 0.0172 | 11.24 ± 4.45 |

The simpler model used fewer measurements and performed similarly by R-squared,
though its typical error was a little larger. The random forest had a lower
average absolute error, but its results varied more between folds. No single
model wins on every measure, so the choice depends on what matters and should
be checked on new data. The random forest did best on the one held-out split
(R-squared **0.9979**, average error **7.93**), but that single result should not
be mistaken for performance on future samples.

## 4. What the diagnostic checks tell us

- The [correlation scatterplots](./correlation_assumption_scatterplots.png)
  let us check whether pairs follow a straight-line pattern and whether unusual
  points stand out. Some size relationships, such as radius and area, look
  curved. Pearson correlation is still a useful summary, but it does not
  describe every detail of a curved relationship.
- The [regression diagnostic plots](./area_mean_regression_diagnostics.png)
  show a large test error and some deviation from a perfect normal pattern in
  the residual Q-Q plot. This is a reason to investigate unusual cases and
  prediction errors. Normal residuals matter most for statistical tests and
  confidence intervals; they are not required just to calculate predictions.
- The [radius boxplot](./radius_mean_by_diagnosis_boxplot.png) shows outliers
  and different spreads between the diagnosis groups. Welch's test was chosen
  because it does not require equal group variances.
- Rows being independent cannot be confirmed from these measurements. It
  depends on how samples were collected; if samples share a person or source,
  evaluation should split by that person or source.

## 5. How to read the dashboard

The diagnosis dropdown filters the sample counts and descriptive charts. The
measurement-pair selector lets viewers choose features for a scatterplot; a
second selector compares any numeric measurement between diagnosis groups.
Prediction scores and K-means groups use the full dataset, regardless of the
diagnosis filter. The model section now includes cross-validation, class-specific
scores, and a probability-calibration chart. A high correlation or model score
is not evidence of cause and effect. The dashboard is an educational summary,
not a medical tool.

## 6. Important limits

- The test results come from one random split of this dataset, not an
  independent study or new population.
- The data file alone cannot confirm that every row is an independent sample.
  That depends on how samples were collected.
- Several measurements are strongly correlated, so model coefficients may be
  hard to interpret separately.
- Five-fold cross-validation reuses this dataset; it is not external validation.
- The K-means silhouette score indicates overlap, and groups change somewhat
  when the feature set or clustering method changes.
- Statistical associations do not prove causes.

## 7. What to do next

1. **Find independent validation data:** results so far use only this dataset.
   The file has sample IDs but no confirmed person-level grouping information.
   If samples can come from the same person, obtain that information and split
   by person to avoid overly optimistic evaluation.
2. **Review classification errors:** investigate the three malignant-labeled
   test samples the model missed and assess whether probability estimates stay
   reliable on new data.
3. **Refine numeric prediction:** investigate the large area error and compare
   model behavior on a separate dataset. The current cross-validation suggests
   a smaller linear model or regularized regression may be easier to explain;
   the random forest had lower average error but more variation.
4. **Continue cluster checks:** test additional feature sets and clustering
   methods, keeping in mind that different choices change some assignments.

## 8. Conclusion

The data shows clear relationships between diagnosis labels and several cell
measurements, and it supports useful exploratory visualizations and
train/test demonstrations. The results describe this dataset; further
validation and careful study design are needed before drawing conclusions
about new samples or real-world use.
