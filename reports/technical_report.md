# Technical report

## Methodology
- The data had no missing values or duplicate rows. `train.py` drops rows with a missing target or impossible values; missing inputs are imputed (median or most frequent), fitted on training folds only.
- 80/20 random split (seed 42). The data has no restaurant, courier or date field, so grouped or time-aware validation is not possible.
- Numeric features are standardised and categories one-hot encoded inside a pipeline, so preprocessing is fitted on training folds only.
- Hyperparameters and the final model were chosen by 5-fold cross-validated MAE. The test set was not used for selection.

## Model comparison (1,000 unseen records)
| Model | CV MAE | Test MAE | Test RMSE | Test R² |
|---|---|---|---|---|
| Linear Regression | 3.19 | 3.07 | 3.86 | 0.954 |
| SVR | 3.41 | 3.29 | 4.23 | 0.946 |
| Random Forest | 3.89 | 3.66 | 4.65 | 0.934 |
| KNN | 4.23 | 4.09 | 5.23 | 0.917 |
| Decision Tree | 4.96 | 4.71 | 6.05 | 0.888 |
| Mean baseline | 14.44 | 14.42 | 18.12 | -0.001 |

Linear Regression was best, which suggests the relationships in this synthetic data are close to additive and linear.

## Error analysis
90% of absolute errors were within 6.4 minutes; the largest were about 14 minutes. MAE was similar across traffic (2.98-3.11), weather (3.01-3.24) and distance bands (2.95-3.26).

## Excluding post-delivery information
The model takes six named inputs only. `delivery_time_min` is the target and `order_id` is dropped; a test checks this.

## Assumptions
Preparation time is an estimate available when the order is placed. If it is really the measured time, this is leakage and real accuracy would be worse.

## Limitations
Synthetic data, not a live delivery network. No courier, restaurant, location or date information. Inputs outside the training ranges are flagged as unreliable.

## Privacy
The dataset is synthetic and has no names, addresses or contact details. The app does not deliberately save entered or uploaded orders. With real data, remove personal identifiers, restrict access and set a retention period.

## Responsible use
Estimates are not guaranteed arrival times. Do not use them to penalise couriers or restaurants. Validate on real data and monitor errors before any operational use.
