# Model evaluation and limitations

Run `python train_model.py` to reproduce the evaluation and regenerate the model artifacts. The training script removes exact duplicate records, uses a stratified 80/20 holdout split (random seed 42), and performs randomized five-fold cross-validation on the training set only. Median imputation is fitted inside each cross-validation fold. It prints the selected parameters, train and test accuracy, majority-class baseline, confusion matrix and classification report.

On the included dataset, a local run with scikit-learn 1.8.0 found 9,950 distinct records, 7,960 training and 1,990 test records. The selected tree had 80.75% holdout accuracy versus a 51.21% majority-class baseline. The confusion matrix (actual rows, predicted columns, class order Not Placed / Placed) was [[818, 201], [182, 789]]. The Placed class had approximately 0.80 precision, 0.81 recall and 0.80 F1. Results may vary by dependency version. These are observations on this split, not a guarantee of future performance.

The dataset's provenance and representativeness have not been independently established. A random split cannot rule out all leakage or demonstrate generalization to future cohorts, colleges or populations. Gender and academic inputs may introduce bias; subgroup fairness, temporal validation, calibration and external validation remain unverified. A tree's reported probability can be extreme and is not necessarily calibrated. This educational demo must not be used to make actual hiring or admission decisions. Check whether each feature is available at prediction time.

The deployed model artifacts are separate from this training script. Updating the script does not automatically retrain or replace the existing deployment model; regenerate artifacts and validate them before deploying a new model.

## Detailed error and subgroup audit

Run `python audit_holdout.py` to reproduce this analysis without writing or replacing model artifacts. It reruns the same cross-validation search and holdout split. On scikit-learn 1.8.0, the Placed class precision was 79.70%, recall 81.26% and F1 80.47%. The held-out confusion matrix contained 201 false positives (predicted Placed but actual Not Placed) and 182 false negatives (predicted Not Placed but actual Placed).

For the dataset's recorded binary gender groups, the female group had 956 holdout examples, 81.90% accuracy and 83.59% Placed recall; the male group had 1,034 examples, 79.69% accuracy and 79.23% Placed recall. These are descriptive results on this particular split, not evidence of fairness, causal effects, statistical significance or model fitness for selection. The dataset only supports the listed binary categories. Group differences, dataset provenance, feature timing, calibration, external and temporal validation need further study. Gender is used by the current model; the project must not be used for actual placement or hiring decisions.
