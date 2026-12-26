"""Reproduce a holdout and subgroup audit without modifying model artifacts."""
from pathlib import Path
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from train_model import prepare_data


def main():
    X, y = prepare_data(Path(__file__).resolve().parent / 'student_performance_dataset.csv')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    estimator = Pipeline([('imputer', SimpleImputer(strategy='median')), ('tree', DecisionTreeClassifier(random_state=42))])
    search = RandomizedSearchCV(estimator, {'tree__max_depth': [3, 5, 7, 10], 'tree__min_samples_leaf': [1, 2, 5, 10], 'tree__criterion': ['gini', 'entropy']}, n_iter=10, cv=5, scoring='accuracy', random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    print(f'Rows: {len(X)}; train: {len(X_train)}; test: {len(X_test)}')
    print(f'Majority baseline accuracy: {baseline.score(X_test, y_test):.4f}')
    print('Best parameters:', search.best_params_)
    print('Confusion matrix (actual rows, predicted columns; Not Placed, Placed):')
    print(confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred, target_names=['Not Placed', 'Placed'], digits=4, zero_division=0))
    print('Gender subgroup observations, not a fairness certification:')
    for value, label in [(0, 'Female'), (1, 'Male')]:
        mask = X_test['gender'].eq(value).to_numpy()
        print(f'{label}: n={mask.sum()}, accuracy={accuracy_score(y_test[mask], pred[mask]):.4f}, '
              f'placed recall={recall_score(y_test[mask], pred[mask], zero_division=0):.4f}, '
              f'placed precision={precision_score(y_test[mask], pred[mask], zero_division=0):.4f}')
    print('Note: one random split cannot establish fairness or real-world generalization.')


if __name__ == '__main__':
    main()
