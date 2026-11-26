---
tags: [ml, viva, assignment-2]
---
# Assignment 2 — SVM, KNN, MLP & Random Forest

[[Assignment 1 - Naive Bayes and Decision Trees|← Assignment 1]] · [[Assignment 3 - HMM CNN RNN|Assignment 3 →]]

> [!important] What to memorize
> SVM and KNN use the same **split → scale → fit → predict** pattern. Change the import and `model = ...` line. Scaling matters because their distances depend on feature sizes.

For the omitted plots and full experiment, jump to [[#6. ROC and AUC]], [[#7. Learning and loss curves]] or [[#5. Assignment comparison]].

## 1. Complete SVM program

```python
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = load_wine()                         # Load features and labels.
X = data.data                              # Each row is one example.
y = data.target                            # Correct class of each row.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)                                          # Reserve 20% for testing.

scaler = StandardScaler()                  # Prepare standardization.
X_train = scaler.fit_transform(X_train)    # Learn mean/std from training data.
X_test = scaler.transform(X_test)          # Apply the same scaling to test data.

model = SVC(kernel="rbf", C=2, gamma="scale")  # Create the SVM.
model.fit(X_train, y_train)                # Learn the decision boundaries.
y_pred = model.predict(X_test)             # Predict unseen examples.

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
```

For digits, use `from sklearn.datasets import load_digits` and `data = load_digits()`. `load_digits` contains 8×8 images flattened into 64 features; it is different from MNIST.

### Switch to KNN

Replace the SVM import and model line with:

```python
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=5)
```

KNN finds the five closest training examples and uses a majority vote. `n_neighbors` is **k**; try 3, 5 or 7 using a validation set. Scaling makes feature distances comparable.

### Switch to a random forest or MLP

```python
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=150, random_state=42)
```

```python
from sklearn.neural_network import MLPClassifier
model = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
```

A forest votes across many trees; `n_estimators` is the number of trees. MLP is a feedforward neural network; `max_iter` sets the training iteration limit. A convergence warning means training may need more iterations. Scaling is useful for MLP; trees do not need it.

## 2. Tested parameters to remember

The complete program above, with each model substituted and otherwise unchanged, gave these local test results:

| Dataset | RBF SVM, C=2 | KNN, k=5 |
|---|---:|---:|
| Wine | 97.22% | 97.22% |
| Digits | 97.78% | 96.39% |
| Iris | 93.33% | 93.33% |
| Breast cancer | 98.25% | 95.61% |

These are specific to the 80:20 stratified split with seed 42. They are starting points, not guarantees for unknown data. Your existing Assignment 2 experiment also reports wine SVM `C=0.5` and digits SVM `C=2` above 98% on its own split. Do not claim those scores for a different setup.

### SVM parameters and kernels

- `kernel="rbf"`: flexible curved boundary; a strong first choice. `gamma="scale"` controls the influence of each example automatically.
- `kernel="linear"`: straight boundary. `kernel="poly"`: polynomial boundary. `kernel="sigmoid"`: sigmoid boundary. Their performance varies.
- `C=2`: controls the penalty for training errors. A large C can overfit; a small C allows a wider margin with more errors.
- To change the split, set `test_size=0.5`, `0.4`, `0.3` or `0.2`; these correspond to 50:50, 60:40, 70:30 and 80:20 train:test.

## 3. PCA if asked

Insert this **after scaling and before fitting the model**:

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=0.95)              # Keep enough components for 95% variance.
X_train = pca.fit_transform(X_train)       # Learn directions from training data.
X_test = pca.transform(X_test)             # Apply the same directions to test data.
print("Number of components:", pca.n_components_)
```

PCA reduces the number of features; it does not guarantee higher accuracy. Refit and evaluate the model after the transformation.

## 4. Viva quick answers

- **SVM?** Finds a boundary with a large margin between classes. Kernels allow non-linear boundaries.
- **KNN?** Predicts from the labels of nearby training samples. It stores training examples and makes predictions at query time.
- **What is overfitting?** Learning training-specific patterns that do not generalize well to unseen examples.
- **Why scale after splitting?** The scaler must not learn test-set statistics.
- **Random forest vs tree?** A forest combines many randomized trees; a single tree makes one set of splits.
- **What is PCA?** A projection onto directions of high variance; it is unsupervised and does not use class labels.
- **Metrics and plotting?** Use the report and confusion matrix in the program; see [[Assignment 1 - Naive Bayes and Decision Trees#3. Show the tree or confusion matrix]].

## 5. Assignment comparison

This runs both datasets, all four baseline splits, all four SVM kernels, and the tuned and PCA runs. It saves a confusion heatmap for every run and one table of all four metrics. The `tuned` rows reuse the parameters from your submitted notebook, so this script needs no search. The pipeline fits scaling and PCA only on training data. Define `plot_roc` and `learning_plots` from sections 6 and 7, then run this block.

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_wine, load_digits
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

seed = 77
datasets = {"Wine": load_wine(), "Digits": load_digits()}
baseline = {
    "SVM": SVC(probability=True, random_state=seed),
    "MLP": MLPClassifier(hidden_layer_sizes=(64,), max_iter=350,
                         early_stopping=True, random_state=seed),
    "Forest": RandomForestClassifier(n_estimators=180, random_state=seed),
}
rows = []

def compare(phase, classifiers, test_size, use_pca=False):
    # Use identical test rows to compare models at a given split.
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=test_size, stratify=data.target,
        random_state=seed
    )
    for name, classifier in classifiers.items():
        steps = []
        if use_pca or name != "Forest":
            steps.append(("scale", StandardScaler()))
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95)))
        steps.append(("model", clone(classifier)))
        model = Pipeline(steps).fit(X_train, y_train)
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        scores = report["weighted avg"]
        rows.append({
            "Dataset": dataset, "Phase": phase, "Test fraction": test_size,
            "Model": name, "Accuracy": report["accuracy"],
            "Precision": scores["precision"], "Recall": scores["recall"],
            "F1": scores["f1-score"],
        })
        if use_pca:
            rows[-1]["Components"] = model.named_steps["pca"].n_components_
        display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
        display.ax_.set_title(f"{dataset} | {phase} | {name}")
        display.figure_.savefig(f"cm_{dataset}_{phase}_{test_size}_{name}.png")
        plt.close(display.figure_)
        if phase == "tuned":
            plot_roc(model, X_test, y_test, f"{dataset}_{name}")
            learning_plots(model, X_train, y_train, f"{dataset}_{name}")

for dataset, data in datasets.items():
    for test_size in [0.5, 0.4, 0.3, 0.2]:
        compare("baseline", baseline, test_size)

    kernels = {}
    for kernel in ["linear", "poly", "rbf", "sigmoid"]:
        kernels[kernel] = SVC(kernel=kernel, probability=True, random_state=seed)
    compare("kernels", kernels, 0.2)

    C, rate, trees = 0.5, 0.001, 150                # Tuned Wine settings.
    if dataset == "Digits":
        C, rate, trees = 2, 0.01, 300
    tuned = {
        "SVM": SVC(C=C, probability=True, random_state=seed),
        "MLP": MLPClassifier(hidden_layer_sizes=(32,), solver="sgd", max_iter=800,
                             learning_rate_init=rate, momentum=0.9, batch_size=32,
                             random_state=seed),
        "Forest": RandomForestClassifier(n_estimators=trees, random_state=seed),
    }
    compare("tuned", tuned, 0.2)
    tuned["SVM"].set_params(C=2)                  # PCA settings used in your notebook.
    tuned["MLP"].set_params(learning_rate_init=0.01)
    tuned["Forest"].set_params(n_estimators=300)
    compare("pca", tuned, 0.2, use_pca=True)

table = pd.DataFrame(rows)
print(table.round(4).to_string(index=False))
table.to_csv("assignment2_comparison.csv", index=False)
```

Define the two plotting functions below **before running the comparison block**. For a quick lab question, run just the relevant function on your fitted model. In the short SVM program, add `probability=True, random_state=42` when creating the SVM, before `fit`. KNN, MLP and Random Forest already provide probabilities.

## 6. ROC and AUC

ROC shows true positive rate against false positive rate as the score threshold changes. AUC is the area under that curve. Your notebook uses **micro-average** ROC. Treat each class as positive in its own column, then pool all columns into one curve.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

def plot_roc(model, X_test, y_test, name):
    probabilities = model.predict_proba(X_test)           # One column per class.
    actual = label_binarize(y_test, classes=model.classes_)  # Same column order.
    fpr, tpr, _ = roc_curve(actual.ravel(), probabilities.ravel())
    score = auc(fpr, tpr)                                  # Area under the curve.
    plt.figure()
    plt.plot(fpr, tpr, label=f"Micro AUC = {score:.3f}")
    plt.plot([0, 1], [0, 1], "--", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(name)
    plt.legend()
    plt.savefig(f"roc_{name}.png")
    plt.close()
```

The submitted notebook uses `SVC(probability=True)`. In scikit-learn versions that deprecate or remove that option, use `CalibratedClassifierCV(SVC(kernel="rbf", C=2), ensemble=False)` from `sklearn.calibration` for the short SVM example.

For a single multiclass model, call `plot_roc(model, X_test, y_test, "Wine_SVM")`. `ravel()` flattens each matrix to pair every class indicator with its probability. For a binary dataset, use `roc_curve(y_test == model.classes_[1], probabilities[:, 1])` instead.

## 7. Learning and loss curves

A learning curve measures performance as training set size grows. The MLP also records optimization loss at each iteration. The submitted notebook plotted that loss for MLP and learning curves for all three models. The log-loss curve below also gives a comparable loss diagnostic for SVM and Random Forest.

```python
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, learning_curve

def learning_plots(model, X_train, y_train, name):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=77)
    for metric in ["accuracy", "neg_log_loss"]:
        sizes, train, valid = learning_curve(
            model, X_train, y_train, cv=cv, scoring=metric,
            train_sizes=[0.5, 0.75, 1.0]
        )
        if metric == "neg_log_loss":
            train, valid = -train, -valid              # Recover positive log loss.
        plt.figure()
        plt.plot(sizes, train.mean(axis=1), label="Training")
        plt.plot(sizes, valid.mean(axis=1), label="Validation")
        plt.xlabel("Training examples")
        plt.ylabel(metric.replace("neg_", ""))
        plt.legend()
        plt.savefig(f"learning_{name}_{metric}.png")
        plt.close()

    classifier = model.named_steps["model"]           # Get the fitted pipeline model.
    if hasattr(classifier, "loss_curve_"):
        plt.figure()
        plt.plot(classifier.loss_curve_)
        plt.xlabel("Iteration")
        plt.ylabel("Training loss")
        plt.savefig(f"loss_{name}.png")
        plt.close()
```

Use the pipeline from the comparison here so each cross-validation fold learns its own scaling. `max_iter` sets MLP's maximum epochs, `batch_size` sets examples per update, `learning_rate_init` sets the step size, and `momentum` carries part of the previous update with `solver="sgd"`.

| Submitted 80:20 run, seed 77 | Wine SVM / MLP / Forest | Digits SVM / MLP / Forest |
|---|---|---|
| Tuned | 100% / 100% / 97.22% | 98.89% / 98.06% / 97.78% |
| PCA at 95% variance | 100% / 100% / 100% | 98.89% / 98.06% / 97.50% |

The original CSVs under `Ass2/ass2_outputs` also contain the exact baseline, kernel and PCA metrics.

### Optional actual tuning

For a tuning question, use this in place of the pipeline's `fit` line and keep the same test split for evaluation. The keys use `model__` because the classifier is the pipeline's `model` step.

```python
from sklearn.model_selection import GridSearchCV

grid = {
    "model__kernel": ["linear", "rbf"],
    "model__C": [0.5, 2, 10],
    "model__gamma": ["scale", "auto"],
}
search = GridSearchCV(Pipeline(steps), grid, cv=3, scoring="accuracy")
search.fit(X_train, y_train)
model = search.best_estimator_
print(search.best_params_)
```

For SGD MLP use `model__learning_rate_init`, `model__momentum` and `model__batch_size`. For Random Forest use `model__n_estimators`, `model__max_depth` and `model__min_samples_leaf`.
