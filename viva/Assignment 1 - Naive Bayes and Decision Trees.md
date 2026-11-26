---
tags: [ml, viva, assignment-1]
---
# Assignment 1 — Naive Bayes & Decision Trees

> [!tip] The pattern to remember
> **Load → split → scale if needed → create model → fit → predict → evaluate.**
> Next: [[Assignment 2 - SVM KNN and More]] · [[Assignment 3 - HMM CNN RNN]] · [[Assignment 4 - Clustering]]

## Colab: load your saved tools

First mount Google Drive, then add the folder containing `sklearnall.py` and `printline_helper.py` to Python's search path:

```python
from google.colab import drive
import sys

drive.mount("/content/drive")
sys.path.insert(0, "/content/drive/MyDrive/printline_tools")

from sklearnall import *
from printline_helper import printline
```

Run this in each new Colab runtime. It assumes both helper files already exist in that Drive folder, along with any packages and configuration they need. For example, `printline("Explain PCA simply")` calls your saved helper.

## 1. One complete program: switch the model

This uses Iris. To use breast cancer, change the dataset lines as shown below. Run the program once for each model; only uncomment one model line at a time.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the data and separate inputs from the correct answers.
data = load_iris()
X = data.data
y = data.target

# Keep 20% aside for testing; stratify preserves class proportions.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Learn scaling from training data only, then use the same scaling on test data.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Choose one model.
model = GaussianNB()
# model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
# model = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=42)

model.fit(X_train, y_train)       # Learn from training examples.
y_pred = model.predict(X_test)    # Predict the unseen test examples.

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
```

**Change dataset:** replace the first import with `from sklearn.datasets import load_breast_cancer` and `data = load_iris()` with `data = load_breast_cancer()`.

### What each part means

- `X` contains the input features; `y` contains the known class for each row.
- `test_size=0.2` keeps 20% unseen; `random_state=42` makes this split repeatable. `stratify=y` maintains the class balance in both parts.
- `fit_transform` learns the mean and standard deviation from training data and scales it. `transform` applies those same values to test data. Scaling is useful for many models but is not required for a decision tree.
- `fit` trains; `predict` produces class labels. The report gives per-class precision, recall and F1. Matrix rows are actual classes; columns are predicted classes.

### Tested starting points

Using **exactly the program above**, including its split and scaling:

| Dataset | Gaussian NB | Tree: Gini, depth 4 |
|---|---:|---:|
| Iris | 96.67% | 93.33% |
| Breast cancer | 92.98% | 93.86% |

These are held-out test scores from a local run, not guarantees for another dataset or split. Tree depth controls complexity: too small can underfit, too large can overfit. Try `max_depth=3`, `4`, or `None` if needed, selecting using training/validation data, not repeatedly tuning on the test set.

## 2. The three Naive Bayes variants

**GaussianNB** assumes continuous features follow a Gaussian distribution within each class; good first choice for Iris and breast cancer.

**MultinomialNB** expects non-negative features, usually counts such as word frequencies. For both datasets in the assignment, remove the scaling block and use the original non-negative features. The report selected `alpha=5.0` for both Iris and breast cancer.

```python
from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB(alpha=5.0)
```

**BernoulliNB** is for binary features, e.g. whether a word is present. To reproduce the assignment, replace the standard scaling block with Min-Max scaling, then choose the parameters for the dataset:

```python
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = BernoulliNB(alpha=0.5, binarize=None)  # Iris
# model = BernoulliNB(alpha=0.001, binarize=0.3)  # Breast cancer
```

`alpha` is smoothing: it prevents zero probabilities. `binarize=0.3` applies a threshold; `binarize=None` leaves the scaled values unchanged. The latter reproduces the Iris assignment, although continuous inputs are not the usual binary representation for Bernoulli NB.

### Assignment 1 report: selected settings and test accuracy

All results below use the report's 80:20 stratified split with `random_state=42`. The parameters were selected using 5-fold cross-validation on the training set; the accuracy shown is on the held-out test set.

| Dataset | Model | Preprocessing | Selected parameters | Test accuracy |
|---|---|---|---|---:|
| Iris | Gaussian NB | StandardScaler | `var_smoothing=1e-9` | 96.67% |
| Iris | Multinomial NB | None | `alpha=5.0` | 100.00% |
| Iris | Bernoulli NB | MinMaxScaler | `alpha=0.5, binarize=None` | 93.33% |
| Iris | Decision tree, Gini or entropy | None | `max_depth=2, max_features="sqrt", min_samples_leaf=1, min_samples_split=2` | 93.33% |
| Breast cancer | Gaussian NB | StandardScaler | `var_smoothing=1e-9` | 92.98% |
| Breast cancer | Multinomial NB | None | `alpha=5.0` | 92.98% |
| Breast cancer | Bernoulli NB | MinMaxScaler | `alpha=0.001, binarize=0.3` | 92.11% |
| Breast cancer | Decision tree, Gini | None | `max_depth=4, max_features=None, min_samples_leaf=1, min_samples_split=2` | 93.86% |
| Breast cancer | Decision tree, entropy | None | `max_depth=8, max_features="log2", min_samples_leaf=2, min_samples_split=10` | 96.49% |

For the decision trees, also set `criterion` to the listed criterion and `random_state=42`. These scores belong to this split and setup; they are not guaranteed for another split.

### Optional tuning code from the assignment

Run this before predicting if tuning is explicitly asked. This example tunes tree depth and leaf size. For NB, replace `params` with the appropriate row below.

```python
from sklearn.model_selection import GridSearchCV
import pandas as pd

params = {"max_depth": [2, 4, None], "min_samples_leaf": [1, 2]}
search = GridSearchCV(model, params, cv=5, scoring="accuracy")
search.fit(X_train, y_train)                  # Compare settings on training folds.
model = search.best_estimator_               # Best model, refitted on all training rows.
print(search.best_params_)
trials = pd.DataFrame(search.cv_results_)    # One row per parameter combination.
trials = trials.sort_values("rank_test_score")
trials.to_csv("tuning.csv", index=False)
```

When tuning a model that needs scaling, fit the scaler inside each fold with a pipeline, as shown in [[Assignment 2 - SVM KNN and More#5. Assignment comparison]]. Pass raw inputs to that pipeline and prefix the grid keys with `model__`.

| Model | Small grid to try |
|---|---|
| Gaussian NB | `{"var_smoothing": [1e-9, 1e-7]}` |
| Multinomial NB | `{"alpha": [1, 5]}` |
| Bernoulli NB | `{"alpha": [0.5, 2], "binarize": [0.25, 0.3, 0.5]}` |

For the submitted tree tuning plot, run this after saving the trials.

```python
import matplotlib.pyplot as plt

top = trials.head(10)
plt.barh(top["params"].astype(str), top["mean_test_score"])
plt.xlabel("Mean CV accuracy")
plt.tight_layout()
plt.savefig("tree_tuning.png")
plt.show()
```

## 3. Show the tree or confusion matrix

After fitting a **decision tree**, display its splits:

```python
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

plt.figure(figsize=(14, 7))
plot_tree(model, feature_names=data.feature_names, class_names=data.target_names, filled=True, impurity=True)
plt.savefig("decision_tree.png", bbox_inches="tight")
plt.show()
```

For any classifier, display a confusion matrix:

```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=data.target_names)
plt.savefig("confusion.png", bbox_inches="tight")
plt.show()
```

## 4. Viva quick answers

- **Naive Bayes?** Uses Bayes' theorem and assumes features are conditionally independent given the class.
- **Decision tree?** Repeatedly splits features to make child groups purer; a leaf gives a prediction.
- **Gini vs entropy?** Both measure impurity. `criterion` chooses the split measure; lower impurity means a purer group.
- **Accuracy?** Correct predictions / all predictions. **Precision:** TP / (TP + FP). **Recall:** TP / (TP + FN). **F1:** harmonic mean of precision and recall.
- **Why split first?** To evaluate on unseen examples and avoid leaking test information into preprocessing or model selection.
- **CSV instead?** Use `pd.read_csv("file.csv")`, `X = df.drop(columns=["target"])`, `y = df["target"]`; encode categorical inputs and handle missing values using training data only.

## 5. Run all ten cases and save the results

This compact sweep uses the saved parameters, generates one confusion heatmap for each case and saves a tree diagram for every Gini and entropy run.

```python
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

rows = []
for name, data in [("Iris", load_iris()), ("Cancer", load_breast_cancer())]:
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, stratify=data.target, random_state=42
    )
    alpha, threshold = 0.5, None
    gini = dict(max_depth=2, max_features="sqrt")
    entropy = gini
    if name == "Cancer":
        alpha, threshold = 0.001, 0.3
        gini = dict(max_depth=4)
        entropy = dict(max_depth=8, max_features="log2", min_samples_leaf=2, min_samples_split=10)
    models = {
        "Gaussian": make_pipeline(StandardScaler(), GaussianNB()),
        "Multinomial": MultinomialNB(alpha=5),
        "Bernoulli": make_pipeline(MinMaxScaler(), BernoulliNB(alpha=alpha, binarize=threshold)),
        "Gini": DecisionTreeClassifier(criterion="gini", random_state=42, **gini),
        "Entropy": DecisionTreeClassifier(criterion="entropy", random_state=42, **entropy),
    }
    for label, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        weighted = report["weighted avg"]
        rows.append([name, label, report["accuracy"], weighted["precision"],
                     weighted["recall"], weighted["f1-score"]])

        display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred,
                                                          display_labels=data.target_names)
        display.figure_.savefig(f"cm_{name}_{label}.png")
        plt.close(display.figure_)
        if isinstance(model, DecisionTreeClassifier):
            plt.figure(figsize=(14, 7))
            plot_tree(model, feature_names=data.feature_names, class_names=data.target_names,
                      filled=True, impurity=True)
            plt.savefig(f"tree_{name}_{label}.png", bbox_inches="tight")
            plt.close()

table = pd.DataFrame(rows, columns=["Dataset", "Model", "Accuracy", "Precision", "Recall", "F1"])
print(table.round(4).to_string(index=False))
table.to_csv("assignment1_summary.csv", index=False)
```

`make_pipeline` pairs each scaler with its model. It scales the training rows during fitting and applies the same transformation during prediction. The table's precision, recall and F1 are weighted by class support, as in your submission.
