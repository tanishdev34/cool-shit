---
tags: [ml, viva, assignment-3]
---
# Assignment 3 — HMM, CNN & RNN

[[Assignment 2 - SVM KNN and More|← Assignment 2]] · [[Assignment 4 - Clustering|Assignment 4 →]]

## 1. HMM: classify by likelihood

An HMM models a **sequence** using hidden states and observed values. Each state has an emission distribution, and transitions describe how states change. For classification, train **one HMM per class**, then select the class whose model gives the highest likelihood to the test sequence. The hidden-state number itself is not the class label.

For a tested score above 90% with Multinomial HMM and the full assignment comparison, see [[#5. Assignment experiment: both datasets and both HMMs]].

The assignment uses breast cancer, which is tabular rather than temporal. The following exercise treats the 30 features in their existing order as a sequence of 30 scalar observations. This is artificial: changing feature order changes the model; it does not imply a real time sequence. On this setup the local test score was **85.96%**, so it does not meet 90%; use it to understand the method, not as a promised high-score recipe.

```python
import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

data = load_breast_cancer()                 # Get data and binary labels 0 and 1.
X = data.data
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()                   # Fit scaling on training rows only.
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

models = []                                 # One model for each class.
for label in [0, 1]:
    rows = X_train[y_train == label]        # Select training rows of this class.
    sequences = rows.reshape(-1, 1)         # Stack scalar observations vertically.
    lengths = np.full(len(rows), rows.shape[1])  # Mark each row's sequence boundary.
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, random_state=42)
    model.fit(sequences, lengths)           # Learn states, transitions and emissions.
    models.append(model)

y_pred = []
for row in X_test:
    sequence = row.reshape(-1, 1)           # One patient becomes one sequence.
    scores = []
    for model in models:
        scores.append(model.score(sequence))  # Log-likelihood under this class.
    y_pred.append(np.argmax(scores))         # Index 0 or 1 is the predicted class.

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, zero_division=0))
```

`n_components=2` means two hidden states **inside each model**; `n_iter=100` is the maximum number of training iterations; `diag` uses a diagonal covariance. This example assumes equal class priors. For real sequential data, replace each row with its actual observations and supply its true length. Install `hmmlearn` if needed: `pip install hmmlearn`. HMM fitting may warn about convergence.

### Gaussian vs Multinomial HMM

- `GaussianHMM` models continuous observations with Gaussian distributions.
- Modern `MultinomialHMM` expects **non-negative integer count vectors** for each observation; it is not a drop-in replacement for continuous scaled features. If observations are single categorical IDs, `CategoricalHMM` is the relevant model. Pick a meaningful representation before switching.
- The earlier `Ass3.ipynb` experiment reports breast cancer Gaussian HMM 93.86% and Multinomial HMM 91.23% for its seed-77 80:20 setup. Those numbers belong to that implementation, not the short program above. Its Ionosphere results include scores below 90%.

## 2. CNN on MNIST

CNNs learn local image patterns using filters. MNIST has 28×28 grayscale images and 10 digit classes. This complete example downloads MNIST on first use and needs TensorFlow. Neural network results vary with initialization and environment; the example has **not been benchmarked here**, so 90% is a goal, not a guarantee.

```python
import tensorflow as tf
from tensorflow.keras import layers, models

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train.reshape(-1, 28, 28, 1) / 255.0  # Add channel; scale pixels to 0–1.
X_test = X_test.reshape(-1, 28, 28, 1) / 255.0

model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, (3, 3), activation="relu"),  # Learn 32 local filters.
    layers.MaxPooling2D((2, 2)),                    # Reduce height and width.
    layers.Flatten(),                               # Convert feature maps to a vector.
    layers.Dense(64, activation="relu"),            # Learn combinations of features.
    layers.Dense(10, activation="softmax")          # One probability per digit.
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=5, batch_size=64, validation_split=0.1)
loss, accuracy = model.evaluate(X_test, y_test)
print("Test accuracy:", accuracy)
```

`compile` selects optimization, loss and metric. `sparse_categorical_crossentropy` accepts integer labels 0–9. `fit` updates weights in batches for five passes; its validation subset comes from training data. `evaluate` measures the untouched test set. MNIST's standard train/test split is already supplied.

## 3. RNN on the same MNIST data

Replace only the reshape and model parts of the CNN program. Keep its imports, data loading, compile, fit and evaluate lines. Here each image is treated as a sequence of 28 rows, each containing 28 pixel values.

```python
X_train = X_train / 255.0                    # Shape: samples × 28 steps × 28 features.
X_test = X_test / 255.0

model = models.Sequential([
    layers.Input(shape=(28, 28)),
    layers.SimpleRNN(128),                   # Read rows in order and retain state.
    layers.Dense(10, activation="softmax")   # Predict one of the 10 digits.
])
```

`SimpleRNN` passes a hidden state from one row to the next. If permitted, `layers.LSTM(128)` can replace it to help with longer dependencies. These settings are **unverified starting points**; training and accuracy vary. For CIFAR-10, the data are 32×32 RGB images: change the loader and CNN input to `(32, 32, 3)`; a small MNIST model is not a 90% CIFAR-10 recipe. VGG-16, AlexNet and GoogLeNet are larger CNN architectures from the assignment, not the same as the small CNN above.

## 4. Viva quick answers

- **HMM states and observations?** States are hidden; the observations are visible. Transition probabilities connect states; emission probabilities describe observations given a state.
- **Why `lengths`?** It tells the HMM where each separate sequence ends so transitions are not learned between unrelated patients.
- **CNN vs RNN?** CNNs exploit local patterns; RNNs process ordered steps while carrying a hidden state.
- **Convolution vs pooling?** Convolution learns feature filters; pooling reduces spatial dimensions.
- **Epoch vs batch?** One epoch is a pass over the training set; a batch is a subset used for one weight update.
- **Softmax?** Converts output scores into class probabilities that sum to 1. `argmax` selects the largest.
- **Overfitting?** Training improves while validation performance stops improving or worsens. Consider more data, regularization or stopping earlier.

## 5. Assignment experiment: both datasets and both HMMs

This version follows the feature representation and priors of the PDF report and `Ass3/sample.ipynb`. The earlier `Ass3.ipynb` uses scalar sequences and a different split/seed. The report experiment uses paired Ionosphere measurements and three groups of breast cancer measurements. Run this block independently. Save the UCI Ionosphere data as `ionosphere.data` alongside your script, or give `read_csv` its UCI URL from the question sheet.

```python
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM, MultinomialHMM
from scipy.special import softmax
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class OneTrialHMM(MultinomialHMM):
    def _compute_log_likelihood(self, counts):
        # A single observed symbol contributes its emission probability.
        with np.errstate(divide="ignore"):
            return np.log(self.emissionprob_[:, counts.argmax(axis=1)].T)

def hmm_run(X_train, X_test, y_train, dataset, family, states=2, bins=5, cov="diag"):
    if family == "Gaussian":
        scaler = StandardScaler()
        steps, width = (17, 2) if dataset == "Ionosphere" else (3, 10)
        train = scaler.fit_transform(X_train).reshape(-1, steps, width)
        test = scaler.transform(X_test).reshape(-1, steps, width)
    else:
        # Learn quantiles from training rows. Each feature has its own bin symbols.
        quantiles = np.linspace(0, 1, bins + 1)[1:-1]
        edges = np.quantile(X_train, quantiles, axis=0)
        eye = np.eye(X_train.shape[1] * bins, dtype=int)

        def encode(X):
            codes = np.zeros(X.shape, dtype=int)
            for j in range(X.shape[1]):
                codes[:, j] = j * bins + np.searchsorted(edges[:, j], X[:, j], side="right")
            return eye[codes]                         # One-hot count vectors, one trial.

        train = encode(X_train)
        test = encode(X_test)

    columns = []
    histories = []
    for label in [0, 1]:
        sequences = train[y_train == label]
        steps = sequences.shape[1]
        lengths = [steps] * len(sequences)             # Preserve the sequence boundaries.
        settings = dict(n_components=states, n_iter=40, tol=0.001, random_state=42)
        if family == "Gaussian":
            model = GaussianHMM(covariance_type=cov, min_covar=0.05, **settings)
        else:
            model = OneTrialHMM(n_trials=1, **settings)
        model.fit(sequences.reshape(-1, sequences.shape[-1]), lengths)
        if family == "Multinomial":
            emission = np.maximum(model.emissionprob_, 1e-8)
            model.emissionprob_ = emission / emission.sum(axis=1, keepdims=True)
        prior = np.log(len(sequences) / len(train))
        scores = []
        for sequence in test:
            scores.append(model.score(sequence) + prior)
        columns.append(scores)
        histories.append(-np.array(model.monitor_.history) / sum(lengths))
    probabilities = softmax(np.array(columns).T, axis=1)
    return probabilities, histories

ion = pd.read_csv("ionosphere.data", header=None)
bc = load_breast_cancer()
datasets = {
    "Ionosphere": (ion.iloc[:, :-1].to_numpy(), (ion.iloc[:, -1] == "g").to_numpy(int)),
    "BreastCancer": (bc.data, (bc.target == 0).astype(int)),
}
```

`steps, width` describes the number of observations per patient and the features in each observation. The Multinomial model uses `j * bins` so a bin for feature 0 is distinct from a bin for feature 1. `prior` uses the training class frequency. Softmax converts the two log scores into relative class scores for ranking.

### Compare splits, make a table and plot the best runs

Define `diagnostics` from section 7 before running this. The `tuned` rows reuse the PDF's selected settings. `states, bins, cov` below are in that order. The PDF used 70:30 and 80:20. The earlier notebook also tried 50:50 and 60:40.

```python
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt

settings = {
    ("Ionosphere", 0.3): [(2, 5, "diag"), (1, 8, "diag")],
    ("Ionosphere", 0.2): [(3, 5, "tied"), (1, 8, "diag")],
    ("BreastCancer", 0.3): [(3, 5, "tied"), (3, 3, "diag")],
    ("BreastCancer", 0.2): [(2, 5, "tied"), (1, 3, "diag")],
}
rows = []
best = {}
for dataset, (X, y) in datasets.items():
    for test_size in [0.3, 0.2]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        for i, family in enumerate(["Gaussian", "Multinomial"]):
            configs = {"baseline": (2, 5, "diag"), "tuned": settings[dataset, test_size][i]}
            for phase, config in configs.items():
                scores, histories = hmm_run(X_train, X_test, y_train, dataset, family, *config)
                report = classification_report(y_test, scores.argmax(axis=1),
                                               output_dict=True, zero_division=0)
                weighted = report["weighted avg"]
                accuracy = report["accuracy"]
                auc_score = roc_auc_score(y_test, scores[:, 1])
                rows.append([dataset, test_size, family, phase, accuracy,
                             weighted["precision"], weighted["recall"], weighted["f1-score"],
                             auc_score])
                key = (dataset, family)
                name = f"{dataset}_{family}_{test_size}_{phase}"
                if key not in best or accuracy > best[key][0]:
                    best[key] = (accuracy, y_test, scores, histories, name)

table = pd.DataFrame(rows, columns=["Dataset", "Test fraction", "Model", "Phase",
                                    "Accuracy", "Precision", "Recall", "F1", "AUC"])
print(table.round(4).to_string(index=False))
for _, actual, scores, histories, name in best.values():
    diagnostics(actual, scores, name)
    plt.figure()
    for label, loss in enumerate(histories):
        plt.plot(loss, label=f"Class {label}")
    plt.xlabel("EM iteration")
    plt.ylabel("Negative log likelihood per observation")
    plt.legend()
    plt.savefig(f"loss_{name}.png")
    plt.close()
```

Each family/dataset gets one diagnostic set, using the highest observed test accuracy to describe the completed comparison. Choose production parameters on validation data. For the report's training-side tuning, try 1–3 states, diagonal/tied Gaussian covariance or 3/5/8 multinomial bins. Average weighted F1 over three stratified training folds. The same fitting call can also draw a learning curve:

```python
from sklearn.metrics import f1_score

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
)
fractions = [0.4, 0.7, 1.0]
train_f1 = []
val_f1 = []
for fraction in fractions:
    X_part, y_part = X_fit, y_fit
    if fraction < 1:
        X_part, _, y_part, _ = train_test_split(
            X_fit, y_fit, train_size=fraction, stratify=y_fit, random_state=42
        )
    combined = np.concatenate([X_part, X_val])
    scores, _ = hmm_run(X_part, combined, y_part, dataset, family, *config)
    fit_scores = scores[:len(y_part)]
    val_scores = scores[len(y_part):]
    train_f1.append(f1_score(y_part, fit_scores.argmax(axis=1), average="weighted"))
    val_f1.append(f1_score(y_val, val_scores.argmax(axis=1), average="weighted"))

plt.figure()
plt.plot(fractions, train_f1, "o-", label="Training")
plt.plot(fractions, val_f1, "o-", label="Validation")
plt.xlabel("Fraction of inner training data")
plt.ylabel("Weighted F1")
plt.legend()
plt.show()
```

Set `X_train, y_train, dataset, family, config` to the run you want to inspect; in a script put this plot inside the chosen case. Fractions change only the fitting subset while validation stays fixed.

| PDF report, 80:20 seed 42 | Ionosphere | Breast cancer |
|---|---:|---:|
| Gaussian baseline: 2 states, diag | 83.10% | 92.11% |
| Multinomial tuned: 1 state | 92.96% with 8 bins | 97.37% with 3 bins |

## 6. Compare all five image models

The following uses compact Keras model definitions from `Ass3/Ass3.ipynb`. Your PDF report accompanies the longer PyTorch implementation in `Ass3/sample.ipynb`, with 8 MNIST epochs or 15 CIFAR-10 epochs, training-only channel statistics, CIFAR augmentation, AdamW with cosine decay, and validation early stopping. For exact report settings use that notebook. The Keras versions below are suitable for practicing the architectures and comparisons.

```python
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def inception(x, filters):
    a = layers.Conv2D(filters, 1, padding='same', activation='relu')(x)
    b = layers.Conv2D(filters, 1, padding='same', activation='relu')(x)
    b = layers.Conv2D(filters, 3, padding='same', activation='relu')(b)
    c = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    c = layers.Conv2D(filters, 1, padding='same', activation='relu')(c)
    return layers.Concatenate()([a, b, c])

def build_model(name, classes):
    inp = keras.Input((32, 32, 3))
    if name == 'CNN':
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(inp)
        x = layers.MaxPooling2D()(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation='relu')(x)
    elif name == 'VGG-16':
        x = keras.applications.VGG16(include_top=False, weights=None, input_tensor=inp, input_shape=(32,32,3)).output
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
    elif name == 'RNN':
        x = layers.Reshape((32, 96))(inp)
        x = layers.Bidirectional(layers.LSTM(48))(x)
        x = layers.Dense(96, activation='relu')(x)
    elif name == 'AlexNet':
        x = layers.Conv2D(48, 5, padding='same', activation='relu')(inp)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(192, 3, padding='same', activation='relu')(x)
        x = layers.Conv2D(192, 3, padding='same', activation='relu')(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
    else:  # GoogLeNet-style Inception network
        x = layers.Conv2D(32, 3, padding='same', activation='relu')(inp)
        x = inception(x, 24)
        x = layers.MaxPooling2D()(x)
        x = inception(x, 32)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(128, activation='relu')(x)
    out = layers.Dense(classes, activation='softmax')(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model
```

`inp` is a 32×32 RGB image. The CNN stacks convolution and pooling. VGG-16 uses the Keras convolutional backbone with a small classifier. The RNN reads 32 rows with 96 values per row and an LSTM in both directions. AlexNet-style layers use larger early filters and successive convolution stages. GoogLeNet-style Inception concatenates parallel branches so each output contains features from different neighborhoods. All paths end in ten probabilities.

Run this after defining `build_model` and the two plotting functions in section 7. Pooling and re-splitting matches the submitted split study. Add 0.5 and 0.4 to the split list to cover the two extra ratios in the earlier Keras notebook. Use a smaller dataset for a quick smoke test. The full sweep trains five models per split and dataset.

```python
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

rows = []
for dataset, loader in [("MNIST", keras.datasets.mnist), ("CIFAR10", keras.datasets.cifar10)]:
    (a, b), (c, d) = loader.load_data()
    X = np.concatenate([a, c])
    y = np.concatenate([b, d]).ravel()
    if dataset == "MNIST":
        X = np.pad(X, ((0, 0), (2, 2), (2, 2)))
        X = np.repeat(X[..., None], 3, axis=-1)
    best = {}
    for test_size in [0.3, 0.2]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=42
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.1, stratify=y_train, random_state=43
        )
        X_train = X_train.astype("float32") / 255
        X_val = X_val.astype("float32") / 255
        X_test = X_test.astype("float32") / 255
        for name in ["CNN", "VGG-16", "RNN", "AlexNet", "GoogLeNet"]:
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            model = build_model(name, 10)
            parameter_count = model.count_params()    # Compare model sizes.
            epochs = 8 if dataset == "MNIST" else 15
            stop = keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)
            history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                                epochs=epochs, batch_size=64, callbacks=[stop])
            scores = model.predict(X_test, verbose=0)
            report = classification_report(y_test, scores.argmax(axis=1),
                                           output_dict=True, zero_division=0)
            accuracy = report["accuracy"]
            weighted = report["weighted avg"]
            auc_score = roc_auc_score(y_test, scores, multi_class="ovr", average="macro")
            rows.append([dataset, name, test_size, accuracy, weighted["precision"],
                         weighted["recall"], weighted["f1-score"], auc_score, parameter_count])
            if name not in best or accuracy > best[name][0]:
                best[name] = (accuracy, y_test, scores, history.history, test_size)

    for name, (_, actual, scores, history, test_size) in best.items():
        title = f"{dataset}_{name}_{test_size}"
        print(title)
        print(classification_report(actual, scores.argmax(axis=1), zero_division=0))
        diagnostics(actual, scores, title)
        plot_history(history, title)

table = pd.DataFrame(rows, columns=["Dataset", "Model", "Test fraction", "Accuracy",
                                    "Precision", "Recall", "F1", "Macro OvR AUC", "Parameters"])
print(table.round(4).to_string(index=False))
table.to_csv("assignment3_images.csv", index=False)
```

In the PDF, the trained MNIST CNN reached 99.19% at 70:30 and 99.21% at 80:20. Those runs used the PyTorch notebook's 8-epoch setup. CIFAR-10 is harder. The report also includes external architecture benchmarks, which have their own training setups. Compare models on the same data split and report the measured score.

## 7. Confusion matrix, ROC/AUC and epoch plots

Binary HMM uses class 1 scores. Images use one curve per class, with macro AUC (mean of class AUCs) and a pooled micro curve. The confusion heatmap shows which classes the model mixes up. To plot epoch curves for the short CNN/RNN, assign `history = model.fit(...)` and pass `history.history` to `plot_history`.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay, auc, roc_curve
from sklearn.preprocessing import label_binarize

def diagnostics(y_test, scores, name):
    y_pred = scores.argmax(axis=1)
    display = ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    display.ax_.set_title(name)
    display.figure_.savefig(f"cm_{name}.png")
    plt.close(display.figure_)

    plt.figure()
    if scores.shape[1] == 2:
        fpr, tpr, _ = roc_curve(y_test, scores[:, 1])
        plt.plot(fpr, tpr, label=f"AUC {auc(fpr, tpr):.3f}")
    else:
        actual = label_binarize(y_test, classes=range(scores.shape[1]))
        total_auc = 0
        for label in range(scores.shape[1]):
            fpr, tpr, _ = roc_curve(actual[:, label], scores[:, label])
            class_auc = auc(fpr, tpr)
            total_auc += class_auc
            plt.plot(fpr, tpr, label=f"Class {label}: {class_auc:.3f}")
        fpr, tpr, _ = roc_curve(actual.ravel(), scores.ravel())
        plt.plot(fpr, tpr, "k", label=f"Micro AUC {auc(fpr, tpr):.3f}")
        plt.title(f"{name} | Macro AUC {total_auc / scores.shape[1]:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.savefig(f"roc_{name}.png")
    plt.close()

def plot_history(history, name):
    for metric in ["accuracy", "loss"]:
        plt.figure()
        plt.plot(history[metric], label="Training")
        plt.plot(history["val_" + metric], label="Validation")
        plt.xlabel("Epoch (starting at 0)")
        plt.ylabel(metric)
        plt.legend()
        plt.savefig(f"{metric}_{name}.png")
        plt.close()
```

### Optional HMM cross-validation

Run this within one dataset/family/split case to find the configuration instead of using the saved settings. Replace `config` in the final fit with `chosen`. Each fold refits the sequence preprocessing.

```python
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

if family == "Gaussian":
    options = [(1, "diag"), (1, "tied"), (2, "diag"), (2, "tied"),
               (3, "diag"), (3, "tied")]
else:
    options = [(1, 3), (1, 5), (1, 8), (2, 3), (2, 5), (2, 8),
               (3, 3), (3, 5), (3, 8)]
cv = StratifiedKFold(3, shuffle=True, random_state=42)
best_f1 = -1
for states, option in options:
    config = (states, 5, option) if family == "Gaussian" else (states, option, "diag")
    scores = []
    for fit_idx, val_idx in cv.split(X_train, y_train):
        prob, _ = hmm_run(X_train[fit_idx], X_train[val_idx], y_train[fit_idx],
                          dataset, family, *config)
        scores.append(f1_score(y_train[val_idx], prob.argmax(axis=1), average="weighted"))
    mean = np.mean(scores)
    if mean > best_f1:
        best_f1 = mean
        chosen = config
print(chosen, best_f1)
```

### Inspect individual image errors

Run just after predicting a batch. Here `X_test` contains normalized images, and `scores` rows correspond to `y_test`. This displays one correct image and one error when each exists.

```python
import matplotlib.pyplot as plt
import numpy as np

y_pred = scores.argmax(axis=1)
for title, mask in [("Correct", y_pred == y_test), ("Incorrect", y_pred != y_test)]:
    indices = np.flatnonzero(mask)
    if len(indices) > 0:
        i = indices[0]
        plt.figure()
        plt.imshow(X_test[i].squeeze(), cmap="gray")
        plt.title(f"{title} | Actual {y_test[i]} | Predicted {y_pred[i]}")
        plt.axis("off")
        plt.show()
```

For the standard-split Keras CNN, get `scores` with `model.predict(X_test)`. For the row-sequence RNN, each sample still has its original 2D image shape, so the same plot works.
