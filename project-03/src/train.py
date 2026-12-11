"""Training, optimizer comparison, history saving and plotting (Phase 2).

Pipeline
--------
1. ``Train_Model``       train one model with one optimizer, validating after every epoch (tasks 5, 6)
2. ``save_history``      save the per-epoch history to CSV (task 7)
3. ``plot_history``      accuracy / loss curves, train vs validation (task 8)
4. ``Run_Experiments``   repeat 1-3 for several optimizers, compare them, keep the best model
5. ``load_best_model``   reload the best model for later use
6. ``Evaluate_Best_Model`` confusion matrix, per-class metrics, misclassified samples (validation only)

Run from the project root (project-03/)::

    python src/train.py --epochs 10

The test split is never used here; it is reserved for the final evaluation (Phase 5).
"""

import argparse
import json
import shutil
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from model import Create_Model, keras      # importing model first sets the Keras backend
from config import figures_dir

# ------------------------------------------------------------------ paths
RESULTS_DIR = figures_dir.parent                       # project-03/results
OPT_DIR = RESULTS_DIR / "optimizers"                   # per-optimizer history CSVs + checkpoints
OPT_FIG_DIR = figures_dir / "optimizers"               # per-optimizer figures
BEST_MODEL_PATH = RESULTS_DIR / "best_model.keras"     # best model over all optimizers (git-ignored)
BEST_INFO_PATH = RESULTS_DIR / "best_model_info.json"  # which optimizer/epoch it came from
SEED = 42

# -------------------------------------------------- optimizers to compare
# Every optimizer uses the same learning rate, so the comparison isolates the
# optimization algorithm itself (learning rates are not tuned per optimizer).
OPTIMIZER_CONFIGS = [
    {"label": "SGD",          "name": "SGD",      "kwargs": {}},
    {"label": "SGD_momentum", "name": "SGD",      "kwargs": {"momentum": 0.9}},
    {"label": "RMSprop",      "name": "RMSprop",  "kwargs": {}},
    {"label": "Adagrad",      "name": "Adagrad",  "kwargs": {}},
    {"label": "Adam",         "name": "Adam",     "kwargs": {}},
    {"label": "AdamW",        "name": "AdamW",    "kwargs": {}},
]


# ================================================================= helpers
def set_seed(seed=SEED):
    """Seed Keras/TensorFlow and, if available, PyTorch (the DataLoader shuffling)."""
    keras.utils.set_random_seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except Exception:                      # torch missing or unusable: Keras seed is enough
        pass


def _show_table(df):
    """Display a table nicely in a notebook, print it elsewhere."""
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string())


def _finish(fig, save_path, show):
    """Save a figure, then show it (notebook) or close it (script)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return save_path


def _to_numpy(t):
    """torch / tf tensor or ndarray -> ndarray."""
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


# ================================================================== data
def get_loaders(batch_size=32):
    """Reuse the Phase 1 pipeline. Returns (train_loader, val_loader, train, val) -
    the test split is built but never returned, so it stays untouched."""
    from data_loader import DatasetManager, create_datasets, create_dataloaders
    from preprocessing import Preprocessor

    DatasetManager().download_and_split_data()          # skips the download if data/ is complete
    train_tf, eval_tf = Preprocessor().get_transforms()
    train, val, test = create_datasets(train_tf, eval_tf)
    train_loader, val_loader, _ = create_dataloaders(train, val, test, batch_size=batch_size)
    return train_loader, val_loader, train, val


# ======================================================= tasks 5 and 6: training
def Train_Model(train_loader, val_loader, optimizer_name="Adam", epochs=10,
                learning_rate=0.001, label=None, **optimizer_kwargs):
    """Train a fresh baseline CNN with one optimizer, validating after every epoch.

    Keras ``fit`` runs the whole loop (forward, loss, backward, optimizer step) and
    evaluates ``val_loader`` at the end of each epoch. The checkpoint with the
    highest validation accuracy is written to ``results/optimizers/<label>_best.keras``.

    Returns
    -------
    (keras.Model, pandas.DataFrame, float)
        The trained model (last epoch), the per-epoch history, and the training time in seconds.
    """
    label = label or optimizer_name
    OPT_DIR.mkdir(parents=True, exist_ok=True)

    keras.backend.clear_session()          # free memory / reset layer names between runs
    set_seed()                             # identical initial weights for every optimizer
    model, lossfun, optimizer = Create_Model(optimizer_name, learning_rate, **optimizer_kwargs)

    checkpoint = keras.callbacks.ModelCheckpoint(
        OPT_DIR / f"{label}_best.keras",
        monitor="val_accuracy", mode="max", save_best_only=True,
    )

    start = time.time()
    history = model.fit(
        train_loader,
        validation_data=val_loader,        # validation after every epoch
        epochs=epochs,
        callbacks=[checkpoint],
        verbose=2,
    )
    seconds = time.time() - start

    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", range(1, len(hist) + 1))   # epochs numbered from 1
    return model, hist, seconds


# ============================================================ task 7: history
def save_history(hist, label, path=None):
    """Save one run's per-epoch history as CSV."""
    path = path or OPT_DIR / f"history_{label}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    hist.to_csv(path, index=False)
    return path


# ============================================================== task 8: curves
def plot_history(hist, label, save_path=None, show=True):
    """Loss and accuracy curves (train vs validation) with the best epoch marked."""
    save_path = save_path or OPT_FIG_DIR / f"curves_{label}.png"
    best_epoch = int(hist.loc[hist["val_accuracy"].idxmax(), "epoch"])

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for a, metric, title in ((ax[0], "loss", "Loss"), (ax[1], "accuracy", "Accuracy")):
        a.plot(hist["epoch"], hist[metric], label="Train")
        a.plot(hist["epoch"], hist[f"val_{metric}"], label="Validation")
        a.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
        a.set_xlabel("Epochs")
        a.set_ylabel(title)
        a.set_title(f"{label} - {title}")
        a.legend()
    return _finish(fig, save_path, show)


# ====================================================== optimizer comparison
def summarize_runs(runs, seconds):
    """One row per optimizer, ranked by best validation accuracy (ties: lower val loss)."""
    rows = []
    for label, hist in runs.items():
        best = hist.loc[hist["val_accuracy"].idxmax()]
        rows.append({
            "optimizer": label,
            "best_epoch": int(best["epoch"]),
            "best_val_accuracy": best["val_accuracy"],
            "val_loss_at_best": best["val_loss"],
            "train_accuracy_at_best": best["accuracy"],
            "final_train_accuracy": hist["accuracy"].iloc[-1],
            "final_val_accuracy": hist["val_accuracy"].iloc[-1],
            "train_seconds": round(seconds[label], 1),
        })
    df = pd.DataFrame(rows).sort_values(["best_val_accuracy", "val_loss_at_best"],
                                        ascending=[False, True])
    return df.set_index("optimizer")


def plot_comparison(runs, summary, save_path=OPT_FIG_DIR / "comparison.png", show=True):
    """Validation accuracy / loss of all optimizers + a bar chart of their best accuracy."""
    fig, ax = plt.subplots(1, 3, figsize=(20, 5))
    for label, hist in runs.items():
        ax[0].plot(hist["epoch"], hist["val_accuracy"], label=label)
        ax[1].plot(hist["epoch"], hist["val_loss"], label=label)
    ax[0].set_title("Validation accuracy")
    ax[1].set_title("Validation loss")
    for a in ax[:2]:
        a.set_xlabel("Epochs")
        a.legend()
        a.grid(alpha=0.3)
    ax[0].set_ylabel("Accuracy")
    ax[1].set_ylabel("Loss")

    ax[2].barh(summary.index, summary["best_val_accuracy"], color="tab:blue")
    ax[2].invert_yaxis()                                   # best optimizer on top
    ax[2].set_xlim(summary["best_val_accuracy"].min() - 0.05, 1.0)
    ax[2].set_title("Best validation accuracy")
    for i, v in enumerate(summary["best_val_accuracy"]):
        ax[2].text(v, i, f" {v:.3f}", va="center")
    return _finish(fig, save_path, show)


# =================================================== best model: save / load
def _save_best(best_label, configs, runs, summary, learning_rate):
    """Copy the best checkpoint, write its info, and export the Issue's baseline files."""
    shutil.copy2(OPT_DIR / f"{best_label}_best.keras", BEST_MODEL_PATH)

    cfg = next(c for c in configs if c["label"] == best_label)
    row = summary.loc[best_label]
    info = {
        "label": best_label,
        "optimizer": cfg["name"],
        "optimizer_kwargs": cfg["kwargs"],
        "learning_rate": learning_rate,
        "best_epoch": int(row["best_epoch"]),
        "val_accuracy": float(row["best_val_accuracy"]),
        "val_loss": float(row["val_loss_at_best"]),
        "model_path": str(BEST_MODEL_PATH),
    }
    BEST_INFO_PATH.write_text(json.dumps(info, indent=2))

    # Files requested by Issue #3, taken from the best run
    save_history(runs[best_label], best_label, RESULTS_DIR / "baseline_history.csv")
    plot_history(runs[best_label], best_label,
                 save_path=figures_dir / "baseline_training_curves.png", show=False)
    return info


def load_best_model():
    """Reload the best model saved by ``Run_Experiments``.

    Returns (keras.Model, dict). Example::

        model, info = load_best_model()
        probs = model.predict(batch)          # batch: float32, shape [N, 64, 64, 3]
    """
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"{BEST_MODEL_PATH} not found - run Run_Experiments first.")
    model = keras.models.load_model(BEST_MODEL_PATH)
    info = json.loads(BEST_INFO_PATH.read_text())
    return model, info


# ============================================================== full experiment
def Run_Experiments(train_loader, val_loader, configs=OPTIMIZER_CONFIGS, epochs=10,
                    learning_rate=0.001, show=True):
    """Train one model per optimizer, save tables and plots, and keep the best model.

    Returns
    -------
    (dict, pandas.DataFrame, dict)
        ``runs``: label -> history table, ``summary``: ranked comparison table,
        ``info``: description of the saved best model.
    """
    runs, seconds = {}, {}

    for cfg in configs:
        label = cfg["label"]
        print(f"\n{'=' * 70}\nOptimizer: {label}   ({cfg['name']} {cfg['kwargs']}, lr={learning_rate})\n{'=' * 70}")

        _, hist, sec = Train_Model(train_loader, val_loader, cfg["name"], epochs,
                                   learning_rate, label=label, **cfg["kwargs"])
        runs[label], seconds[label] = hist, sec

        save_history(hist, label)                      # task 7
        plot_history(hist, label, show=show)           # task 8
        _show_table(hist.round(4))                     # per-optimizer table

    summary = summarize_runs(runs, seconds)
    summary.to_csv(RESULTS_DIR / "optimizer_comparison.csv")
    plot_comparison(runs, summary, show=show)
    print("\nOptimizer ranking (best validation accuracy):")
    _show_table(summary.round(4))

    info = _save_best(summary.index[0], configs, runs, summary, learning_rate)
    print(f"\nBest optimizer: {info['label']} | epoch {info['best_epoch']} | "
          f"val_accuracy {info['val_accuracy']:.4f} | saved to {BEST_MODEL_PATH}")
    return runs, summary, info


# ================================================ evaluation (validation only)
def get_predictions(model, loader):
    """Predict a whole loader. Returns (y_true, y_pred).
    The loader must not shuffle, so the order matches ``dataset.samples``."""
    y_true, y_pred = [], []
    for x, y in loader:
        probs = model.predict_on_batch(_to_numpy(x))
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(_to_numpy(y))
    return np.concatenate(y_true), np.concatenate(y_pred)


def plot_generalization_gap(hist, label, save_path=None, show=True):
    """Train/validation gap per epoch (a growing loss gap signals overfitting)."""
    save_path = save_path or OPT_FIG_DIR / f"gap_{label}.png"
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    ax[0].plot(hist["epoch"], hist["accuracy"] - hist["val_accuracy"], marker="o")
    ax[0].set_title(f"{label} - accuracy gap (train - validation)")
    ax[1].plot(hist["epoch"], hist["val_loss"] - hist["loss"], marker="o", color="tab:red")
    ax[1].set_title(f"{label} - loss gap (validation - train)")
    for a in ax:
        a.axhline(0, color="gray", linestyle="--")
        a.set_xlabel("Epochs")
        a.set_ylabel("Gap")
    return _finish(fig, save_path, show)


def plot_confusion_matrix(y_true, y_pred, class_names,
                          save_path=figures_dir / "baseline_confusion_matrix.png", show=True):
    """Row-normalised confusion matrix (each row = a true class, sums to 1). Returns raw counts."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation confusion matrix (row-normalized)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    _finish(fig, save_path, show)
    return cm


def top_confusions(cm, class_names, k=5):
    """The k most frequent mistakes: true class -> class the model predicted."""
    rows = [(class_names[i], class_names[j], int(cm[i, j]), round(cm[i, j] / cm[i].sum(), 3))
            for i in range(len(class_names)) for j in range(len(class_names))
            if i != j and cm[i, j] > 0]
    df = pd.DataFrame(rows, columns=["true", "predicted_as", "count", "share_of_true_class"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def plot_per_class_metrics(y_true, y_pred, class_names,
                           save_path=figures_dir / "baseline_per_class_metrics.png", show=True):
    """Precision / recall / F1 per class. Returns the metrics table."""
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T.loc[class_names, ["precision", "recall", "f1-score", "support"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    df[["precision", "recall", "f1-score"]].plot(kind="barh", ax=ax)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Score")
    ax.set_title("Validation metrics per class")
    ax.grid(axis="x", alpha=0.3)
    _finish(fig, save_path, show)
    return df.round(3)


def plot_misclassified(dataset, y_true, y_pred, class_names, n=12, seed=SEED,
                       save_path=figures_dir / "baseline_misclassified.png", show=True):
    """A random sample of validation images the model got wrong (original, un-normalised pixels)."""
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("No misclassified samples.")
        return None
    pick = np.random.default_rng(seed).choice(wrong, size=min(n, len(wrong)), replace=False)

    cols = 6
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, idx in zip(axes, pick):
        path, _ = dataset.samples[idx]                     # ImageFolder keeps each file path
        a.imshow(Image.open(path).convert("RGB"))
        a.set_title(f"true: {class_names[y_true[idx]]}\npred: {class_names[y_pred[idx]]}", fontsize=9)
    fig.tight_layout()
    return _finish(fig, save_path, show)


def Evaluate_Best_Model(val_loader, val_dataset, show=True):
    """Evaluate the saved best model on the validation split (never the test split).

    Returns (accuracy, top_confusions_table, per_class_metrics_table).
    """
    model, info = load_best_model()
    class_names = val_dataset.classes
    y_true, y_pred = get_predictions(model, val_loader)

    accuracy = float((y_true == y_pred).mean())
    print(f"Best model: {info['label']} | validation accuracy: {accuracy:.4f}")

    cm = plot_confusion_matrix(y_true, y_pred, class_names, show=show)
    confusions = top_confusions(cm, class_names)
    per_class = plot_per_class_metrics(y_true, y_pred, class_names, show=show)
    plot_misclassified(val_dataset, y_true, y_pred, class_names, show=show)
    return accuracy, confusions, per_class


# ===================================================================== CLI
def main():
    import matplotlib
    matplotlib.use("Agg")                                  # no display when run as a script

    parser = argparse.ArgumentParser(description="Compare optimizers for the baseline CNN.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--optimizers", nargs="*", default=None,
                        help="subset of labels to run, e.g. --optimizers Adam SGD_momentum")
    args = parser.parse_args()

    configs = [c for c in OPTIMIZER_CONFIGS
               if args.optimizers is None or c["label"] in args.optimizers]

    train_loader, val_loader, _, val = get_loaders(args.batch_size)
    Run_Experiments(train_loader, val_loader, configs, args.epochs, args.lr, show=False)
    Evaluate_Best_Model(val_loader, val, show=False)


if __name__ == "__main__":
    main()
