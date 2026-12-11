"""Training, history saving and plotting for the baseline CNN (Phase 2)."""

import os

import pandas as pd
import matplotlib.pyplot as plt

from model import build_baseline_cnn, compile_model, keras
from config import figures_dir

RESULTS_DIR = figures_dir.parent 
SEED = 42


def Train_Model(train_loader, val_loader, epochs=10, learning_rate=1e-3):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    keras.utils.set_random_seed(SEED)
    net = compile_model(build_baseline_cnn(), learning_rate=learning_rate)

    checkpoint = keras.callbacks.ModelCheckpoint(
        RESULTS_DIR / "baseline_best.keras",
        monitor="val_accuracy", mode="max", save_best_only=True,
    )
    history = net.fit(
        train_loader,
        validation_data=val_loader,
        epochs=epochs,
        callbacks=[checkpoint],
        verbose=2,
    )
    return net, history


def save_history(history, path=RESULTS_DIR / "baseline_history.csv"):
    """history آموزش رو توی یه CSV ذخیره می‌کنه (تسک ۷) و جدولش رو برمی‌گردونه."""
    os.makedirs(path.parent, exist_ok=True)
    hist = pd.DataFrame(history.history)
    hist.insert(0, "epoch", range(1, len(hist) + 1))     # epoch از ۱ شروع می‌شه
    hist.to_csv(path, index=False)
    return hist


def plot_history(hist, save_path=figures_dir / "baseline_training_curves.png", show=True):
    """نمودار loss و accuracy برای train و validation (تسک ۸)."""
    os.makedirs(save_path.parent, exist_ok=True)

    # بهترین epoch = همونی که چک‌پوینت ذخیره کرده (بالاترین val_accuracy)
    best_epoch = int(hist.loc[hist["val_accuracy"].idxmax(), "epoch"])

    fig, ax = plt.subplots(1, 2, figsize=(15, 5))

    # Loss
    ax[0].plot(hist["epoch"], hist["loss"], label="Train")
    ax[0].plot(hist["epoch"], hist["val_loss"], label="Validation")
    ax[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("Loss")
    ax[0].set_title("Training and Validation Loss")
    ax[0].legend()

    # Accuracy
    ax[1].plot(hist["epoch"], hist["accuracy"], label="Train")
    ax[1].plot(hist["epoch"], hist["val_accuracy"], label="Validation")
    ax[1].axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax[1].set_xlabel("Epochs")
    ax[1].set_ylabel("Accuracy")
    ax[1].set_title("Model Performance")
    ax[1].legend()

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return save_path

import numpy as np
import seaborn as sns
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report


def get_predictions(net, loader):
    """پیش‌بینی روی کل loader (بدون shuffle، پس ترتیب با دیتاست یکیه) -> (y_true, y_pred)."""
    y_true, y_pred = [], []
    for x, y in loader:
        probs = net.predict_on_batch(x.numpy())
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(y.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def plot_generalization_gap(hist, save_path=figures_dir / "baseline_generalization_gap.png", show=True):
    """شکاف train و validation در هر epoch (نشونه‌ی overfitting)."""
    os.makedirs(save_path.parent, exist_ok=True)
    acc_gap = hist["accuracy"] - hist["val_accuracy"]      # مثبت و بزرگ = train بهتر از validation
    loss_gap = hist["val_loss"] - hist["loss"]             # مثبت و بزرگ = validation بدتر از train

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    ax[0].plot(hist["epoch"], acc_gap, marker="o")
    ax[0].axhline(0, color="gray", linestyle="--")
    ax[0].set_title("Accuracy gap (train - validation)")
    ax[0].set_xlabel("Epochs")
    ax[0].set_ylabel("Gap")

    ax[1].plot(hist["epoch"], loss_gap, marker="o", color="tab:red")
    ax[1].axhline(0, color="gray", linestyle="--")
    ax[1].set_title("Loss gap (validation - train)")
    ax[1].set_xlabel("Epochs")
    ax[1].set_ylabel("Gap")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return save_path


def plot_confusion_matrix(y_true, y_pred, class_names,
                          save_path=figures_dir / "baseline_confusion_matrix.png", show=True):
    """Confusion matrix نرمال‌شده (هر سطر = یه کلاس واقعی، جمع هر سطر = ۱)."""
    os.makedirs(save_path.parent, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Validation confusion matrix (row-normalized)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return cm


def top_confusions(cm, class_names, k=5):
    """k تا از بدترین اشتباه‌ها: کلاس واقعی -> کلاسی که مدل گفته."""
    rows = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if i != j and cm[i, j] > 0:
                rows.append((class_names[i], class_names[j], int(cm[i, j]), round(cm[i, j] / cm[i].sum(), 3)))
    df = pd.DataFrame(rows, columns=["true", "predicted_as", "count", "share_of_true_class"])
    return df.sort_values("count", ascending=False).head(k).reset_index(drop=True)


def plot_per_class_metrics(y_true, y_pred, class_names,
                           save_path=figures_dir / "baseline_per_class_metrics.png", show=True):
    """Precision، Recall و F1 هر کلاس."""
    os.makedirs(save_path.parent, exist_ok=True)
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   output_dict=True, zero_division=0)
    df = pd.DataFrame(report).T.loc[class_names, ["precision", "recall", "f1-score", "support"]]

    fig, ax = plt.subplots(figsize=(10, 7))
    df[["precision", "recall", "f1-score"]].plot(kind="barh", ax=ax)
    ax.set_xlim(0, 1)
    ax.invert_yaxis()                                  # ترتیب الفبایی از بالا به پایین
    ax.set_title("Validation metrics per class")
    ax.set_xlabel("Score")
    ax.grid(axis="x", alpha=0.3)

    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return df.round(3)


def plot_misclassified(dataset, y_true, y_pred, class_names, n=12, seed=42,
                       save_path=figures_dir / "baseline_misclassified.png", show=True):
    """نمونه‌ای از عکس‌هایی که مدل اشتباه تشخیص داده (عکس اصلی، بدون normalize)."""
    os.makedirs(save_path.parent, exist_ok=True)
    wrong = np.where(y_true != y_pred)[0]
    if len(wrong) == 0:
        print("No misclassified samples.")
        return None

    rng = np.random.default_rng(seed)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)

    cols = 6
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, idx in zip(axes, pick):
        path, _ = dataset.samples[idx]                 # ImageFolder: مسیر فایل هر نمونه
        ax.imshow(Image.open(path).convert("RGB"))
        ax.set_title(f"true: {class_names[y_true[idx]]}\npred: {class_names[y_pred[idx]]}", fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    return save_path
