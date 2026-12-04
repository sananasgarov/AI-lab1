"""
Lab Work 3 - CIFAR-10 sekillerinin CNN ile tasnifi (Keras)

  Task 1 - Datani yukle, bax, normallasdir, train/validation bol
  Task 2 - Baseline CNN qur
  Task 3 - Baseline-i oyret, sonra yaxsilasdirilmis modeli oyret, model.keras kimi saxla
  Task 4 - Metrikler, confusion matrix, sekil numuneleri, muqayise

Framework: TensorFlow / Keras. Google Colab-da GPU (T4) ile isletmek ucun nezerde tutulub.

Isletmek ucun:    python lab3.py   (ve ya Colab notebook)
Sinaq (tez):      set QUICK=1
Yarida dayansa, yeniden isletmek kifayetdir - qaldigi epoxadan davam edir.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import keras
from keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             accuracy_score, classification_report)

# ----------------------------------------------------------------------------
# 0. Ayarlar
# ----------------------------------------------------------------------------
SEED = 42
QUICK = os.environ.get("QUICK") == "1"
BASE_EPOCHS = 1 if QUICK else 15
EPOCHS = int(os.environ.get("EPOCHS", 2 if QUICK else 80))   # yaxsilasdirilmis model
BATCH = 128
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)
keras.utils.set_random_seed(SEED)

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
print("Keras backend:", keras.backend.backend())


# ============================================================================
# TASK 1 - Kesfiyyat ve on emal
# ============================================================================
print("\n=== TASK 1: Data ===")
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_train_full, y_test = y_train_full.flatten(), y_test.flatten()

print("Train:", x_train_full.shape, "| Test:", x_test.shape)
print("Piksel araligi:", x_train_full.min(), "-", x_train_full.max())
counts = np.bincount(y_train_full)
for i, name in enumerate(CLASS_NAMES):
    print(f"  {i} {name:<11}: {counts[i]}")

plt.figure(figsize=(9, 3.2))                       # 12 numune sekil
for i in range(12):
    plt.subplot(2, 6, i + 1)
    plt.imshow(x_train_full[i]); plt.axis("off")
    plt.title(CLASS_NAMES[y_train_full[i]], fontsize=8)
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/01_samples.png", dpi=150); plt.close()

plt.figure(figsize=(8, 3))                         # sinif paylanmasi
plt.bar(CLASS_NAMES, counts, color="steelblue")
plt.xticks(rotation=45); plt.ylabel("images"); plt.title("Class counts (training set)")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/02_class_counts.png", dpi=150); plt.close()

# Normallasdirma: 0..255 -> 0..1
x_train_full = x_train_full.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Tekrarlana bilen 90/10 bolgu
x_train, x_val, y_train, y_val = train_test_split(
    x_train_full, y_train_full, test_size=0.1, random_state=SEED, stratify=y_train_full)
if QUICK:
    x_train, y_train, x_val, y_val = x_train[:640], y_train[:640], x_val[:256], y_val[:256]
    x_test, y_test = x_test[:256], y_test[:256]
print(f"Seed={SEED} | Train={len(x_train)} | Validation={len(x_val)} | Test={len(x_test)}")


# ============================================================================
# TASK 2 - Modeller
# ============================================================================
def build_baseline():
    """Sade CNN: 2 konvolyusiya bloku + Dense."""
    return keras.Sequential([
        keras.Input(shape=(32, 32, 3)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(2),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ], name="baseline")


def conv_bn(x, filters, kernel=3):
    """Conv2D -> BatchNorm -> ReLU"""
    x = layers.Conv2D(filters, kernel, padding="same", use_bias=False,
                      kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    return layers.ReLU()(x)


def res_block(x, filters):
    """Residual blok: 2 konvolyusiya + 'qisa yol' (giris cixisa toplanir).
    Qisa yol sayesinde derin sebeke rahat oyrenir."""
    shortcut = x
    if x.shape[-1] != filters:                      # kanal sayi ferqlidirse 1x1 conv ile uygunlasdir
        shortcut = layers.Conv2D(filters, 1, use_bias=False, kernel_initializer="he_normal")(x)
        shortcut = layers.BatchNormalization()(shortcut)
    y = conv_bn(x, filters)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal")(y)
    y = layers.BatchNormalization()(y)
    y = layers.Add()([y, shortcut])
    return layers.ReLU()(y)


def build_improved():
    """ResNet-18: 64 -> 128 -> 256 -> 512 filtr, her merhelede 2 residual blok."""
    inputs = keras.Input(shape=(32, 32, 3))
    x = conv_bn(inputs, 64)

    x = res_block(x, 64); x = res_block(x, 64)      # 32x32
    x = layers.MaxPooling2D(2)(x)
    x = res_block(x, 128); x = res_block(x, 128)    # 16x16
    x = layers.MaxPooling2D(2)(x)
    x = res_block(x, 256); x = res_block(x, 256)    # 8x8
    x = layers.MaxPooling2D(2)(x)
    x = res_block(x, 512); x = res_block(x, 512)    # 4x4

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(10, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="improved_resnet")


# ============================================================================
# Data augmentation (yalniz train sekillerine)
# ============================================================================
class AugmentedData(keras.utils.PyDataset):
    """Her epoxada sekilleri tesadufi deyisdirir:
       1) saga-sola cevirme   2) 4 piksel kaydirma   3) Cutout (12x12 kvadrati ortme)"""

    def __init__(self, x, y, batch_size):
        super().__init__()
        self.x, self.y, self.batch_size = x, keras.utils.to_categorical(y, 10), batch_size
        self.rng = np.random.default_rng(SEED)
        self.order = self.rng.permutation(len(x))

    def __len__(self):
        return len(self.x) // self.batch_size

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        batch = self.x[idx]
        n = len(batch)

        flip = self.rng.random(n) < 0.5                       # 1) cevirme
        batch[flip] = batch[flip, :, ::-1]

        padded = np.pad(batch, ((0, 0), (4, 4), (4, 4), (0, 0)), mode="reflect")
        out = np.empty_like(batch)
        tops, lefts = self.rng.integers(0, 9, n), self.rng.integers(0, 9, n)
        centers = self.rng.integers(0, 32, (n, 2))
        for k in range(n):
            out[k] = padded[k, tops[k]:tops[k] + 32, lefts[k]:lefts[k] + 32]   # 2) kaydirma
            cy, cx = centers[k]                                                # 3) cutout
            out[k, max(cy - 6, 0):cy + 6, max(cx - 6, 0):cx + 6] = 0.5
        return out, self.y[idx]

    def on_epoch_end(self):
        self.order = self.rng.permutation(len(self.x))


# ============================================================================
# TASK 3 - Telim
# ============================================================================
print("\n=== TASK 2/3: BASELINE ===")
baseline = build_baseline()
baseline.summary()
baseline.compile(optimizer=keras.optimizers.Adam(1e-3),
                 loss="sparse_categorical_crossentropy", metrics=["accuracy"])
h = baseline.fit(x_train, y_train, validation_data=(x_val, y_val),
                 epochs=BASE_EPOCHS, batch_size=64, verbose=2,
                 callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                          restore_best_weights=True)])
pd.DataFrame(h.history).to_csv("history_baseline.csv", index=False)
baseline.save("baseline_model.keras")

print("\n=== TASK 3: IMPROVED ===")
# Mixed precision: GPU-da hesablamalar 16-bit ile aparilir -> telim xeyli suretlenir
import tensorflow as tf
if tf.config.list_physical_devices("GPU") or os.environ.get("FORCE_MIXED") == "1":
    keras.mixed_precision.set_global_policy("mixed_float16")
improved = build_improved()
print("Parametr sayi:", f"{improved.count_params():,}")

train_data = AugmentedData(x_train, y_train, BATCH)
steps = len(train_data)
warmup = min(5, EPOCHS - 1)
# Learning rate: ilk 5 epoxada 0.01 -> 0.1 qalxir, sonra kosinus egrisi ile 0-a enir
lr = keras.optimizers.schedules.CosineDecay(
    initial_learning_rate=0.01, warmup_target=0.1,
    warmup_steps=warmup * steps, decay_steps=(EPOCHS - warmup) * steps)
optimizer = keras.optimizers.SGD(learning_rate=lr, momentum=0.9, nesterov=True, weight_decay=5e-3)
optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])

improved.compile(optimizer=optimizer,
                 loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                 metrics=["accuracy"])
improved.fit(
    train_data,
    validation_data=(x_val, keras.utils.to_categorical(y_val, 10)),
    validation_batch_size=256, epochs=EPOCHS, verbose=2,
    callbacks=[
        # yarida dayansa davam etmek ucun (her 5 epoxadan bir yadda saxlayir - Drive dolmasin)
        keras.callbacks.BackupAndRestore("backup", save_freq="epoch" if QUICK else 5 * steps),
        keras.callbacks.CSVLogger("history_improved.csv", append=True),
        keras.callbacks.ModelCheckpoint("best.weights.h5", monitor="val_accuracy",   # en yaxsi epoxa
                                        save_best_only=True, save_weights_only=True),
    ])
improved.load_weights("best.weights.h5")           # validation-da en yaxsi ceki-ler


# ============================================================================
# TASK 4 - Qiymetlendirme
# ============================================================================
def plot_history(csv, title, path):
    d = pd.read_csv(csv)
    if "epoch" in d:                              # yeniden baslama zamani tekrarlanan setirleri sil
        d = d.drop_duplicates("epoch", keep="last").sort_values("epoch")
    ep = range(1, len(d) + 1)
    plt.figure(figsize=(10, 3.5))
    for k, metric in enumerate(["accuracy", "loss"]):
        plt.subplot(1, 2, k + 1)
        plt.plot(ep, d[metric], label="train"); plt.plot(ep, d["val_" + metric], label="validation")
        plt.xlabel("epoch"); plt.title(metric); plt.legend()
    plt.suptitle(title); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


plot_history("history_baseline.csv", "Baseline", f"{FIG_DIR}/03_history_baseline.png")
plot_history("history_improved.csv", "Improved (train curve is measured on augmented images)",
             f"{FIG_DIR}/04_history_improved.png")


def evaluate(model, x, y):
    probs = model.predict(x, batch_size=256, verbose=0)
    pred = probs.argmax(axis=1)
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y, pred), "precision": p, "recall": r, "f1": f1}, probs


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5.5, 4.8))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(10), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    plt.yticks(range(10), CLASS_NAMES, fontsize=8)
    for i in range(10):
        for j in range(10):
            plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(title, fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
    return cm


print("\n=== TASK 4: Validation neticeleri ===")
m_base, probs_base = evaluate(baseline, x_val, y_val)
m_impr, probs_impr = evaluate(improved, x_val, y_val)
pred_base, pred_impr = probs_base.argmax(1), probs_impr.argmax(1)
for name, m in [("baseline", m_base), ("improved", m_impr)]:
    print(f"{name:<9} acc={m['accuracy']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f}")
print(classification_report(y_val, pred_impr, labels=range(10), target_names=CLASS_NAMES,
                            digits=3, zero_division=0))

plot_confusion(y_val, pred_base, "Confusion matrix - baseline", f"{FIG_DIR}/05_confusion_baseline.png")
cm = plot_confusion(y_val, pred_impr, "Confusion matrix - improved", f"{FIG_DIR}/06_confusion_improved.png")

# 6 dogru + 6 sehv numune
show = list(np.where(pred_impr == y_val)[0][:6]) + list(np.where(pred_impr != y_val)[0][:6])
plt.figure(figsize=(10, 3.6))
for k, i in enumerate(show):
    plt.subplot(2, 6, k + 1)
    plt.imshow(x_val[i]); plt.axis("off")
    plt.title(f"true: {CLASS_NAMES[y_val[i]]}\npred: {CLASS_NAMES[pred_impr[i]]} ({probs_impr[i].max():.0%})",
              fontsize=7.5, color="green" if pred_impr[i] == y_val[i] else "red")
plt.tight_layout(); plt.savefig(f"{FIG_DIR}/07_predictions.png", dpi=150); plt.close()

# Final model: validation-a gore secim. Optimizer olmadan saxlanir (fayl kicik olur).
use_improved = m_impr["accuracy"] >= m_base["accuracy"]
if use_improved:
    keras.mixed_precision.set_global_policy("float32")   # saxlanan model adi 32-bit olsun
    final = build_improved()
    final.set_weights(improved.get_weights())
else:
    final = baseline
final.save("model.keras")
with open("class_labels.json", "w", encoding="utf-8") as f:
    json.dump({str(i): n for i, n in enumerate(CLASS_NAMES)}, f, indent=2)

# Resmi test seti - secimden SONRA, yalniz qiymetlendirme ucun
m_test, _ = evaluate(final, x_test, y_test)
print(f"TEST accuracy (10 000 sekil): {m_test['accuracy']:.4f}")

cm_off = cm.copy(); np.fill_diagonal(cm_off, 0)
top = [np.unravel_index(i, cm_off.shape) for i in np.argsort(cm_off.ravel())[::-1][:3]]
with open("results.json", "w") as f:
    json.dump({
        "seed": SEED, "backend": keras.backend.backend(),
        "train_size": len(x_train), "val_size": len(x_val),
        "baseline_val": m_base, "improved_val": m_impr,
        "baseline_params": int(baseline.count_params()), "improved_params": int(improved.count_params()),
        "improved_epochs": EPOCHS, "selected": "improved" if use_improved else "baseline",
        "test_accuracy_selected": m_test["accuracy"],
        "per_class_f1": dict(zip(CLASS_NAMES, precision_recall_fscore_support(
            y_val, pred_impr, labels=range(10), zero_division=0)[2].tolist())),
        "top_confusions": [[CLASS_NAMES[i], CLASS_NAMES[j], int(cm_off[i, j])] for i, j in top],
    }, f, indent=2)
print("Hazirdir: model.keras, results.json, figures/")
