"""
make_report.py - Hesabat (report.pdf) ucun ingilis yazili sekiller hazirlayir ve 3 sehifelik PDF yaradir.
Yeniden telim ETMIR: saxlanmis modelleri (baseline_model.keras, model.keras) ve history_*.csv fayllarini istifade edir.

Isletmek ucun:  python make_report.py
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, TableStyle, Spacer, PageBreak

SEED = 42
FIG = "figures_report"
import os
os.makedirs(FIG, exist_ok=True)
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
res = json.load(open("results.json"))

# ---------- data (lab3.py ile EYNI bolgu) ----------
(x_full, y_full), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_full, y_test = y_full.flatten(), y_test.flatten()
x_full = x_full.astype("float32") / 255.0
x_tr, x_val, y_tr, y_val = train_test_split(x_full, y_full, test_size=0.1,
                                            random_state=SEED, stratify=y_full)

# ---------- epoxa tarixcesi (sutunlar: acc, loss, val_acc, val_loss) ----------
COLS = ["accuracy", "loss", "val_accuracy", "val_loss"]
h_base = pd.read_csv("history_baseline.csv")[COLS].to_numpy()
h_impr = pd.read_csv("history_improved.csv").drop_duplicates("epoch", keep="last")[COLS].to_numpy()


# ---------- modeller ----------
base = keras.models.load_model("baseline_model.keras")
impr = keras.models.load_model("model.keras")
p_base = base.predict(x_val, verbose=0)
p_impr = impr.predict(x_val, verbose=0)
pred_base, pred_impr = p_base.argmax(1), p_impr.argmax(1)
assert abs(accuracy_score(y_val, pred_impr) - res["improved_val"]["accuracy"]) < 1e-3, "model/bolgu uygun deyil"


def macro(y, p):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return accuracy_score(y, p), pr, rc, f1


M_base, M_impr = macro(y_val, pred_base), macro(y_val, pred_impr)
per_class_f1 = precision_recall_fscore_support(y_val, pred_impr, zero_division=0)[2]

# Augmentation-suz train accuracy (overfitting analizi ucun) ve resmi test
clean_i = accuracy_score(y_tr, impr.predict(x_tr, batch_size=250, verbose=0).argmax(1))
x_te = x_test.astype("float32") / 255.0
test_b = accuracy_score(y_test, base.predict(x_te, batch_size=250, verbose=0).argmax(1))
test_i = accuracy_score(y_test, impr.predict(x_te, batch_size=250, verbose=0).argmax(1))
conf_ok = p_impr[pred_impr == y_val].max(1).mean()
conf_bad = p_impr[pred_impr != y_val].max(1).mean()
n_bad = int((pred_impr != y_val).sum())
print("clean train", clean_i, "test", test_b, test_i, "conf", conf_ok, conf_bad, "wrong", n_bad)

# ============================ SEKILLER ============================
# 1) numuneler
fig, axs = plt.subplots(2, 6, figsize=(9, 3.2))
for i, ax in enumerate(axs.ravel()):
    ax.imshow(x_tr[i]); ax.set_title(CLASSES[y_tr[i]], fontsize=8); ax.axis("off")
plt.tight_layout(); plt.savefig(f"{FIG}/samples.png", dpi=150); plt.close()

# 2) telim egriləri
fig, axs = plt.subplots(1, 4, figsize=(11, 2.5))
for k, (h, name) in enumerate([(h_base, "Baseline"), (h_impr, "Improved")]):
    ep = np.arange(1, len(h) + 1)
    axs[2 * k].plot(ep, h[:, 0], label="train"); axs[2 * k].plot(ep, h[:, 2], label="validation")
    axs[2 * k].set_title(f"{name} - accuracy", fontsize=9)
    axs[2 * k + 1].plot(ep, h[:, 1], label="train"); axs[2 * k + 1].plot(ep, h[:, 3], label="validation")
    axs[2 * k + 1].set_title(f"{name} - loss", fontsize=9)
for ax in axs:
    ax.set_xlabel("epoch", fontsize=8); ax.tick_params(labelsize=7); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{FIG}/curves.png", dpi=150); plt.close()

# 3) confusion matrix (improved)
cmx = confusion_matrix(y_val, pred_impr)
plt.figure(figsize=(4.6, 4.0))
plt.imshow(cmx, cmap="Blues")
plt.xticks(range(10), CLASSES, rotation=60, ha="right", fontsize=7)
plt.yticks(range(10), CLASSES, fontsize=7)
for i in range(10):
    for j in range(10):
        plt.text(j, i, cmx[i, j], ha="center", va="center", fontsize=6,
                 color="white" if cmx[i, j] > cmx.max() / 2 else "black")
plt.xlabel("Predicted", fontsize=8); plt.ylabel("True", fontsize=8)
plt.title("Confusion matrix - improved (validation)", fontsize=9)
plt.tight_layout(); plt.savefig(f"{FIG}/confusion.png", dpi=150); plt.close()

# 4) 6 dogru + 6 sehv proqnoz
ok_idx = np.where(pred_impr == y_val)[0][:6]
bad_idx = np.where(pred_impr != y_val)[0][:6]
fig, axs = plt.subplots(2, 6, figsize=(10, 3.4))
for ax, idx in zip(axs.ravel(), list(ok_idx) + list(bad_idx)):
    ok = pred_impr[idx] == y_val[idx]
    ax.imshow(x_val[idx]); ax.axis("off")
    ax.set_title(f"true: {CLASSES[y_val[idx]]}\npred: {CLASSES[pred_impr[idx]]} ({p_impr[idx].max():.0%})",
                 fontsize=7.5, color="green" if ok else "red")
plt.tight_layout(); plt.savefig(f"{FIG}/predictions.png", dpi=150); plt.close()

# ============================ PDF ============================
ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=8.8, leading=11.2, spaceAfter=3)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=14, spaceAfter=3, spaceBefore=0)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=10.5, spaceAfter=2, spaceBefore=5,
                    textColor=colors.HexColor("#1f3b6f"))
CAP = ParagraphStyle("CAP", parent=B, fontSize=7.5, textColor=colors.grey, alignment=1)


def tbl(data, widths, header=True):
    t = Table(data, colWidths=widths)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f5")),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def img(path, w_cm):
    from PIL import Image as PI
    w, h = PI.open(path).size
    return Image(path, width=w_cm * cm, height=w_cm * cm * h / w)


gap_b = h_base[-1, 0] - h_base[-1, 2]
gap_i = h_impr[-1, 0] - h_impr[-1, 2]
top = sorted(range(10), key=lambda i: per_class_f1[i])
off = cmx.copy(); np.fill_diagonal(off, 0)
conf = [(CLASSES[i], CLASSES[j], off[i, j]) for i, j in
        zip(*np.unravel_index(np.argsort(off.ravel())[::-1][:3], off.shape))]

S = []
S.append(Paragraph("Lab Work 3 - CIFAR-10 Image Classification with a CNN (Keras)", H1))
S.append(Paragraph("Course: Artificial Intelligence | Framework: Python, TensorFlow / Keras 3 (trained on a Google Colab GPU) | Random seed: 42", B))

S.append(Paragraph("1. Data and preprocessing", H2))
S.append(Paragraph(
    "CIFAR-10 contains 60,000 RGB images of 32x32 pixels in 10 classes (airplane, automobile, bird, cat, deer, "
    "dog, frog, horse, ship, truck). The official 50,000 training images are balanced (exactly 5,000 per class). "
    "Pixel values (0-255) were normalised to [0, 1] by dividing by 255. The training set was split into "
    f"<b>{len(x_tr):,} train / {len(x_val):,} validation</b> images (90/10) with <font face='Courier'>train_test_split"
    "(random_state=42, stratify=labels)</font>, so the split is reproducible and class-balanced (500 validation images per class). "
    "The official 10,000-image test set was never used for training or for choosing the checkpoint; it is used only for the final evaluation.", B))
S.append(img(f"{FIG}/samples.png", 12.5))
S.append(Paragraph("Figure 1. Example training images with class labels.", CAP))

S.append(Paragraph("2. CNN architectures, optimiser and hyper-parameters", H2))
arch = [["", "Baseline", "Improved"],
        ["Conv blocks", "2 x [Conv2D(32/64, 3x3) + MaxPool]", "ResNet-18 style: 3x3 stem (64), then 4 stages x 2 residual blocks (64 -> 128 -> 256 -> 512), MaxPool between stages"],
        ["Regularisation", "none", "BatchNorm after every Conv; Dropout 0.2; weight decay 5e-3 (decoupled); label smoothing 0.1"],
        ["Augmentation", "none", "Horizontal flip, random 4-pixel shift (reflect padding), Cutout 12x12 (train only)"],
        ["Head", "Flatten -> Dense(64, ReLU)", "GlobalAveragePooling2D -> Dropout"],
        ["Output / loss", "Dense(10, softmax) / sparse categorical cross-entropy", "Dense(10, softmax) / categorical cross-entropy with label smoothing"],
        ["Optimiser", "Adam, lr = 0.001, batch 64, max 15 epochs", "SGD + Nesterov momentum 0.9, batch 128, 80 epochs; 5-epoch warm-up 0.01 -> 0.1, then cosine decay to 0"],
        ["Callbacks", "EarlyStopping (val_loss, patience 3, restore best)", "ModelCheckpoint (best val_accuracy), BackupAndRestore, CSVLogger; mixed precision (float16)"],
        ["Parameters", f"{res['baseline_params']:,}", f"{res['improved_params']:,}"]]
arch = [[Paragraph(str(c), ParagraphStyle("c", parent=B, fontSize=7.8, leading=9.5, spaceAfter=0)) for c in r] for r in arch]
S.append(tbl(arch, [2.6 * cm, 6.3 * cm, 8.7 * cm]))
S.append(Paragraph(
    "<b>Why these choices.</b> Convolution + max-pooling extract local features (edges, textures, parts) while shrinking the "
    "image; softmax gives class probabilities, and cross-entropy is the standard loss for multi-class problems. Adam with "
    "lr = 0.001 converges quickly without manual tuning, which suits the baseline. For the improved model, residual (skip) connections "
    "make a deep network easy to train, BatchNorm stabilises it, and SGD with momentum and a cosine schedule was chosen because it usually "
    "generalises well on CIFAR-10. Augmentation, Cutout, weight decay and label smoothing reduce overfitting. The width was chosen to keep "
    "training affordable: one image costs about 0.56 billion multiply-adds. The final model was selected by "
    "<b>validation</b> accuracy and saved as <font face='Courier'>model.keras</font>.", B))

S.append(Paragraph("3. Training curves", H2))
S.append(img(f"{FIG}/curves.png", 17.4))
S.append(Paragraph("Figure 2. Training/validation accuracy and loss per epoch (left: baseline, right: improved).", CAP))

S.append(PageBreak())                      # 4-cu bolme yeni sehifeden baslasin (cedvel bolunmesin)
S.append(Paragraph("4. Results (validation set, 5,000 images)", H2))
rows =[["Model", "Accuracy", "Macro precision", "Macro recall", "Macro F1", "Epochs run"],
        ["Baseline", *[f"{v:.4f}" for v in M_base], str(len(h_base))],
        ["Improved (selected)", *[f"{v:.4f}" for v in M_impr], str(res["improved_epochs"])]]
S.append(tbl(rows, [3.6 * cm, 2.4 * cm, 3.2 * cm, 2.8 * cm, 2.4 * cm, 2.6 * cm]))
S.append(Paragraph(
    f"The improved model raises validation accuracy by <b>{(M_impr[0] - M_base[0]) * 100:.1f} percentage points</b> "
    f"({M_base[0]:.1%} -> {M_impr[0]:.1%}). On the official test set (10,000 images) the improved model reaches "
    f"<b>{test_i:.2%}</b> and the baseline {test_b:.2%}. The test score is close to the validation score, so the model generalises to "
    "unseen images. Values here are computed from the saved 32-bit model; results.json was written from the 16-bit training model, "
    "so validation numbers may differ by about 0.0002.", B))

S.append(img(f"{FIG}/confusion.png", 8.3))
S.append(Paragraph("Figure 3. Confusion matrix of the improved model on the validation set.", CAP))
S.append(img(f"{FIG}/predictions.png", 17.4))
S.append(Paragraph("Figure 4. Validation images with true/predicted labels and confidence (green = correct, red = mistakes).", CAP))

S.append(Paragraph("5. Error analysis, overfitting and conclusions", H2))
best2 = [CLASSES[i] for i in top[::-1][:2]]
S.append(Paragraph(
    f"<b>Errors.</b> {n_bad} of 5,000 validation images are misclassified. The weakest classes (F1) are "
    f"{CLASSES[top[0]]} ({per_class_f1[top[0]]:.3f}), {CLASSES[top[1]]} ({per_class_f1[top[1]]:.3f}) and {CLASSES[top[2]]} "
    f"({per_class_f1[top[2]]:.3f}); the strongest are {best2[0]} ({per_class_f1[top[-1]]:.3f}) and {best2[1]} ({per_class_f1[top[-2]]:.3f}). "
    f"The most frequent confusions are {conf[0][0]} -> {conf[0][1]} ({conf[0][2]}x), {conf[1][0]} -> {conf[1][1]} ({conf[1][2]}x) "
    f"and {conf[2][0]} -> {conf[2][1]} ({conf[2][2]}x). Cats and dogs have similar shapes and colours, and at 32x32 pixels the details that "
    f"separate them are mostly lost. Average confidence is {conf_ok:.0%} on correct predictions and {conf_bad:.0%} on wrong ones.", B))
S.append(Paragraph(
    f"<b>Overfitting.</b> Baseline: last-epoch train accuracy is {h_base[-1, 0]:.1%} against {h_base[-1, 2]:.1%} on validation "
    f"(gap {gap_b * 100:.1f} points). Validation loss was lowest at epoch {h_base[:, 3].argmin() + 1} and EarlyStopping ended training after "
    f"epoch {len(h_base)}, restoring the best weights. Improved: the final model classifies {clean_i:.2%} of the training images correctly (without "
    f"augmentation) against {M_impr[0]:.1%} on validation, a gap of {(clean_i - M_impr[0]) * 100:.1f} points. It therefore fits the training set almost "
    "perfectly and some overfitting remains, but validation loss kept falling and flattened at the end instead of rising, "
    "so there is no sign that it harmed validation performance. The validation curve fluctuates while the learning rate is high and becomes smooth as "
    "the cosine schedule lowers it.", B))
S.append(Paragraph(
    f"<b>Conclusion.</b> The residual network with strong regularisation and a cosine schedule clearly beats the simple baseline "
    f"({M_impr[0]:.1%} vs {M_base[0]:.1%} on validation, {test_i:.1%} vs {test_b:.1%} on test). Many settings were changed together, so this "
    "experiment does not show how much each one contributes. Limitations: one seed only, and the checkpoint was chosen on the same validation set "
    "that is reported, so the test score is the fairer estimate. Possible next steps: an ablation study, MixUp/CutMix and test-time augmentation. "
    "<b>Files:</b> Lab3_Colab.ipynb and lab3.py (training/evaluation), predict.py (<font face='Courier'>predict(image)</font> returns a class label), "
    "model.keras, class_labels.json.", B))

doc = SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                        topMargin=1.3 * cm, bottomMargin=1.2 * cm,
                        title="Lab Work 3 - CIFAR-10 CNN report")
doc.build(S)
print("report.pdf yaradildi. Sehife sayi:", doc.page)
