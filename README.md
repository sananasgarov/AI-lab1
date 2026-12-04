# Lab Work 3: CIFAR-10 Image Classification with a CNN

CIFAR-10 classification with TensorFlow / Keras. A small baseline CNN is compared with an
improved ResNet-style network, and the model with the higher validation accuracy is saved as `model.keras`.

## Results

| Model | Parameters | Validation accuracy | Macro F1 (validation) |
|---|---|---|---|
| Baseline CNN | 167,562 | 67.58% | 0.676 |
| Improved model (selected) | 11,183,562 | **95.60%** | 0.956 |

Test accuracy of the selected model: **95.40%** (10,000 test images, used only after model selection).

The hardest classes are cat and dog (F1 about 0.91); the most frequent confusion is dog predicted as cat.
Full numbers are in [results.json](results.json); figures and discussion are in [report.pdf](report.pdf).

## Method

- **Data:** 45,000 train / 5,000 validation (stratified split, seed 42) / 10,000 test.
  Pixels scaled to [0, 1].
- **Baseline:** 2 convolution blocks (32 and 64 filters) + Dense 64, trained with Adam (learning rate 1e-3).
- **Improved model:** ResNet-18 (4 stages x 2 residual blocks, 64-128-256-512 filters, BatchNorm,
  GlobalAveragePooling, Dropout 0.2); SGD with Nesterov momentum 0.9, warm-up then cosine
  learning-rate schedule (0.01 -> 0.1 -> 0), weight decay 5e-3, label smoothing 0.1, 80 epochs.
  Augmentation: horizontal flip, 4-pixel shift, Cutout 12x12. Mixed precision on the GPU.

## Files

| File | Contents |
|---|---|
| `Lab3_Colab.ipynb` | The whole lab as a Google Colab notebook (T4 GPU) |
| `lab3.py` | Tasks 1-4 as one script: data, models, training, evaluation |
| `predict.py` | `predict(image)` returns the class name for a 32x32 RGB image |
| `make_report.py` | Builds `report.pdf` from the results and figures |
| `model.keras` | Final trained model (the improved model) |
| `baseline_model.keras` | Baseline model, for comparison |
| `class_labels.json` | Class index to class name |
| `results.json`, `history_*.csv` | Measured metrics and training history |
| `figures/` | Plots: samples, class counts, training curves, confusion matrices, predictions |
| `report.pdf` | Lab report |

## How to run

**Google Colab (recommended):** open `Lab3_Colab.ipynb`, choose
`Runtime -> Change runtime type -> T4 GPU`, then `Runtime -> Run all`.

**Locally:**

```bash
pip install -r requirements.txt
python lab3.py          # training and evaluation (a GPU is strongly recommended)
python make_report.py   # report.pdf
```

Set `QUICK=1` for a fast smoke test with a single short epoch.

## Using the model

```python
from predict import predict

predict("image.png")   # e.g. "cat"
```

From the command line: `python predict.py image.png`.

`predict` averages the model's probabilities for the image and its horizontal mirror
(test-time augmentation). On the CIFAR-10 test set this gives 95.77% instead of 95.40%.
