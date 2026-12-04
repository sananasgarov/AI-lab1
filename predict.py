"""
predict.py - Saxlanmis modeli yukleyir ve 32x32 RGB sekil ucun sinif adini qaytarir.

Istifade (python-dan):
    from predict import predict
    print(predict("sekil.png"))              # fayl yolu ile
    print(predict(numpy_array))              # (32,32,3) numpy massivi ile

Istifade (terminaldan):
    python predict.py sekil.png

Proqnoz sekil ve onun guzgu (saga-sola cevrilmis) goruntusu uzre ortalanir.
Model telimde de cevrilmis sekiller gorub, ona gore bu daha sabit netice verir
(CIFAR-10 test setinde: 95.40% -> 95.77%).
"""
import json
import os
import sys

import numpy as np
import keras
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

# Model ve etiketler yalniz 1 defe yuklenir (her predict cagirisinda yox)
_model = keras.models.load_model(os.path.join(HERE, "model.keras"))
with open(os.path.join(HERE, "class_labels.json"), encoding="utf-8") as f:
    _labels = json.load(f)               # {"0": "airplane", ...}


def predict(image):
    """image: fayl yolu ve ya numpy massivi (32x32x3). Sinif adini (str) qaytarir."""
    # 1) Sekli massiv et
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")      # RGB-ye cevir (RGBA/boz sekillere qarsi)
    if isinstance(image, Image.Image):
        image = image.convert("RGB").resize((32, 32))  # 32x32 deyilse kicilt/boyut
    arr = np.asarray(image, dtype="float32")

    # 2) Olcu yoxla
    if arr.shape != (32, 32, 3):
        raise ValueError(f"Sekil (32, 32, 3) olmalidir, amma {arr.shape} verildi")

    # 3) Telimdeki kimi normallasdir: 0..255 -> 0..1
    if arr.max() > 1.0:
        arr = arr / 255.0

    # 4) Sekil + onun guzgu goruntusu bir batch-da: (2,32,32,3); ehtimallar ortalanir
    batch = np.stack([arr, arr[:, ::-1]])
    probs = _model.predict(batch, verbose=0).mean(axis=0)
    return _labels[str(int(np.argmax(probs)))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Istifade: python predict.py sekil.png")
    else:
        print(predict(sys.argv[1]))
