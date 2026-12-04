"""lab3.py + predict.py -> Lab3_Colab.ipynb (Google Colab ucun)."""
import nbformat as nbf

code = open("lab3.py", encoding="utf-8").read()
predict_code = open("predict.py", encoding="utf-8").read()

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
py = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""# Lab Work 3 - CIFAR-10 CNN (TensorFlow / Keras)
**Baslamazdan evvel:** `Runtime -> Change runtime type -> T4 GPU`, sonra `Runtime -> Run all`.

Butun neticeler Google Drive-da `MyDrive/lab3_1saat` qovluguna yazilir. Colab baglantisi kesilse,
yeniden `Run all` edin - telim qaldigi yerden davam edecek.""")

md("## 0. Drive-i qos ve GPU-nu yoxla")
py("""
from google.colab import drive
drive.mount('/content/drive')

import os
os.makedirs('/content/drive/MyDrive/lab3_1saat', exist_ok=True)
os.chdir('/content/drive/MyDrive/lab3_1saat')

import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print('TensorFlow', tf.__version__, '| GPU:', gpus)
assert gpus, 'GPU yoxdur! Runtime -> Change runtime type -> T4 GPU secin.'
""")

# lab3.py-ni bolmelere ayiririq ki, notebook oxunaqli olsun
def between(start, end):
    a = code.index(start) if start else 0
    b = code.index(end) if end else len(code)
    return code[a:b].rstrip().rstrip("# =-").rstrip()

BAR = "# " + "=" * 76 + "\n# "
marks = ["import os", "# " + "-" * 76 + "\n# 0.", BAR + "TASK 1", BAR + "TASK 2",
         BAR + "Data augmentation", BAR + "TASK 3", BAR + "TASK 4"]
titles = ["## Kitabxanalar", "## Ayarlar", "## Task 1 - Data: kesfiyyat ve on emal",
          "## Task 2 - Modeller (baseline ve ResNet)", "## Data augmentation",
          "## Task 3 - Telim (en uzun hisse)", "## Task 4 - Qiymetlendirme"]
for i, (m, t) in enumerate(zip(marks, titles)):
    md(t)
    py(between(m, marks[i + 1] if i + 1 < len(marks) else None))

md("## Numune sekiller ve qrafikler")
py("""
from IPython.display import Image, display
import glob
for f in sorted(glob.glob('figures/*.png')):
    display(Image(f))
""")

md("## predict() funksiyasi")
py("%%writefile predict.py\n" + predict_code.replace(
    "HERE = os.path.dirname(os.path.abspath(__file__))",
    "HERE = os.path.dirname(os.path.abspath(__file__))"))
py("""
from predict import predict
(_, _), (xt, yt) = keras.datasets.cifar10.load_data()
ok = sum(predict(xt[i]) == CLASS_NAMES[int(yt[i][0])] for i in range(300))
print('predict() 300 test sekli:', ok / 300)
""")

md("## Neticeleri ZIP et ve yukle")
py("""
!zip -q -r results_colab.zip model.keras baseline_model.keras class_labels.json predict.py results.json history_baseline.csv history_improved.csv figures
from google.colab import files
files.download('results_colab.zip')
""")

nb.cells = cells
nb.metadata = {"accelerator": "GPU", "colab": {"gpuType": "T4"},
               "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.validate(nb)
nbf.write(nb, "Lab3_Colab.ipynb")

# yoxlama: butun kod xanalari sintaktik cehetden duzgundur
for c in nb.cells:
    if c.cell_type == "code" and not c.source.startswith(("%%", "!")) and "\n!" not in c.source:
        compile(c.source, "cell", "exec")
joined = "\n".join(c.source for c in nb.cells)
for key in ["def build_baseline", "class AugmentedData", "improved.fit(", "TEST accuracy"]:
    assert key in joined, key
print("Lab3_Colab.ipynb hazirdir,", len(nb.cells), "xana")
