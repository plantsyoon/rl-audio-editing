# 2쪽 IF/CR/J 정의식 이미지 (matplotlib mathtext). 출력: figures/formula_if_cr.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["mathtext.fontset"] = "cm"
col = "#1B2A4A"
IF = r"$\mathrm{IF}_i=\dfrac{1}{|R_i^{\mathrm{inst}}|}\sum_{r\in R_i^{\mathrm{inst}}}\mathrm{pass}(r)$"
CR = r"$\mathrm{CR}_i=\dfrac{1}{|R_i^{\mathrm{pres}}|}\sum_{r\in R_i^{\mathrm{pres}}}\mathrm{pass}(r)$"
J = r"$J=\dfrac{100}{N}\sum_{i=1}^{N}\left(\dfrac{1}{2}\mathrm{IF}_i+\dfrac{1}{2}\mathrm{CR}_i\right)$"
P = r"$\mathrm{pass}(r)\in\{0,1\}$"
fig = plt.figure(figsize=(6.0, 1.6), dpi=300)
fs = 17
fig.text(0.00, 0.78, IF, fontsize=fs, color=col, va="center")
fig.text(0.52, 0.78, CR, fontsize=fs, color=col, va="center")
fig.text(0.00, 0.18, J, fontsize=fs, color=col, va="center")
fig.text(0.52, 0.18, P, fontsize=fs, color=col, va="center")
fig.savefig("figures/formula_if_cr.png", transparent=True, bbox_inches="tight", pad_inches=0.04)
from PIL import Image
im = Image.open("figures/formula_if_cr.png"); print(im.size, round(im.size[0]/300,2), round(im.size[1]/300,2))
