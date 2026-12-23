import os as _os, sys as _sys
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parent
while not (_ROOT / "full_pipeline.py").exists() and _ROOT != _ROOT.parent:
    _ROOT = _ROOT.parent
for _d in ("cbss", "data", "ecc", "eval", "iwt", "lsh"):
    _sys.path.insert(0, str(_ROOT / _d))
_sys.path.insert(0, str(_ROOT))
_os.chdir(_ROOT)

import csv
from pathlib import Path
import numpy as np
from PIL import Image
import hamming_compare as hc
import metrics as mt

FOLDER = Path("data") / "bossbase_subset"
OUT = Path("results"); OUT.mkdir(exist_ok=True)
PAYLOAD, R, SEED = 4000, 3, 7          # Hamming (7,4), the setting with the highest mean BER in Table 5.16
if "--payload" in _sys.argv:
    PAYLOAD = int(_sys.argv[_sys.argv.index("--payload") + 1])
EXTS = {".pgm", ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def square_gray(p):
    im = Image.open(p).convert("L"); w, h = im.size; s = min(w, h)
    l, t = (w - s) // 2, (h - s) // 2
    return im.crop((l, t, l + s, t + s))


def lanczos512(im):
    return np.array(im.resize((512, 512), Image.LANCZOS), dtype=np.uint8)


def bilinear512(im):
    return np.array(hc._resize512(im), dtype=np.uint8)


def run(cover, bits):
    stego, changed_coef, n_clip = hc.embed_bits(cover, bits, R)
    got = hc.extract_bits(stego, len(bits), R)
    diff = stego.astype(np.int64) - cover.astype(np.int64)
    return dict(stego=stego, diff=diff, BER=float(np.mean(got != bits)), clipped=int(n_clip),
                PSNR=float(mt.psnr(cover, stego)), MSE=float(np.mean(diff ** 2)),
                changed=int((diff != 0).sum()), maxchg=int(np.abs(diff).max()))


if __name__ == "__main__":
    files = [p for p in sorted(FOLDER.iterdir()) if p.suffix.lower() in EXTS]
    assert files, "no images found in " + str(FOLDER)
    bits = np.random.default_rng(SEED).integers(0, 2, PAYLOAD).astype(np.uint8)
    rows, shown = [], []
    for p in files:
        im = square_gray(p)
        covers = {"Lanczos": lanczos512(im), "Bilinear": bilinear512(im)}
        res = {k: run(c, bits) for k, c in covers.items()}
        shown.append((p.stem, covers, res))
        for k in ("Lanczos", "Bilinear"):
            r = res[k]
            rows.append(dict(image=p.stem, native_size=f"{im.size[0]}x{im.size[1]}", method=k, payload_bits=PAYLOAD,
                             BER=round(r["BER"], 6), PSNR=round(r["PSNR"], 3), MSE=round(r["MSE"], 5),
                             pixels_clipped=r["clipped"], pixels_changed=r["changed"], max_abs_change=r["maxchg"]))
    with open(OUT / "interp_compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print(f"{'image':<10}{'method':<10}{'BER':<10}{'PSNR':<9}{'MSE':<9}{'clipped':<9}{'changed':<9}{'max chg'}")
    for r in rows:
        print(f"{r['image']:<10}{r['method']:<10}{r['BER']:<10.4f}{r['PSNR']:<9.2f}{r['MSE']:<9.4f}"
              f"{r['pixels_clipped']:<9}{r['pixels_changed']:<9}{r['max_abs_change']}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(shown)
    fig, axs = plt.subplots(n, 7, figsize=(15, 2.2 * n + 0.8), squeeze=False)
    heads = ["Lanczos cover", "Lanczos stego", "Lanczos map", "Bilinear cover", "Bilinear stego", "Bilinear map",
             "|Lanczos - bilinear| x10"]
    for i, (name, covers, res) in enumerate(shown):
        L, B = covers["Lanczos"], covers["Bilinear"]
        tiles = [L, res["Lanczos"]["stego"], (res["Lanczos"]["diff"] != 0), B, res["Bilinear"]["stego"],
                 (res["Bilinear"]["diff"] != 0), np.clip(np.abs(L.astype(int) - B.astype(int)) * 10, 0, 255)]
        for j, t in enumerate(tiles):
            ax = axs[i, j]; ax.imshow(t, cmap="gray", vmin=0, vmax=(1 if t.dtype == bool else 255)); ax.set_xticks([]); ax.set_yticks([])
            if i == 0: ax.set_title(heads[j], fontsize=9)
            if j == 0: ax.set_ylabel("image " + name, fontsize=9)
        axs[i, 2].set_xlabel("BER %.2f%%, clipped %d" % (res["Lanczos"]["BER"] * 100, res["Lanczos"]["clipped"]), fontsize=8)
        axs[i, 5].set_xlabel("BER %.2f%%, clipped %d" % (res["Bilinear"]["BER"] * 100, res["Bilinear"]["clipped"]), fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "interp_compare.png", dpi=170); plt.close(fig)
    print("\nSaved results/interp_compare.csv and results/interp_compare.png")