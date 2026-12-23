import os as _os, sys as _sys
from pathlib import Path as _P
_ROOT = _P(__file__).resolve().parent
while not (_ROOT / "full_pipeline.py").exists() and _ROOT != _ROOT.parent:
    _ROOT = _ROOT.parent
for _d in ("cbss", "data", "ecc", "eval", "iwt", "lsh"):
    _sys.path.insert(0, str(_ROOT / _d))
_sys.path.insert(0, str(_ROOT))
_os.chdir(_ROOT)
# --- end bootstrap ---
import csv, sys
from pathlib import Path
import numpy as np
import hamming_compare as hc

T = 3
OUT = Path("results"); OUT.mkdir(exist_ok=True)
PAYLOADS = (2048, 8192, 16384)           # bits (fit inside a 256x256 image for both codes; the bpp column is bits per pixel)


def _pairs_hist(d1, d2, d3):
    idx = (d1 + T) * 49 + (d2 + T) * 7 + (d3 + T)
    h = np.bincount(idx.ravel(), minlength=343).astype(np.float64)
    return h


def spam_features(img):
    """686-d SPAM-style vector: P(d3 | d1, d2) of neighbouring-pixel differences clipped to [-T, T],
    averaged over 4 horizontal/vertical and 4 diagonal directions."""
    x = img.astype(np.int16)
    H, W = x.shape
    feats = []
    for dirs in (((0, 1), (0, -1), (1, 0), (-1, 0)), ((1, 1), (-1, -1), (1, -1), (-1, 1))):
        acc = np.zeros(343)
        for dy, dx in dirs:
            y0, x0 = 3 * max(0, -dy), 3 * max(0, -dx)
            hc_, wc_ = H - 3 * abs(dy), W - 3 * abs(dx)
            s = [x[y0 + dy * k: y0 + dy * k + hc_, x0 + dx * k: x0 + dx * k + wc_] for k in range(4)]
            e1, e2, e3 = (np.clip(s[k + 1] - s[k], -T, T) for k in range(3))
            h = _pairs_hist(e1, e2, e3).reshape(49, 7)
            acc += (h / np.maximum(h.sum(1, keepdims=True), 1)).ravel()
        feats.append(acc / 4.0)
    return np.concatenate(feats)


def tiles(img):
    return [img[i:i + 256, j:j + 256] for i in (0, 256) for j in (0, 256)]


def build(images, use_tiles, r, nbits, rng):
    X, y, g = [], [], []
    for gi, (name, img) in enumerate(images.items()):
        bits = rng.integers(0, 2, nbits)
        st, _, _ = hc.embed_bits(img, bits, r)
        covers = tiles(img) if use_tiles else [img]
        stegos = tiles(st) if use_tiles else [st]
        for c, s in zip(covers, stegos):
            X += [spam_features(c), spam_features(s)]; y += [0, 1]; g += [gi, gi]
    return np.array(X), np.array(y), np.array(g)


def detect(X, y, g, folds=5):
    from sklearn.svm import LinearSVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    nf = min(folds, len(np.unique(g)))
    sc = np.zeros(len(y)); pred = np.zeros(len(y), dtype=int)
    for tr, te in GroupKFold(n_splits=nf).split(X, y, g):
        clf = make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=20000))
        clf.fit(X[tr], y[tr]); sc[te] = clf.decision_function(X[te]); pred[te] = clf.predict(X[te])
    fa = np.mean(pred[y == 0] == 1); md = np.mean(pred[y == 1] == 0)
    return 0.5 * (fa + md), roc_auc_score(y, sc)


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    use_tiles = False                              # images are used at their native size (256x256 or 512x512)
    if arg is None:
        sys.exit(__doc__)
    hc.self_test()
    if arg == "quick":
        rng0 = np.random.default_rng(0); images = {}
        for k in range(12):
            a = np.cumsum(np.cumsum(rng0.normal(0, 1, (512, 512)), 0), 1)
            a = (a - a.min()) / (a.max() - a.min()); images[f"syn{k}"] = np.clip(30 + 190 * a, 0, 255).astype(np.uint8)
        payloads = (4096, 65536)
    else:
        images = hc.load_folder(arg); payloads = PAYLOADS
        if len(images) < 10:
            sys.exit(f"Only {len(images)} images: too few to train a detector. Use a folder with 100+ images (BOSSbase subset).")
        print("image size:", next(iter(images.values())).shape)
    print(f"{len(images)} images{' x 4 tiles' if use_tiles else ''}; cover/stego pairs split by source image (5-fold CV)\n")
    print(f"{'scheme':<20}{'payload':>9}{'bpp':>8}{'P_E':>8}{'AUC':>8}")
    rows = []
    for r, label in ((3, "Hamming(7,4) r=3"), (4, "Hamming(15,11) r=4")):
        for nb in payloads:
            if nb > hc.capacity(next(iter(images.values())).shape, r):
                continue
            X, y, g = build(images, use_tiles, r, nb, np.random.default_rng(nb + r))
            pe, auc = detect(X, y, g)
            rows.append((label, nb, nb / next(iter(images.values())).size, round(pe, 4), round(auc, 4), len(images)))
            print(f"{label:<20}{nb:>9}{nb / next(iter(images.values())).size:>8.3f}{pe:>8.3f}{auc:>8.3f}")
    with open(OUT / "steganalysis.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scheme", "payload_bits", "bpp", "P_E", "AUC", "n_images"]); w.writerows(rows)
    print("\nP_E = 0.5 means the detector is guessing (undetectable); smaller = easier to detect.")
    print("saved results/steganalysis.csv")


if __name__ == "__main__":
    main()
