import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""
histogram_ncc_experiment.py - Chapter 5 test: PSNR, SSIM, MSE, NCC and histograms of cover against stego.

Put this file in the same folder as full_pipeline.py and run it from the project root:
    python histogram_ncc_experiment.py

What it does (same idea as Tables 5 and 6 of Saeidi et al., 2024):
  1. For every image and for key lengths 64, 256, 512, 1,024 and 3,072 bits, it makes a random key (fixed seed), builds the CBSS shares,
     hides the first share in the cover with the baseline (IWT + Hamming (7,4)), and measures the stego image.
  2. It measures MSE, PSNR, SSIM and NCC between the cover and the stego image.
        NCC = sum(cover * stego) / sum(cover * cover)      (1 means the two images are the same)
     [Author to check: the way Saeidi et al. (2024) define NCC]
  3. It compares the grey-level histograms of the cover and the stego image:
        hist_corr      correlation of the two 256-bin histograms (1 means the same shape)
        hist_L1_pct    sum of |h_cover - h_stego| divided by the number of pixels, in percent (0 means identical)
  4. It saves a picture like Table 6 of the article: cover image, cover histogram, stego histogram and the difference.

Outputs (in the results folder):
    results/histogram_ncc.csv      one row per image and key length
    results/histogram_table.png    image and histogram grid (key length 256 bits)
Send these two files back. Only numbers from the CSV go into the thesis.
"""
import numpy as np
import full_pipeline as fp
import cbss, hamming_me as hm, metrics as mt

KEY_LENGTHS = (64, 256, 512, 1024, 3072)
HIST_KEY = 256
SEED = 0


def ncc(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    return float(np.sum(a * b) / np.sum(a * a))


def hist(img):
    return np.bincount(img.ravel(), minlength=256).astype(np.float64)


def stego_of(img, key_bits):
    rng = np.random.default_rng(SEED)
    sk = rng.integers(0, 2, key_bits).astype(np.uint8)
    share = cbss.gen_shares(sk, 1)[0]
    stego, n_out = hm.embed_share(img, share)
    return stego, n_out


def main():
    images = fp.load_images()
    fp.OUT.mkdir(exist_ok=True)
    rows, keep = [], {}
    for name, img in images.items():
        h0 = hist(img)
        for L in KEY_LENGTHS:
            st, n_out = stego_of(img, L)
            h1 = hist(st)
            rows.append(dict(image=name, key_bits=L,
                             MSE=round(mt.mse(img, st), 8), PSNR=round(mt.psnr(img, st), 2),
                             SSIM=round(mt.ssim(img, st), 6), NCC=round(ncc(img, st), 8),
                             pixels_changed=int(np.sum(img != st)), out_of_range=int(n_out),
                             hist_corr=round(float(np.corrcoef(h0, h1)[0, 1]), 8),
                             hist_L1_pct=round(float(np.abs(h0 - h1).sum() / img.size * 100), 4)))
            if L == HIST_KEY:
                keep[name] = (img, st, h0, h1)
    fp.save_csv("histogram_ncc.csv", rows)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(keep)
    fig, axs = plt.subplots(n, 4, figsize=(11, 2.6 * n), squeeze=False)
    for r, (name, (img, st, h0, h1)) in enumerate(keep.items()):
        axs[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255); axs[r, 0].set_ylabel(name, fontsize=10); axs[r, 0].set_xticks([]); axs[r, 0].set_yticks([])
        axs[r, 1].bar(range(256), h0, width=1.0, color="#1f77b4")
        axs[r, 2].bar(range(256), h1, width=1.0, color="#1f77b4")
        axs[r, 3].bar(range(256), h1 - h0, width=1.0, color="#d62728")
        for c in (1, 2, 3):
            axs[r, c].set_xlim(0, 255); axs[r, c].spines["top"].set_visible(False); axs[r, c].spines["right"].set_visible(False)
            axs[r, c].tick_params(labelsize=7)
        axs[r, 1].set_ylim(0, max(h0.max(), h1.max()) * 1.05); axs[r, 2].set_ylim(0, max(h0.max(), h1.max()) * 1.05)
        if r == 0:
            axs[r, 0].set_title("Cover image", fontsize=10); axs[r, 1].set_title("Histogram of cover", fontsize=10)
            axs[r, 2].set_title(f"Histogram of stego ({HIST_KEY}-bit key)", fontsize=10); axs[r, 3].set_title("Difference (stego - cover)", fontsize=10)
    fig.tight_layout(); fig.savefig(fp.OUT / "histogram_table.png", dpi=200); plt.close(fig)
    print("saved results/histogram_ncc.csv and results/histogram_table.png")


if __name__ == "__main__":
    main()