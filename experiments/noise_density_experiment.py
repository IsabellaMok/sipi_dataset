import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""
noise_density_experiment.py - Chapter 5 test: salt-and-pepper noise from 0.05% to 90%.

Put this file in the same folder as full_pipeline.py and run it from the project root:
    python noise_density_experiment.py quick     (1 trial, about a few minutes, to check that it works)
    python noise_density_experiment.py           (10 trials, the real run)

What it does (matches Steps 3 to 8 of the test plan):
  Test A  image quality    PSNR and SSIM between the stego image and the noisy image, for every density
  Test B  SimHash only     Hamming distance between the hash of the clean cover and of the noisy image
  Test C  full pipeline    for each ECC scheme and density: BER before/after ECC, decisions (EXACT/TOLERATED/REJECTED),
                           key outcome of the proposed framework and of the baseline (no checks)
  Figures                  line chart of the correct-key rate, and an image grid (first image) like your reference

Noise density = share of pixels replaced by salt-and-pepper noise (half black, half white). 0.10 means 10%.
Everything uses fixed seeds, so the run can be repeated. Only the numbers in the CSV files go into the thesis.
"""
import sys
import numpy as np
import full_pipeline as fp
import lsh
import metrics as mt
from integrated_experiment import sp

DENSITIES = [0.0005, 0.001, 0.005, 0.01, 0.05] + [round(0.1 * i, 1) for i in range(1, 10)]   # 0.05% ... 90%
N_SHARES = 5


def label(d):
    return f"{d * 100:g}%"


def test_quality_and_simhash(covers, scheme, names):
    """Tests A and B. One row per image and density."""
    sk = np.random.default_rng(10_000).integers(0, 2, fp.KEY_BITS).astype(np.uint8)
    pkgs = fp.sender(covers, sk, scheme)
    rows = []
    for di, d in enumerate(DENSITIES):
        for i, p in enumerate(pkgs):
            noisy = sp(d)(p["stego"], np.random.default_rng(500 * di + i))
            h_clean = lsh.simhash(p["cover"], fp.HASH_BITS, secret=fp.LSH_SECRET)
            h_noisy = lsh.simhash(noisy, fp.HASH_BITS, secret=fp.LSH_SECRET)
            rows.append(dict(density=d, image=names[i], PSNR_stego_vs_noisy=round(float(mt.psnr(p["stego"], noisy)), 2),
                             SSIM_stego_vs_noisy=round(float(mt.ssim(p["stego"], noisy)), 4),
                             simhash_distance=int(lsh.hamming(h_clean, h_noisy)),
                             within_tau=int(lsh.hamming(h_clean, h_noisy) <= fp.TAU)))
    return rows


def test_full_pipeline(covers, scheme, trial):
    """Test C. One row per density for one key (= one trial) and one ECC scheme."""
    sk = np.random.default_rng(10_000 + trial).integers(0, 2, fp.KEY_BITS).astype(np.uint8)
    pkgs = fp.sender(covers, sk, scheme)
    rows = []
    for di, d in enumerate(DENSITIES):
        rng = np.random.default_rng(1000 * trial + di)
        res = []
        for p in pkgs:
            r = fp.receive_share(sp(d)(p["stego"], rng), p, scheme)
            r["pre_ber"] = float(np.mean(r["rx"] != p["coded"]))
            r["post_ber"] = float(np.mean(r["info_hat"] != p["info"]))
            res.append(r)
        key_a, key_b = fp.rebuild_authenticated(res), fp.rebuild_blind(res)
        auth = "no_key_detected" if key_a is None else ("correct" if np.array_equal(key_a, sk) else "silent_wrong")
        dec = [r["decision"] for r in res]
        rows.append(dict(density=d, scheme=scheme.name, trial=trial,
                         pre_ECC_BER=round(float(np.mean([r["pre_ber"] for r in res])), 5),
                         post_ECC_BER=round(float(np.mean([r["post_ber"] for r in res])), 5),
                         n_exact=dec.count("EXACT"), n_tolerated=dec.count("TOLERATED"), n_rejected=dec.count("REJECTED"),
                         n_usable=sum(r["usable"] for r in res), auth_outcome=auth,
                         baseline_outcome="correct" if np.array_equal(key_b, sk) else "silent_wrong"))
    return rows


def summarise(rows):
    out = []
    for sh in dict.fromkeys(r["scheme"] for r in rows):
        for d in DENSITIES:
            R = [r for r in rows if r["scheme"] == sh and r["density"] == d]
            n = len(R); a = [r["auth_outcome"] for r in R]; b = [r["baseline_outcome"] for r in R]
            tot = n * N_SHARES
            out.append(dict(scheme=sh, density=label(d), trials=n,
                            pre_ECC_BER=round(float(np.mean([r["pre_ECC_BER"] for r in R])), 4),
                            post_ECC_BER=round(float(np.mean([r["post_ECC_BER"] for r in R])), 4),
                            EXACT=round(sum(r["n_exact"] for r in R) / tot, 2),
                            TOLERATED=round(sum(r["n_tolerated"] for r in R) / tot, 2),
                            REJECTED=round(sum(r["n_rejected"] for r in R) / tot, 2),
                            proposed_correct=round(a.count("correct") / n, 2),
                            proposed_no_key=round(a.count("no_key_detected") / n, 2),
                            proposed_silent_wrong=round(a.count("silent_wrong") / n, 2),
                            baseline_correct=round(b.count("correct") / n, 2),
                            baseline_silent_wrong=round(b.count("silent_wrong") / n, 2)))
    return out


def make_figures(summary, covers, scheme, quality=None):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fp.OUT.mkdir(exist_ok=True)
    x = list(range(len(DENSITIES))); xl = [label(d) for d in DENSITIES]
    schemes_ = list(dict.fromkeys(r["scheme"] for r in summary))
    mk = ["o", "^", "D"]
    # Figure 1: correct-key rate against noise density
    fig, ax = plt.subplots(figsize=(8, 4.6))
    R0 = [r for r in summary if r["scheme"] == schemes_[0]]
    ax.plot(x, [r["baseline_correct"] * 100 for r in R0], marker="s", ms=9, lw=2.5, ls="--", color="black", label="Baseline (no ECC, no checks)", zorder=1)
    for i, sh in enumerate(schemes_):
        R = [r for r in summary if r["scheme"] == sh]
        ax.plot(x, [r["proposed_correct"] * 100 for r in R], marker=mk[i % 3], ms=6, lw=1.6, label=f"Proposed, {sh}", zorder=2 + i)
    ax.set_xticks(x); ax.set_xticklabels(xl, rotation=45, ha="right")
    ax.set_xlabel("Salt-and-pepper noise density"); ax.set_ylabel("Correct key rate (%)"); ax.set_ylim(-3, 103)
    ax.grid(alpha=0.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(fp.OUT / "noise_density_key_rate.png", dpi=200); plt.close(fig)
    # Figure 2: BER after ECC and silent-wrong-key rate of the baseline
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, sh in enumerate(schemes_):
        R = [r for r in summary if r["scheme"] == sh]
        axs[0].plot(x, [r["post_ECC_BER"] for r in R], marker=mk[i % 3], lw=1.6, label=sh)
    axs[0].axhline(0.5, color="grey", ls=":", lw=1); axs[0].text(0, 0.51, "random guessing (0.5)", fontsize=8, color="grey")
    axs[0].set_ylabel("BER after ECC decoding"); axs[0].set_title("Hidden bits are damaged", fontsize=10)
    axs[1].plot(x, [r["baseline_silent_wrong"] * 100 for r in R0], marker="s", color="black", lw=1.8, label="Baseline: silently wrong key")
    axs[1].plot(x, [r["proposed_silent_wrong"] * 100 for r in R0], marker="o", color="tab:green", lw=1.8, label="Proposed: silently wrong key")
    axs[1].set_ylabel("Runs with a silently wrong key (%)"); axs[1].set_ylim(-3, 103); axs[1].set_title("What the receiver is told", fontsize=10)
    axs[1].legend(fontsize=8)
    for a_ in axs:
        a_.set_xticks(x); a_.set_xticklabels(xl, rotation=45, ha="right"); a_.set_xlabel("Salt-and-pepper noise density"); a_.grid(alpha=0.3)
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(fp.OUT / "noise_density_ber_and_silent_wrong.png", dpi=200); plt.close(fig)
    # Figure 3: image quality and SimHash distance (Tests A and B)
    if quality:
        import collections
        by = collections.defaultdict(list)
        for r in quality: by[r["density"]].append(r)
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
        axs[0].plot(x, [np.mean([r["PSNR_stego_vs_noisy"] for r in by[d]]) for d in DENSITIES], marker="o", color="tab:blue")
        axs[0].set_ylabel("PSNR of noisy image (dB)"); axs[0].set_title("Image quality (Test A)", fontsize=10)
        m = [np.mean([r["simhash_distance"] for r in by[d]]) for d in DENSITIES]
        lo = [min(r["simhash_distance"] for r in by[d]) for d in DENSITIES]; hi = [max(r["simhash_distance"] for r in by[d]) for d in DENSITIES]
        axs[1].fill_between(x, lo, hi, alpha=0.2, color="tab:orange", label="min to max over images")
        axs[1].plot(x, m, marker="o", color="tab:orange", label="mean over images")
        axs[1].axhline(fp.TAU, color="tab:red", ls="--", label=f"threshold tau = {fp.TAU}")
        axs[1].set_yscale("symlog", linthresh=3); axs[1].set_ylim(0, 110); axs[1].set_yticks([0, 1, 2, 3, 10, 30, 100]); axs[1].set_yticklabels(["0", "1", "2", "3", "10", "30", "100"]); axs[1].set_ylabel("SimHash distance (bits, compressed scale)")
        axs[1].set_title("SimHash tolerance (Test B)", fontsize=10); axs[1].legend(fontsize=8)
        for a_ in axs:
            a_.set_xticks(x); a_.set_xticklabels(xl, rotation=45, ha="right"); a_.set_xlabel("Salt-and-pepper noise density"); a_.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(fp.OUT / "noise_density_quality_simhash.png", dpi=200); plt.close(fig)
        rows = [dict(density=label(d), PSNR=round(float(np.mean([r["PSNR_stego_vs_noisy"] for r in by[d]])), 2),
                     SSIM=round(float(np.mean([r["SSIM_stego_vs_noisy"] for r in by[d]])), 3),
                     mean_simhash_distance=round(float(np.mean([r["simhash_distance"] for r in by[d]])), 1),
                     max_simhash_distance=int(max(r["simhash_distance"] for r in by[d])),
                     share_of_images_within_tau=round(float(np.mean([r["within_tau"] for r in by[d]])), 2)) for d in DENSITIES]
        fp.save_csv("noise_density_quality_means.csv", rows)
    # image grid for the first image
    sk = np.random.default_rng(10_000).integers(0, 2, fp.KEY_BITS).astype(np.uint8)
    p = fp.sender(covers, sk, scheme)[0]
    show = [0.001, 0.1, 0.3, 0.5, 0.7, 0.9]
    fig, axes = plt.subplots(len(show), 3, figsize=(7, 2.3 * len(show)))
    for row, d in enumerate(show):
        noisy = sp(d)(p["stego"], np.random.default_rng(7))
        r = fp.receive_share(noisy, p, scheme)
        for col, (im, t) in enumerate([(noisy, f"Received, {label(d)} noise"), (r["recovered"], "Restored cover"), (None, "")]):
            a = axes[row, col]; a.axis("off")
            if im is not None: a.imshow(im, cmap="gray", vmin=0, vmax=255); a.set_title(t, fontsize=8)
            else: a.text(0.5, 0.5, f"{r['decision']}\nSimHash distance {r['lsh_dist']}\nSHA-256 equal: {r['sha_ok']}",
                         ha="center", va="center", fontsize=9)
    fig.tight_layout(); fig.savefig(fp.OUT / "noise_density_image_grid.png", dpi=200); plt.close(fig)
    print("saved the figures in the results folder")


if __name__ == "__main__":
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    trials = 1 if quick else 10
    images = fp.load_images()
    names = list(images)[:N_SHARES]; covers = [images[n] for n in names]
    schemes = fp.schemes()
    print(f"{len(covers)} images, {trials} trial(s), {len(DENSITIES)} densities, schemes: {[s.name for s in schemes]}")
    print("Test A and B: image quality and SimHash distance ...")
    quality = test_quality_and_simhash(covers, schemes[2], names)
    fp.save_csv("noise_density_quality_simhash.csv", quality)
    print("Test C: full pipeline ...")
    rows = []
    for sch in schemes:
        for t in range(trials):
            rows += test_full_pipeline(covers, sch, t)
            print(f"  {sch.name}: trial {t + 1}/{trials} done")
    fp.save_csv("noise_density_full_pipeline.csv", rows)
    summary = summarise(rows)
    fp.save_csv("noise_density_summary.csv", summary)
    make_figures(summary, covers, schemes[2], quality)
    print("\nSummary (proposed correct / no key / silent wrong | baseline correct / silent wrong):")
    for r in summary:
        print(f"{r['scheme']:<24}{r['density']:<7}{r['proposed_correct']:<6}{r['proposed_no_key']:<6}{r['proposed_silent_wrong']:<6}| "
              f"{r['baseline_correct']:<6}{r['baseline_silent_wrong']:<6} postBER {r['post_ECC_BER']}")