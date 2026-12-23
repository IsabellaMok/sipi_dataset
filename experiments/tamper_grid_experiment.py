import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
"""
tamper_grid_experiment.py - Chapter 5 figure like Fig. 7 of Si (2024): one image under three tamper types, and what the framework decides.

Put this file in the same folder as full_pipeline.py and run it from the project root:
    python tamper_grid_experiment.py

What it does:
  1. Takes the first 5 images, a random 128-bit key (fixed seed), and the strongest code (rep3 + BCH (31,21)).
  2. Builds the 5 stego images (one share each) with the full pipeline.
  3. Tampers ONLY stego image 1 in three ways: a large block, a horizontal strip, and scattered pixels.
     Each tamper is drawn with a fixed seed, so the run can be repeated.
  4. Runs the real receiver on all 5 images and records, for the tampered share:
        decision (EXACT / TOLERATED / REJECTED), SimHash distance, SHA-256 check, and share guard;
     and for the whole key:
        authenticated rebuild (correct / no key / silently wrong) and baseline blind rebuild (correct / wrong).
  5. Saves a picture: tamper mask | stego image | tampered stego image | result text.

Outputs (results folder):
    results/tamper_grid.csv
    results/tamper_grid.png
Send these two files back. Only numbers from the CSV go into the thesis.
"""
import numpy as np
import full_pipeline as fp

SEED = 7
SHOW = 0          # which of the first 5 images is shown (0 = first image)


def block(im, r):
    m = np.zeros(im.shape, bool); h, w = im.shape; m[:, int(w * 0.75):] = True; return m


def strip(im, r):
    m = np.zeros(im.shape, bool); h, w = im.shape; m[int(h * 0.40):int(h * 0.55), :] = True; return m


def scattered(im, r):
    return r.random(im.shape) < 0.05


TAMPERS = [("Block (25% of the image)", block), ("Strip (15% of the image)", strip), ("Scattered pixels (5%)", scattered)]


def main():
    images = fp.load_images()
    names = list(images)[:5]
    covers = [images[n] for n in names]
    scheme = fp.schemes()[2]
    sk = np.random.default_rng(SEED).integers(0, 2, fp.KEY_BITS).astype(np.uint8)
    pkgs = fp.sender(covers, sk, scheme)
    rows, shots = [], []
    for ti, (label, fn) in enumerate(TAMPERS):
        rng = np.random.default_rng(100 + ti)
        stego = pkgs[SHOW]["stego"]
        mask = fn(stego, rng)
        tam = stego.copy(); tam[mask] = rng.integers(0, 256, int(mask.sum())).astype(np.uint8)
        res = []
        for i, p in enumerate(pkgs):
            res.append(fp.receive_share(tam if i == SHOW else p["stego"], p, scheme))
        ka, kb = fp.rebuild_authenticated(res), fp.rebuild_blind(res)
        auth = "no key" if ka is None else ("correct" if np.array_equal(ka, sk) else "SILENTLY WRONG")
        blind = "correct" if np.array_equal(kb, sk) else "WRONG (no warning)"
        r0 = res[SHOW]
        rows.append(dict(image=names[SHOW], tamper=label, pixels_changed=int(np.sum(tam != stego)),
                         share_decision=r0["decision"], simhash_distance=r0["lsh_dist"], sha256_ok=int(r0["sha_ok"]),
                         share_guard_ok=int(r0["share_ok"]), share_usable=int(r0["usable"]),
                         n_usable_of_5=sum(r["usable"] for r in res), authenticated_key=auth, baseline_key=blind))
        shots.append((label, mask, stego, tam, rows[-1]))
    fp.save_csv("tamper_grid.csv", rows)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(11, 8.6), squeeze=False)
    for r, (label, mask, stego, tam, row) in enumerate(shots):
        axs[r, 0].imshow(~mask, cmap="gray", vmin=0, vmax=1)
        axs[r, 1].imshow(stego, cmap="gray", vmin=0, vmax=255)
        axs[r, 2].imshow(tam, cmap="gray", vmin=0, vmax=255)
        for c in range(3): axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
        axs[r, 0].set_ylabel(label, fontsize=9)
        txt = (f"Share 1 decision: {row['share_decision']}\nSimHash distance: {row['simhash_distance']} (tau = {fp.TAU})\n"
               f"SHA-256 match: {'yes' if row['sha256_ok'] else 'no'}\nUsable shares: {row['n_usable_of_5']} of 5\n\n"
               f"Proposed key: {row['authenticated_key']}\nBaseline key: {row['baseline_key']}")
        axs[r, 3].axis("off"); axs[r, 3].text(0.0, 0.5, txt, va="center", fontsize=9, family="monospace")
        if r == 0:
            for c, t in enumerate(("Tamper area (black)", "Stego image (share 1)", "Tampered stego image", "Result")): axs[r, c].set_title(t, fontsize=10)
    fig.tight_layout(); fig.savefig(fp.OUT / "tamper_grid.png", dpi=200); plt.close(fig)
    print("saved results/tamper_grid.csv and results/tamper_grid.png")


if __name__ == "__main__":
    main()