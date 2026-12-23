## How it works

1. **Split the key.** Counting-based secret sharing (CBSS) turns the key into shares. Any 3 shares rebuild a key.
2. **Hide the sshares.** Each share is embedded in a grayscale image using an integer wavelet transform (IWT) and Hamming (7,4) coding.
3. **Protect the data.** Error-correcting codes (ECC) help the hidden data survive noise.
4. **Authenticate.** SHA-256 detects any exact change, while a SimHash (LSH) tolerates small, harmless changes. Each image is marked `EXACT`, `TOLERATED` or `REJECTED`.
5. **Rebuild the key.** Only shares that pass the checks are used.

Default settings in `full_pipeline.py`: 128-bit key, 3 shares to rebuild it, and a SimHash threshold of 3 bits.

## Folder structure

```text
.
├── full_pipeline.py    End-to-end pipeline
├── cbss/               Counting-based secret sharing
├── iwt/                Integer wavelet transform and related experiments
├── ecc/                Error-correcting codes and their comparison
├── lsh/                SimHash, threshold selection and held-out checks
├── eval/               Hamming embedding, image metrics, baseline and steganalysis
├── experiments/        Extra experiments: noise, tampering, histograms, resizing
├── data/               Images, plus scripts to load, convert and check them
└── results/            CSV files and figures written by the experiments
```

## Setup

Requires Python 3.

```bash
git clone https://github.com/IsabellaMok/sipi_dataset.git
cd sipi_dataset
pip install numpy pillow matplotlib opencv-python scikit-image scikit-learn reedsolo
```

## Quick start

Run every command from the main project folder.

```bash
python full_pipeline.py quick    # short check
python full_pipeline.py          # full run
```

> **Note:** running a script overwrites its files in `results/`, including in `quick` mode. Commit any results you want to keep first.

## Experiments

| Experiment | Command |
|---|---|
| Compare hashes and choose the SimHash threshold | `python lsh/lsh_experiment.py` |
| Block-wise SimHash | `python lsh/lsh_block_experiment.py` |
| Check the threshold on held-out images | `python lsh/heldout_tau.py data/heldout_images` |
| SHA-256 compared with SimHash | `python lsh/matched_sha_lsh.py` * |
| Compare error-correcting codes | `python ecc/ecc_experiment.py` |
| Compare Hamming (7,4) and (15,11) | `python eval/hamming_compare.py data/heldout_images` |
| Integrated experiment | `python iwt/integrated_experiment.py` |
| Median filter attack | `python iwt/median_experiment.py` * |
| Diagnostics | `python iwt/diagnostics.py` |
| Salt-and-pepper noise, 0.05% to 90% | `python experiments/noise_density_experiment.py` * |
| Three types of tampering | `python experiments/tamper_grid_experiment.py` |
| Image quality and histograms | `python experiments/histogram_ncc_experiment.py` |
| Bilinear compared with Lanczos resizing | `python experiments/interp_compare_experiment.py` |

\* Add `quick` to the end of the command for a shorter run.

To use the BOSSbase images in a held-out check, replace `data/heldout_images` with `data/bossbase_subset`.

## Data

| Folder | Contents |
|---|---|
| `data/color_images/` | Original colour images |
| `data/gray_images/` | The 5 main test images: Airplane, Baboon, Peppers, Sailboat, Splash |
| `data/heldout_original/` | Original `.tiff` files of the held-out images |
| `data/heldout_images/` | The 5 held-out images as `.png` |
| `data/bossbase_subset/` | 5 images from BOSSbase |

The main and held-out images come from the [USC-SIPI Image Database](https://sipi.usc.edu/database/). The images belong to their original owners, so check each source's terms before reusing them.