# MicroSegAPT

MicroSegAPT segments atom probe tomography reconstructions ion by ion. It reads
only the reconstructed coordinates and the mass-to-charge of every ion; no
range file or element list is needed. A fixed front end matches the specimen's
spectrum with natural isotope patterns, and a 53,452-parameter network predicts
four labels per ion: precipitate (phase) membership, chemical ordering,
solute-cluster membership and phase boundaries. A separate semantic companion
assigns one of six categories or leaves a precipitate ion unclassified.

<p align="center">
  <a href="figures/architecture.pdf">
    <img src="figures/architecture.png" alt="Model architecture" width="447" height="600">
  </a>
</p>

## Install

Python 3.10 or later with a CUDA build of PyTorch 2.6 or later.
Use the editable installation below so the CLI can find the data, weights
and configuration files in the checkout.

```bash
git clone https://github.com/mehrpad/MicroSegAPT.git
cd MicroSegAPT
pip install -e ".[dl,synthetic,test]"
```

## Run

Bundled example (two-phase simulation 3, 1,250,000 ions, test-only):

```bash
python -m microsegapt evaluate --output outputs/simulation_3 --device cuda
```

Expected phase F1 0.935 (AP 0.982).

Own data: one NPZ per specimen with `coords` (N x 3, nm) and `mc` (N, Da).

```bash
python -m microsegapt predict --input specimen.npz --output outputs/specimen
```

Outputs keep the original ion order: one `.npy` probability file per head,
`semantic_probabilities.npy`, `semantic_ids.npy` and `report.json`.
ID 0 denotes matrix and IDs 1–6 follow the named categories in `classes`.
ID 7 (unclassified precipitate) remains inside the phase mask. It has no separate
probability column. The report lists all eight IDs in `semantic_id_names`.

After assembling all tiles, the companion keeps a name if its conditional
probability is at least 0.50 and at least four of the eight nearest other
precipitate ions within 1 nm share the provisional name. The vote uses the
original labels in one pass. Binary thresholds are stored in the checkpoint.
Large reconstructions are processed in 24 nm tiles with a 16 nm halo (`--core-nm`, `--halo-nm`,
`--maximum-context`).

## Accuracy

Mean F1 over complete test specimens for three seeds (17, 42, 73); the shipped
reference (seed 17) in brackets.

| Benchmark | F1 |
| --- | ---: |
| Two-phase simulations (10) | 0.873 +- 0.003 [0.876] |
| Three-phase simulations (3) | 0.771 +- 0.016 [0.783] |
| AtomNet ordering (8) | 0.747 +- 0.008 [0.750] |
| HiPerClust cluster membership (20) | 0.9618 +- 0.0001 [0.962] |

The evaluation in `configs/reproduction.json` uses the default inference settings
on all 13 simulations for each seed. The manuscript and package use the regional phase
head trained with constituent weighting. Seed 17 (epoch 610) had the highest
validation score among the three runs of this architecture. The phase threshold determines
foreground membership. Only foreground ions receive a semantic category.
The confusion matrices include matrix ions and an unclassified prediction column.
An unclassified true precipitate counts as a miss for its true category.

## Weights

Only load checkpoints from trusted sources. The public copies use relative paths
and plain version strings. The model tensors and thresholds are unchanged.

| File | Content | SHA-256 |
| --- | --- | --- |
| `weights/final_weights.pt` | Binary model, stage 3, seed 17, epoch 610 | `f5d55a7c8b35…` |
| `weights/semantic.pt` | Semantic companion of the final weights, seed 17, epoch 11 | `115a16738506…` |
| `weights/initial_training_weights.pt` | Stage-2 weights (supplied identities); start of stage 3 | `3a2b5b6eda40…` |

## Training data and training

Download the binary training bank from [Zenodo (10.5281/zenodo.25526758)](https://doi.org/10.5281/zenodo.25526758).
Verify `microsegapt_training_bank_v3.zip` against the SHA-256 checksum in
[configs/training.json](configs/training.json), then extract it in the working directory.

Labels: every ion of a precipitate is a phase positive; only the solute ions of
a solute cluster are cluster positives; cluster members in groups with fewer than five observed solute ions are
not supervised. The 1,698 records comprise 1,578 synthetic records in 41 families
(984 / 324 / 270), 28 / 4 / 8 AtomNet and 40 / 20 / 20 HiPerClust records.

Regenerate the synthetic records (identical array by array to the bank of the
shipped weights; `configs/synthetic_bank.json`):

```bash
microsegapt-generate-bank --output synthetic_bank
microsegapt-prepare-bank --manifest synthetic_bank/sources.json --output synthetic_training_bank
```

Training runs in three stages (160 updates per epoch, crops of at most 16,384
ions):

```bash
microsegapt-train --raw-root microsegapt_training_bank --output outputs/stage1 \
    --learning-rate 0.0003 --selection harmonic --no-cluster-replay
microsegapt-train --raw-root microsegapt_training_bank --output outputs/stage2 \
    --initialize outputs/stage1/model_best.pt
microsegapt-train --raw-root microsegapt_training_bank --output outputs/stage3 --epochs 640 \
    --initialize outputs/stage2/model_best.pt --select-from-initialization \
    --input-frontend peellocal --true-input-fraction 0.5 --resample-synthetic-spectra
```

The companion uses 1,158 synthetic records across 33 families. Training requires
the separate per-ion annotations (`phase_instance`, `phase_subtype` and their
validity masks). These annotations are absent from the binary training archive.
With the annotated bank, run
`microsegapt-train-semantic --raw-root annotated_bank --output outputs/semantic`.
Training uses 24 epochs of 200 updates, class-balanced sampling and AdamW
with cosine decay from 3e-4 to 1e-5. Validation macro F1 of the provisional category map
determines the checkpoint.
Checkpoints and thresholds are selected on validation data only.
`configs/training.json` records the recipe and checksums.

## Tests

```bash
pytest -q
```
