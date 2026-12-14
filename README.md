# CSDS 465 Final Project — Efficient EEG Signals Classification with Lightweight CNNs and ViTs

We compare **8 CNNs, 4 Pure ViTs, and 4 convolution-enhanced ViTs** for four-class motor-imagery EEG classification. The goal is to understand the tradeoff between **test accuracy, model size, and computational cost** for potential edge-device use. Models are evaluated under both the **original split** and a separate **pooled 70/15/15 split**.

## Data preparation

- **Dataset:** [BCI Competition IV, Dataset 2a](https://www.bbci.de/competition/iv/) ([description](https://www.bbci.de/competition/iv/desc_2a.pdf), [true labels](https://www.bbci.de/competition/iv/results/ds2a/true_labels.zip)) — 9 participants, 22 EEG channels, 4 imagined-movement classes.
- Download the **GDF recordings** and the released **evaluation labels** from the dataset page.
- Open the **preprocessing `.ipynb` notebook in this project's root folder** in Google Colab. It loads GDF recordings using MNE-Python, extracts/preprocesses the trials, and exports `train.csv`, `val.csv`, and `test.csv` to the project root. The training scripts read these CSVs directly.
- To create the *separate* pooled split from those CSVs (once):

```bash
python prepare_pooled_splits.py --project-dir "$PWD" --seed 42
```

This creates `pooled_70_15_15/{train,val,test}.csv`. When the source CSVs lack recording-run IDs, this is a stratified **trial-level** split, not a run-held-out evaluation; do not directly equate its accuracy with original generalization.

## Setup

Run from the root directory:

```bash
bash setup_env.sh
```

## Train models (GPU / SLURM)

All models are trained for **500 epochs** with PyTorch, batch size 32, AdamW (LR `3e-4`, weight decay `0.01`), and best-validation-loss checkpoint selection. Submit jobs from the root directory:

```bash
sbatch slurm_files/shallow_convnet.slurm            # CNN, original split
sbatch slurm_files/shallow_pooled.slurm             # CNN, pooled 70/15/15 split
sbatch slurm_files/purevit_1m_original.slurm        # Pure ViT, original split
sbatch slurm_files/purevit_1m_pooled.slurm          # Pure ViT, pooled 70/15/15 split
sbatch slurm_files/convvit_1m_original.slurm        # ConvViT, original split
sbatch slurm_files/convvit_1m_pooled.slurm          # ConvViT, pooled 70/15/15 split
```

Other architectures have analogous `.slurm` files in the `slurm_files` folder. To submit all ViT jobs at once, use `bash submit_vit_jobs.sh`. Ensure the output subdirectories referenced in the SLURM scripts exist **before** submitting jobs. All experiment results and `.out`/`.err` logs stay within `results/` and `outputs/`, respectively.

## Summaries and figures (CPU only)

```bash
python collect_results.py               # Consolidated performance / latency tables
python plot_results.py                  # Main comparison plots
python plot_learning_grids.py           # Four learning-curve grids
python plot_training_tradeoffs.py       # Accuracy vs. parameters / training time
python plot_subject_accuracy_all.py     # Across subjects accuracy
```

Generated tables and plots are saved under `results/comparisons/`. Per-model results include accuracy, macro-F1, Cohen's kappa, learning curves, subject-wise accuracy, model complexity, and CPU/GPU inference latency, along with total training wall-clock time.

**Note:** GPU/CPU measurements are from the HPC environment; they are not measurements on physical mobile devices. 
