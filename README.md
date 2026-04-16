# Cyanobacteria OVR Classifier

PyTorch-based one-vs-rest image classification pipeline for cyanobacteria imagery, with GPU training, ensemble manifests, and a post-training image sorter.

## What is in this repo

- `Binary_Model_Test_V15_PyTorch.py` — the main training script.
- `Image_sorter_ovr.py` — sorts images into predicted class folders using a trained OVR ensemble.
- `requirements.txt` — Python dependencies for local installs.
- `.gitignore` — excludes model weights, output folders, local data, and temporary files.
- `docs/replication_guide.md` — setup and reproducibility guide for Windows and macOS.

## Main features

- One-vs-rest training strategy
- GPU-first PyTorch training with AMP
- Optional FFT feature channels
- Optional FNO hybrid branch
- Hard negative mining and OHEM
- K-fold training support
- Ensemble manifest and quick-load index generation
- GPU image sorting from `ensemble_manifest.json` or `ovr_index.json`

## Expected dataset layout

The training script scans one folder per class under the data root. Supported image extensions include:

- `.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`, `.npy`

Example:

```text
/data
├── Class_A
│   ├── img1.jpg
│   └── img2.png
├── Class_B
│   ├── img3.jpg
│   └── img4.npy
└── Class_C
```

## Training

The script requires CUDA and exits early if GPU support is unavailable.

### Example training command

```bash
python Binary_Model_Test_V15_PyTorch.py \
  --strategy ovr_separate \
  --data_path /data \
  --save_dir /workspace/weights_v12 \
  --backbone convnext_tiny \
  --neg_ratio 3.0 \
  --freeze_backbone_epochs 1 \
  --ohem \
  --hnm_rounds 1 \
  --hnm_max_eval 2500 \
  --threshold_mode f1 \
  --folds 5 \
  --min_images 100 \
  --early_stop_patience 6 \
  --manifest_tta 1 \
  --manifest_tta_combine uniform \
  --eval100
```

### Key training arguments

- `--strategy ovr_separate`
- `--data_path`
- `--save_dir`
- `--backbone {mbv3l,effb0,convnext_tiny}`
- `--neg_ratio`
- `--freeze_backbone_epochs`
- `--ohem`
- `--hnm_rounds`
- `--hnm_max_eval`
- `--beta_cbw`
- `--threshold_mode {f1,fbeta}`
- `--beta_f`
- `--f_grid`
- `--max_thr`
- `--min_images`
- `--eval100`
- `--manifest_tta`
- `--manifest_tta_combine`
- `--folds`
- `--fold_seed`
- `--early_stop_patience`
- `--use_fft`
- `--use_fno`
- `--fno_width`
- `--fno_blocks`
- `--fno_modes`
- `--compile`

## Outputs

Training writes artifacts into the save directory, including:

- `models/`
- `figs/`
- `ensemble_manifest.json`
- `ovr_index.json`

## Sorting new images

After training, use the sorter to classify and copy or move images into class-named folders.

### Example sorter command

```bash
python Image_sorter_ovr.py \
  --definition /workspace/weights_v12/ensemble_manifest.json \
  --input_root /source \
  --output_root /workspace/sorted_output \
  --mode copy \
  --unknown_policy unknown \
  --batch_size 64 \
  --weights_dtype fp16 \
  --csv_out /workspace/sorted_output/pred_log.csv
```

### Key sorter arguments

- `--definition` — path to `ensemble_manifest.json` or `ovr_index.json`
- `--input_root` — folder to scan recursively
- `--output_root` — destination for sorted files
- `--mode {copy,move}`
- `--folder_mode {label,underscore,sanitize}`
- `--unknown_policy {unknown,argmax}`
- `--batch_size`
- `--max_files`
- `--weights_dtype {fp16,fp32}`
- `--compile`
- `--csv_out`

## Recommended workflow

For large jobs and better GPU compatibility, run inside the NVIDIA PyTorch Docker image rather than a bare local Python environment. The replication guide includes both Windows and macOS setups.

## Suggested repo structure

```text
.
├── Binary_Model_Test_V15_PyTorch.py
├── Image_sorter_ovr.py
├── requirements.txt
├── .gitignore
├── README.md
└── docs/
    └── replication_guide.md
```

## Notes before publishing

- Keep datasets out of the repo.
- Keep large weight files out of the repo unless you set up Git LFS.
- Replace machine-specific paths in examples if you want a public-facing version.
