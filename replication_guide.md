# Replication Guide

This guide explains how to reproduce training and inference for the cyanobacteria one-vs-rest (OVR) classification project on Windows.

## Quick Start

This project is designed to run on **Windows with an NVIDIA GPU**. The training script requires CUDA, so the intended workflow is:

- use **Windows**
- use **WSL2**
- use **Docker Desktop**
- run the project inside the **NVIDIA PyTorch container**

If you want the closest reproduction of the uploaded setup, follow the Windows workflow below exactly.

---

## 1. Project Files

Recommended repository structure:

```text
project-root/
├── Binary_Model_Test_V15_PyTorch.py
├── Image_sorter_ovr.py
├── requirements.txt
├── .gitignore
├── README.md
└── docs/
    └── replication_guide.md
```

Main files:

- `Binary_Model_Test_V15_PyTorch.py` — main OVR training script
- `Image_sorter_ovr.py` — image sorting script for trained models
- `requirements.txt` — Python package list
- `.gitignore` — excludes weights, outputs, local data, and temporary files
- `README.md` — high-level project overview
- `docs/replication_guide.md` — setup and usage guide

---

## 2. Dataset Structure

The training script expects one folder per class under the dataset root.

Example:

```text
DATA_ROOT/
├── Class_A/
│   ├── img1.jpg
│   ├── img2.png
│   └── img3.npy
├── Class_B/
│   ├── img4.jpg
│   └── img5.tif
└── Class_C/
```

Supported file types include:

- `.jpg`
- `.jpeg`
- `.png`
- `.bmp`
- `.tif`
- `.tiff`
- `.npy`

Notes:

- each class folder should be a direct subfolder of the data root
- keep training data outside the GitHub repository
- do not store raw datasets in the repo

---

## 3. System Requirements

To reproduce the training workflow as uploaded, use:

- Windows
- NVIDIA GPU
- up-to-date NVIDIA driver
- WSL2
- Ubuntu installed in WSL
- Docker Desktop
- Docker Desktop WSL integration enabled
- Docker GPU support enabled

Recommended:

- Windows 10 or 11
- Ubuntu 22.04 under WSL
- Docker Desktop configured to use the WSL 2 backend

---

## 4. Enable WSL2

Open **PowerShell as Administrator** and run:

```powershell
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
wsl --set-default-version 2
```

Reboot if Windows prompts you to do so.

Then install Ubuntu from the Microsoft Store if it is not already installed.

---

## 5. Verify Docker and GPU Access

Inside Ubuntu/WSL, run:

```bash
docker --version
nvidia-smi
```

You should confirm:

- Docker is installed and available
- the NVIDIA GPU is visible
- CUDA access is working correctly inside your environment

If `nvidia-smi` does not work, fix that before moving on.

---

## 6. Suggested Folder Layout on Windows

Example layout:

```text
C:\Users\YOUR_NAME\Desktop\cyano-project\code
C:\Users\YOUR_NAME\Desktop\cyano-project\data
C:\Users\YOUR_NAME\Desktop\cyano-project\output
C:\Users\YOUR_NAME\Desktop\cyano-project\source
```

Suggested purpose of each folder:

- `code` — repository files and scripts
- `data` — labeled training data
- `output` — weights, manifests, figures, logs
- `source` — unlabeled images to sort after training

Put your repository files in the `code` folder.

---

## 7. Start the NVIDIA PyTorch Container

### From Ubuntu/WSL

```bash
docker run --gpus all -it --rm \
  --shm-size=8g \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/code:/workspace" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/data:/data" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/output:/output" \
  nvcr.io/nvidia/pytorch:25.02-py3 bash
```

If you also want to sort new images later, add:

```bash
-v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/source:/source"
```

### From PowerShell

```powershell
docker run --gpus all -it --rm `
  --shm-size=8g `
  -v "C:\Users\YOUR_NAME\Desktop\cyano-project\code:/workspace" `
  -v "C:\Users\YOUR_NAME\Desktop\cyano-project\data:/data" `
  -v "C:\Users\YOUR_NAME\Desktop\cyano-project\output:/output" `
  nvcr.io/nvidia/pytorch:25.02-py3 bash
```

---

## 8. Install Dependencies Inside the Container

Once inside the container, run:

```bash
pip install --no-cache-dir -r /workspace/requirements.txt
```

The package list corresponds to:

```text
numpy<2
opencv-python-headless==4.10.0.84
albumentations==1.4.7
pillow
torch
torchvision
torchmetrics
scikit-learn
tqdm
matplotlib
```

To verify the install, run:

```bash
python -c "import albumentations, cv2, torch, torchvision, sklearn; print('Imports successful')"
```

---

## 9. Sanity Checks Inside the Container

Run:

```bash
ls /workspace
ls /data
nvidia-smi
```

Check that:

- `/workspace` contains your project files
- `/data` contains your class folders
- `nvidia-smi` works inside the container

If the GPU is not visible inside the container, training will fail.

---

## 10. Run Training

From inside the container:

```bash
cd /workspace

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

Optional flags:

- `--use_fft`
- `--use_fno`
- `--fno_width 64`
- `--fno_blocks 3`
- `--fno_modes 16`
- `--compile`

Expected outputs inside the save directory include:

- `models/`
- `figs/`
- `ensemble_manifest.json`
- `ovr_index.json`

---

## 11. Sort New Images After Training

After training, mount your unlabeled images as `/source` and run:

```bash
cd /workspace

python Image_sorter_ovr.py \
  --definition /workspace/weights_v12/ensemble_manifest.json \
  --input_root /source \
  --output_root /workspace/sorted_output \
  --mode copy \
  --unknown_policy unknown \
  --batch_size 64 \
  --weights_dtype fp16 \
  --csv_out pred_log.csv
```

Useful sorter options:

- `--mode move` — move files instead of copy
- `--folder_mode underscore` — replace spaces with underscores in folder names
- `--folder_mode sanitize` — sanitize output folder names
- `--unknown_policy argmax` — force the top class even below threshold
- `--weights_dtype fp32` — use full precision
- `--max_files N` — test on a limited number of files
- `--compile` — optionally compile the loaded models

The sorter will:

- scan the input folder recursively
- run inference with the trained OVR ensemble
- copy or move files into class-named folders
- write a CSV log for auditing

---

## 12. Reproducibility Checklist

For the closest reproduction, keep these consistent:

- same script version
- same dataset structure
- same command-line arguments
- same image size
- same batch size
- same backbone
- same fold count
- same Docker base image
- same thresholds and calibration settings
- same random seed behavior

Even small changes in preprocessing, data structure, or environment can affect results.

---

## 13. Common Issues

### `CUDA is not available inside this container`

Cause:

- container was not started with `--gpus all`
- Docker GPU support is not enabled
- NVIDIA driver or Docker integration is not configured correctly

Fix:

- make sure Docker Desktop GPU support is enabled
- start the container with `--gpus all`
- run `nvidia-smi` inside the container

### `No classes found; check DATA_PATH`

Cause:

- `/data` is empty
- the dataset path is mounted incorrectly
- class folders are not direct subfolders of the data root

Fix:

- confirm the volume mount is correct
- confirm the data root contains the expected class folders

### `ModuleNotFoundError`

Cause:

- required packages were not installed inside the environment

Fix:

```bash
pip install -r requirements.txt
```

### Out-of-memory errors

Possible fixes:

- reduce batch size
- use fewer folds
- use a lighter backbone
- disable optional features you do not need
- avoid FNO unless required

### Sorter cannot load models

Cause:

- wrong path to `ensemble_manifest.json` or `ovr_index.json`
- missing checkpoint files
- saved paths no longer match the current machine layout

Fix:

- confirm the manifest path
- confirm the referenced `.pt` files exist
- verify that the saved paths still match your current environment

---

## 14. Notes Before Publishing

Before pushing the repository to GitHub:

- keep datasets out of the repository
- keep large weight files out unless you use Git LFS
- replace personal absolute paths with placeholders
- make sure filenames are consistent everywhere
- keep examples generic for public use

---

## 15. Example Workflow Summary

### Train

```bash
docker run --gpus all -it --rm \
  --shm-size=8g \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/code:/workspace" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/data:/data" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/output:/output" \
  nvcr.io/nvidia/pytorch:25.02-py3 bash
```

Then run:

```bash
cd /workspace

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

### Sort

```bash
docker run --gpus all -it --rm \
  --shm-size=8g \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/code:/workspace" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/output:/output" \
  -v "/mnt/c/Users/YOUR_NAME/Desktop/cyano-project/source:/source" \
  nvcr.io/nvidia/pytorch:25.02-py3 bash
```

Then run:

```bash
cd /workspace

python Image_sorter_ovr.py \
  --definition /output/weights_v12/ensemble_manifest.json \
  --input_root /source \
  --output_root /workspace/sorted_output \
  --mode copy \
  --unknown_policy unknown \
  --batch_size 64 \
  --weights_dtype fp16 \
  --csv_out pred_log.csv
```
