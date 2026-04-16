#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Binary Model Test — V15 PyTorch (FFT channels + optional FNO hybrid)
Optimized for throughput and compatibility:
- torch.amp autocast + GradScaler (no deprecation warnings)
- Force FFT to float32 inside FNO to avoid cuFFT FP16 size limits
- CuDNN autotune + high matmul precision
- Faster DataLoader (more workers, prefetch, persistent workers)
- OpenCV thread control
- Early-stop patience fixed
- Optional torch.compile (PyTorch 2+) via --compile
- Fail-fast if CUDA missing + debug prints + light timing
"""

import os, sys, math, json, gc, time, ctypes, random, argparse, shutil
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from collections import Counter

import numpy as np
import cv2
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim import AdamW
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
import torch.backends.cudnn as cudnn

# ----------------------------- GPU / Runtime optimizations -----------------------------
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass
cudnn.benchmark = True
cv2.setNumThreads(0)

try:
    import albumentations as A
    _HAVE_ALB = True
except Exception:
    _HAVE_ALB = False

from torchvision.models import mobilenet_v3_large, efficientnet_b0, convnext_tiny
from torchvision.models import MobileNet_V3_Large_Weights, EfficientNet_B0_Weights, ConvNeXt_Tiny_Weights
from sklearn.model_selection import train_test_split, StratifiedKFold

# ----------------------------- Defaults / IO -----------------------------
DATA_PATH       = os.environ.get("DATA_PATH", r"/data")
MODEL_SAVE_DIR  = os.environ.get("MODEL_SAVE_DIR", r"/workspace/weights_v12")
MODELS_DIR      = os.path.join(MODEL_SAVE_DIR, "models")
FIGS_DIR        = os.path.join(MODEL_SAVE_DIR, "figs")

IMG_SIZE        = int(os.environ.get("IMG_SIZE", 224))
BATCH_SIZE      = int(os.environ.get("BATCH_SIZE", 32))
EPOCHS          = int(os.environ.get("EPOCHS", 40))
BASE_LR         = float(os.environ.get("BASE_LR", 5e-4))
LOGIT_TAU       = float(os.environ.get("LOGIT_TAU", 0.1))
MIXUP_ALPHA     = 0.2
CUTMIX_ALPHA    = 1.0
AUG_FLIP_PROB   = 0.5
AUG_TRANSLATE   = 0.10
AUG_ZOOM        = 0.10
AUG_CONTRAST    = 0.10

USE_SWA         = True
SWA_START_EPOCH = max(3, int(EPOCHS * 0.5))
EARLY_STOP_PATIENCE = int(os.environ.get("EARLY_STOP_PATIENCE", 5))

USE_FFT = False
IN_CH   = 3

RANDOM_STATE    = 42
random.seed(RANDOM_STATE); np.random.seed(RANDOM_STATE); torch.manual_seed(RANDOM_STATE)

IMG_EXTS = (".jpg",".jpeg",".png",".bmp",".tif",".tiff",".npy")

# Device (fail fast on CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cuda":
    raise RuntimeError(
        "CUDA is not available inside this container. "
        "Run `nvidia-smi` in the container and start Docker with --gpus all."
    )

# ----------------------------- Utils -----------------------------
def ensure_outdirs():
    Path(MODEL_SAVE_DIR).mkdir(parents=True, exist_ok=True)
    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    Path(FIGS_DIR).mkdir(parents=True, exist_ok=True)

def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def list_classes(data_path: str, min_images: int = 1) -> List[str]:
    out = []
    for d in sorted(os.listdir(data_path)):
        dd = os.path.join(data_path, d)
        if os.path.isdir(dd) and not d.startswith("_"):
            n = sum(1 for f in os.listdir(dd) if f.lower().endswith(IMG_EXTS))
            if n >= min_images: out.append(d)
    if not out:
        raise RuntimeError("No classes found; check DATA_PATH")
    return out

def gather_images_for_class(data_path: str, cls: str) -> List[str]:
    d = os.path.join(data_path, cls)
    if not os.path.isdir(d): return []
    return [os.path.join(d,f) for f in os.listdir(d) if f.lower().endswith(IMG_EXTS)]

def read_stack(path: str, img_size: int) -> Optional[np.ndarray]:
    if path.lower().endswith(".npy"):
        arr = np.load(path)
        if arr.ndim == 2: arr = np.expand_dims(arr, -1)
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
        arr = cv2.resize(arr, (img_size, img_size))
        return arr.astype(np.float32)
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None: return None
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    im = cv2.resize(im, (img_size, img_size))
    return im.astype(np.float32)

def compute_logit_bias(y: np.ndarray, tau: float) -> float:
    pos = float(y.sum()); N = float(len(y))
    if N <= 0: return 0.0
    pi = np.clip(pos/max(N,1.0), 1e-6, 1-1e-6)
    return float(tau*np.log(pi/(1-pi)))

def class_balanced_weights(y: np.ndarray, beta: float=0.9999) -> np.ndarray:
    n_pos = float(y.sum()); n_neg = float(len(y)-n_pos)
    def eff(n): return (1.0 - beta**max(n,1.0)) / (1.0 - beta)
    w_pos = 1.0 / eff(n_pos); w_neg = 1.0 / eff(n_neg)
    mean = (w_pos*(n_pos/len(y)) + w_neg*(n_neg/len(y)))
    w_pos/=max(mean,1e-9); w_neg/=max(mean,1e-9)
    return np.where(y>0.5, w_pos, w_neg).astype(np.float32)

def _clean_state_dict(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k == "n_averaged":
            continue
        if k.startswith("module."):
            out[k[len("module."):]] = v
        else:
            out[k] = v
    return out

# ----------------------------- FFT features -----------------------------
def compute_fft_features(arr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    spectrum = np.log1p(magnitude)
    spectrum = cv2.normalize(spectrum, None, 0, 255, cv2.NORM_MINMAX)
    spectrum = np.stack([spectrum]*3, axis=-1).astype(np.float32)
    return spectrum

# ----------------------------- Augment / Mixers -----------------------------
def build_train_aug():
    if _HAVE_ALB:
        return A.Compose([
            A.HorizontalFlip(p=AUG_FLIP_PROB),
            A.Affine(translate_percent=AUG_TRANSLATE, scale=(1.0-AUG_ZOOM, 1.0+AUG_ZOOM), p=1.0),
            A.RandomBrightnessContrast(brightness_limit=AUG_CONTRAST, contrast_limit=AUG_CONTRAST, p=0.7),
            A.CoarseDropout(max_holes=2, max_height=int(IMG_SIZE*0.10), max_width=int(IMG_SIZE*0.10), p=0.25),
        ])
    return None

def imagenet_normalize(t: torch.Tensor) -> torch.Tensor:
    mean = t.new_tensor([0.485,0.456,0.406])[None,:,None,None]
    std  = t.new_tensor([0.229,0.224,0.225])[None,:,None,None]
    return (t - mean) / std

def apply_mixup_cutmix(batch, labels, sample_weights=None):
    r = random.random()
    if r < 0.33 and MIXUP_ALPHA > 0:
        lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)
        idx = torch.randperm(batch.size(0), device=batch.device)
        batch = lam*batch + (1-lam)*batch[idx]
        labels = lam*labels + (1-lam)*labels[idx]
        if sample_weights is not None:
            sw = lam*sample_weights + (1-lam)*sample_weights[idx]
            return batch, labels, sw
        return batch, labels, None
    elif r < 0.66 and CUTMIX_ALPHA > 0:
        lam = np.random.beta(CUTMIX_ALPHA, CUTMIX_ALPHA)
        B, C, H, W = batch.shape
        idx = torch.randperm(B, device=batch.device)
        cx = np.random.randint(W); cy = np.random.randint(H)
        cut_w = int(np.sqrt(1-lam) * W)
        cut_h = int(np.sqrt(1-lam) * H)
        x1 = np.clip(cx - cut_w//2, 0, W); x2 = np.clip(cx + cut_w//2, 0, W)
        y1 = np.clip(cy - cut_h//2, 0, H); y2 = np.clip(cy + cut_h//2, 0, H)
        batch[:, :, y1:y2, x1:x2] = batch[idx, :, y1:y2, x1:x2]
        area = (x2-x1)*(y2-y1)
        lam_adj = 1.0 - area/(W*H+1e-9)
        labels = lam_adj*labels + (1-lam_adj)*labels[idx]
        if sample_weights is not None:
            sw = lam_adj*sample_weights + (1-lam_adj)*sample_weights[idx]
            return batch, labels, sw
        return batch, labels, None
    else:
        return batch, labels, sample_weights

# ----------------------------- Dataset -----------------------------
class BinaryOVRDataset(Dataset):
    def __init__(self, pos_paths: List[str], neg_paths: List[str], train: bool=True, use_fft: bool=False):
        self.pos = pos_paths
        self.neg = neg_paths
        self.train = train
        self.use_fft = use_fft
        self.aug = build_train_aug()

    def __len__(self):
        return len(self.pos) + len(self.neg)

    def __getitem__(self, idx):
        if idx < len(self.pos):
            p = self.pos[idx]; y = 1.0
        else:
            p = self.neg[idx-len(self.pos)]; y = 0.0
        arr = read_stack(p, IMG_SIZE)
        if arr is None:
            arr = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)
        if self.train and self.aug is not None:
            arr = self.aug(image=arr)["image"]

        if self.use_fft:
            fft_img = compute_fft_features(arr)
            arr = np.concatenate([arr, fft_img], axis=-1)  # (H,W,6)
            t = torch.from_numpy(arr.transpose(2,0,1)).float()/255.0  # (6,H,W)
            rgb = imagenet_normalize(t[:3].unsqueeze(0)).squeeze(0)
            fft = (t[3:] - t[3:].mean()) / (t[3:].std() + 1e-6)
            t = torch.cat([rgb, fft], dim=0)
        else:
            t = torch.from_numpy(arr.transpose(2,0,1)).float()/255.0
            t = imagenet_normalize(t.unsqueeze(0)).squeeze(0)

        return t, torch.tensor([y], dtype=torch.float32), p

# ----------------------------- Fast DataLoader -----------------------------
def make_loader(pos, neg, batch=BATCH_SIZE, train=True, weights=None, drop_last=True, use_fft=False):
    ds = BinaryOVRDataset(pos, neg, train=train, use_fft=use_fft)
    num_workers = min(12, os.cpu_count() or 4)
    loader_args = dict(
        batch_size=batch,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True
    )
    # Log DataLoader config once per call
    print(f"[dataloader] train={train} batch_size={batch} workers={num_workers} "
          f"prefetch=4 persistent=True pin_memory=True")

    if train and weights is not None:
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(ds, sampler=sampler, drop_last=drop_last, **loader_args)
    return DataLoader(ds, shuffle=train, drop_last=(train and drop_last), **loader_args)

# ----------------------------- Backbones -----------------------------
def adapt_first_conv_mbv3(m, in_ch=6):
    conv1 = m.features[0][0]
    new = nn.Conv2d(in_ch, conv1.out_channels, kernel_size=conv1.kernel_size,
                    stride=conv1.stride, padding=conv1.padding, bias=conv1.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv1.weight
        if in_ch > 3:
            new.weight[:, 3:] = 0.0
    m.features[0][0] = new
    return m

def adapt_first_conv_efficientnet(m, in_ch=6):
    conv1 = m.features[0][0]
    new = nn.Conv2d(in_ch, conv1.out_channels, kernel_size=conv1.kernel_size,
                    stride=conv1.stride, padding=conv1.padding, bias=conv1.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv1.weight
        if in_ch > 3:
            new.weight[:, 3:] = 0.0
    m.features[0][0] = new
    return m

def adapt_first_conv_convnext(m, in_ch=6):
    conv1 = m.features[0][0]
    new = nn.Conv2d(in_ch, conv1.out_channels, kernel_size=conv1.kernel_size,
                    stride=conv1.stride, padding=conv1.padding, bias=conv1.bias is not None)
    with torch.no_grad():
        new.weight[:, :3] = conv1.weight
        if in_ch > 3:
            new.weight[:, 3:] = 0.0
    m.features[0][0] = new
    return m

def build_backbone(name: str="mbv3l", in_ch: int = 3):
    name = (name or "mbv3l").lower()
    if name in ("effb0","efficientnet_b0","efficientnet-b0"):
        try:
            w = EfficientNet_B0_Weights.IMAGENET1K_V1
            m = efficientnet_b0(weights=w)
            if in_ch != 3: m = adapt_first_conv_efficientnet(m, in_ch=in_ch)
            body = nn.Sequential(*list(m.features), m.avgpool)
            out_dim = m.classifier[1].in_features
            return body, out_dim
        except Exception:
            pass
    if name == "convnext_tiny":
        try:
            w = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            m = convnext_tiny(weights=w)
            if in_ch != 3: m = adapt_first_conv_convnext(m, in_ch=in_ch)
            body = nn.Sequential(m.features, nn.AdaptiveAvgPool2d((1,1)))
            out_dim = m.classifier[2].in_features
            return body, out_dim
        except Exception:
            pass
    w = MobileNet_V3_Large_Weights.IMAGENET1K_V1
    m = mobilenet_v3_large(weights=w)
    if in_ch != 3: m = adapt_first_conv_mbv3(m, in_ch=in_ch)
    body = nn.Sequential(*list(m.features), m.avgpool)
    out_dim = m.classifier[0].in_features
    return body, out_dim

class OVRHead(nn.Module):
    def __init__(self, feat_dim: int):
        super().__init__()
        self.fc = nn.Linear(feat_dim, 1)
    def forward(self, x):
        if x.dim() == 4:
            x = torch.flatten(x, 1)
        return self.fc(x)

# ----------------------------- FNO components -----------------------------
class SpectralConv2d(nn.Module):
    """
    2D spectral convolution: rfft2 -> low-mode weights -> irfft2
    FFT is always computed in float32 to avoid cuFFT FP16 power-of-two restriction.
    """
    def __init__(self, in_channels, out_channels, modes_x=16, modes_y=16):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.weight_real = nn.Parameter(torch.randn(in_channels, out_channels, modes_x, modes_y) * 0.02)
        self.weight_imag = nn.Parameter(torch.randn(in_channels, out_channels, modes_x, modes_y) * 0.02)

    def forward(self, x):
        # Force FFT path to float32 for stability with non-power-of-two sizes (e.g., 224x224)
        orig_dtype = x.dtype
        x32 = x.to(torch.float32)

        B, C, H, W = x32.shape
        x_ft = torch.fft.rfft2(x32, norm="ortho")  # complex64

        Hf, Wf = x_ft.shape[-2], x_ft.shape[-1]
        mx = min(self.modes_x, Hf)
        my = min(self.modes_y, Wf)

        # Build complex weights (complex64) from float32 real/imag params
        wr = self.weight_real[:, :, :mx, :my]
        wi = self.weight_imag[:, :, :mx, :my]
        w_comp = torch.complex(wr, wi)  # (Cin, Cout, mx, my)

        out_ft = torch.zeros(B, self.out_channels, Hf, Wf, dtype=torch.complex64, device=x32.device)
        # x_ft: (B, Cin, mx, my); w_comp: (Cin, Cout, mx, my) -> (B, Cout, mx, my)
        out_ft[:, :, :mx, :my] = torch.einsum("bcmn,comn->bonm", x_ft[:, :, :mx, :my], w_comp)

        y = torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")  # float32
        return y.to(orig_dtype)

class FNOBlock(nn.Module):
    def __init__(self, width, modes_x=16, modes_y=16, mlp_ratio=2.0):
        super().__init__()
        self.spec = SpectralConv2d(width, width, modes_x, modes_y)
        self.w = nn.Conv2d(width, width, 1)
        self.act = nn.GELU()
        mlp_hidden = int(width * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(width, mlp_hidden, 1),
            nn.GELU(),
            nn.Conv2d(mlp_hidden, width, 1)
        )

    def forward(self, x):
        y = self.spec(x) + self.w(x)
        y = self.act(y)
        y = y + self.mlp(y)
        return y

class FNOBranch(nn.Module):
    def __init__(self, in_ch=6, width=64, blocks=3, modes_x=16, modes_y=16):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, width, 1)
        self.blocks = nn.ModuleList([FNOBlock(width, modes_x, modes_y) for _ in range(blocks)])
        self.norm = nn.BatchNorm2d(width)
        self.head = nn.AdaptiveAvgPool2d((1,1))

    def forward(self, x):
        z = self.proj(x)
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        z = self.head(z)
        return z

class HybridFNOBody(nn.Module):
    def __init__(self, cnn_name="mbv3l", in_ch=6, fno_width=64, fno_blocks=3, fno_modes=16):
        super().__init__()
        self.cnn, self.cnn_dim = build_backbone(cnn_name, in_ch=in_ch)
        self.fno = FNOBranch(in_ch=in_ch, width=fno_width, blocks=fno_blocks, modes_x=fno_modes, modes_y=fno_modes)
        self.dim = self.cnn_dim + fno_width
    def forward(self, x):
        cnn_feats = self.cnn(x)
        fno_feats = self.fno(x)
        feats = torch.cat([cnn_feats, fno_feats], dim=1)
        return feats

class OVRModel(nn.Module):
    def __init__(self, backbone_name: str="mbv3l",
                 use_fno: bool=False, in_ch: int=3,
                 fno_width: int=64, fno_blocks: int=3, fno_modes: int=16):
        super().__init__()
        if use_fno:
            self.body = HybridFNOBody(backbone_name, in_ch=in_ch, fno_width=fno_width, fno_blocks=fno_blocks, fno_modes=fno_modes)
            feat_dim = self.body.dim
        else:
            self.body, feat_dim = build_backbone(backbone_name, in_ch=in_ch)
        self.head = OVRHead(feat_dim)
    def forward(self, x):
        feats = self.body(x)
        logits = self.head(feats)
        return logits, feats

# ----------------------------- Loss: ASL + OHEM -----------------------------
class HybridASL_OHEM(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05,
                 enable_ohem=True, ohem_frac=0.5, ohem_min=16,
                 logit_bias: float=0.0):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.enable_ohem = enable_ohem
        self.ohem_frac = ohem_frac
        self.ohem_min = ohem_min
        self.logit_bias = float(logit_bias)

    def forward(self, logits, targets):
        x = logits + self.logit_bias
        p = torch.sigmoid(x)
        if self.clip and self.clip > 0:
            p = torch.clamp(p, self.clip, 1.0 - self.clip)
        pos = targets
        neg = 1.0 - targets
        log_p = -F.softplus(-x)
        log1_p = -F.softplus(x)
        loss_pos = -pos * ((1.0 - p) ** self.gamma_pos) * log_p
        loss_neg = -neg * ((p) ** self.gamma_neg) * log1_p
        elem = (loss_pos + loss_neg).view(-1)

        if not self.enable_ohem:
            return elem.mean()

        with torch.no_grad():
            pos_mask = (targets.view(-1) > 0.5)
            neg_mask = ~pos_mask
            if neg_mask.sum() == 0:
                return elem.mean()
            neg_losses = elem[neg_mask]
            k = max(int(self.ohem_frac * neg_losses.numel()),
                    min(self.ohem_min, neg_losses.numel()))
            if k <= 0:
                keep = torch.arange(elem.numel(), device=elem.device)
            else:
                topk_vals, topk_idx = torch.topk(neg_losses, k=k, largest=True, sorted=False)
                neg_idx_all = torch.nonzero(neg_mask, as_tuple=False).view(-1)
                hard_neg_idx = neg_idx_all[topk_idx]
                pos_idx = torch.nonzero(pos_mask, as_tuple=False).view(-1)
                keep = torch.cat([pos_idx, hard_neg_idx], dim=0)
        return elem[keep].mean()

# ----------------------------- Metrics / Calibration -----------------------------
@torch.no_grad()
def predict_logits(model, loader):
    model.eval()
    out = []
    for xb, yb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        logits, _ = model(xb)
        out.append(logits.detach().cpu())
    return torch.cat(out, dim=0).numpy()

def sigmoid_np(x): return 1.0/(1.0 + np.exp(-x))

def calibrate_temperature(z: np.ndarray, y: np.ndarray, t_min=0.25, t_max=4.0, num=41) -> float:
    z = np.clip(z.reshape(-1), -60, 60); y = y.reshape(-1)
    Ts = np.geomspace(t_min, t_max, num=num)
    best_T, best_bce = 1.0, 1e9
    for T in Ts:
        p = sigmoid_np(z/float(T))
        eps = 1e-7
        bce = -(y*np.log(np.clip(p,eps,1-eps)) + (1-y)*np.log(np.clip(1-p,eps,1-eps))).mean()
        if bce < best_bce:
            best_bce, best_T = bce, float(T)
    return float(best_T)

def tune_f1(y_prob: np.ndarray, y_true: np.ndarray, grid_n: int=199) -> float:
    y = (y_true.reshape(-1) > 0.5).astype(np.int32)
    p = y_prob.reshape(-1)
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0, 1, grid_n):
        yhat = (p>=t).astype(np.int32)
        tp = np.sum((yhat==1)&(y==1))
        fp = np.sum((yhat==1)&(y==0))
        fn = np.sum((yhat==0)&(y==1))
        prec = tp/(tp+fp+1e-9); rec = tp/(tp+fn+1e-9)
        f1 = 2*prec*rec/(prec+rec+1e-9)
        if f1 > best_f1: best_f1, best_t = f1, float(t)
    return float(best_t)

def tune_fbeta(y_prob: np.ndarray, y_true: np.ndarray, beta: float=2.0, grid_n: int=199) -> float:
    y = (y_true.reshape(-1) > 0.5).astype(np.int32)
    p = y_prob.reshape(-1)
    b2 = beta*beta
    best_t, best_f = 0.5, -1.0
    for t in np.linspace(0, 1, grid_n):
        yhat = (p>=t).astype(np.int32)
        tp = np.sum((yhat==1)&(y==1))
        fp = np.sum((yhat==1)&(y==0))
        fn = np.sum((yhat==0)&(y==1))
        prec = tp/(tp+fp+1e-9); rec = tp/(tp+fn+1e-9)
        f = (1+b2)*prec*rec/(b2*prec + rec + 1e-9)
        if f > best_f: best_f, best_t = f, float(t)
    return float(best_t)

# ----------------------------- HNM -----------------------------
@torch.no_grad()
def pick_hard_negatives(model, neg_paths: List[str], max_eval: int, top_k: int) -> List[str]:
    if top_k <= 0 or len(neg_paths) == 0:
        return []
    eval_list = list(neg_paths)
    random.shuffle(eval_list)
    eval_list = eval_list[:min(max_eval, len(eval_list))]

    scores = []
    for p in eval_list:
        arr = read_stack(p, IMG_SIZE)
        if arr is None: continue
        if USE_FFT:
            fft_img = compute_fft_features(arr)
            arr = np.concatenate([arr, fft_img], axis=-1)
            t = torch.from_numpy(arr.transpose(2,0,1)).float()/255.0
            rgb = imagenet_normalize(t[:3].unsqueeze(0)).squeeze(0)
            fft = (t[3:] - t[3:].mean()) / (t[3:].std() + 1e-6)
            t = torch.cat([rgb, fft], dim=0)
        else:
            t = torch.from_numpy(arr.transpose(2,0,1)).float()/255.0
            t = imagenet_normalize(t.unsqueeze(0)).squeeze(0)
        x = t.unsqueeze(0).to(device)
        logits, _ = model(x)
        scores.append((float(logits.squeeze().detach().cpu().numpy()), p))
    if not scores:
        random.shuffle(neg_paths)
        return neg_paths[:top_k]
    scores.sort(key=lambda x: x[0], reverse=True)
    return [p for _,p in scores[:min(top_k, len(scores))]]

# ----------------------------- Training Core (torch.amp + debug) -----------------------------
def _run_epochs(model, opt, criterion, tr_loader, val_loader, epochs, swa_model=None, swa_scheduler=None,
                early_stop_patience: int = 0):
    best_val = float("inf")
    best_state = None
    best_epoch = -1
    no_improve = 0

    scaler = torch.amp.GradScaler("cuda")

    for epoch in range(epochs):
        model.train()
        running = 0.0; n = 0

        for xb, yb, _ in tr_loader:
            # ---------- DEBUG: first-batch device check ----------
            if epoch == 0 and n == 0:
                print("[debug] xb.device:", xb.device)
                print("[debug] model first param device:",
                      next((p.device for p in model.parameters()), "N/A"))
                if torch.cuda.is_available():
                    d = torch.cuda.current_device()
                    print("[debug] torch current device:", d, torch.cuda.get_device_name(d))

            t0 = time.time()

            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            xb, yb, _ = apply_mixup_cutmix(xb, yb, None)

            t1 = time.time()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits, _ = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(opt)
            scaler.update()

            t2 = time.time()

            if epoch == 0 and n == 0:
                print(f"[debug] first batch timings — load/H2D: {(t1-t0)*1000:.1f} ms, "
                      f"fwd+bwd: {(t2-t1)*1000:.1f} ms")

            running += float(loss.item()) * xb.size(0)
            n += xb.size(0)

        if swa_model is not None and swa_scheduler is not None and (epoch+1) >= SWA_START_EPOCH and early_stop_patience <= 0:
            swa_model.update_parameters(model)
            swa_scheduler.step()

        vloss = 0.0; vn = 0
        model.eval()
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    z, _ = model(xb)
                    v = criterion(z, yb)
                vloss += float(v.item())*xb.size(0); vn += xb.size(0)

        val_mean = vloss/max(1,vn)
        print(f"[{epoch+1:03d}/{epochs:03d}] train_loss={running/max(1,n):.4f}  val_loss={val_mean:.4f}")

        if val_mean + 1e-9 < best_val:
            best_val = val_mean
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in (model.module if hasattr(model, "module") else model).state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if early_stop_patience > 0 and no_improve >= early_stop_patience:
            print(f"[early-stop] No improvement for {early_stop_patience} epochs — stopping at epoch {epoch+1}. Best @ {best_epoch} (val_loss={best_val:.4f}).")
            break

    return {"best_state": best_state, "best_val": best_val, "best_epoch": best_epoch}

# ----------------------------- One-fold wrapper -----------------------------
def _train_one_fold_internal(cls_name: str,
                             fold_idx: int,
                             tr_loader,
                             val_loader,
                             backbone: str,
                             freeze_backbone_epochs: int,
                             loss_asl_gamma_neg: int,
                             ohem: bool,
                             hnm_rounds: int,
                             hnm_max_eval: int,
                             logit_bias: float,
                             early_stop_patience: int,
                             use_fft: bool,
                             use_fno: bool,
                             fno_width: int,
                             fno_blocks: int,
                             fno_modes: int,
                             compile_model: bool=False):
    in_ch = 6 if use_fft else 3
    model = OVRModel(backbone_name=backbone,
                     use_fno=use_fno,
                     in_ch=in_ch,
                     fno_width=fno_width,
                     fno_blocks=fno_blocks,
                     fno_modes=fno_modes).to(device)

    if compile_model:
        try:
            model = torch.compile(model, mode="max-autotune")
            print("[compile] torch.compile enabled.")
        except Exception as e:
            print(f"[compile] skipped: {e}")

    opt = AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4)

    if USE_SWA and early_stop_patience <= 0:
        swa_model = AveragedModel(model)
        swa_scheduler = SWALR(opt, anneal_strategy="cos", anneal_epochs=1, swa_lr=BASE_LR*0.5)
    else:
        swa_model = None; swa_scheduler = None

    criterion = HybridASL_OHEM(
        gamma_neg=loss_asl_gamma_neg, gamma_pos=0, clip=0.05,
        enable_ohem=bool(ohem), ohem_frac=0.5, ohem_min=16,
        logit_bias=logit_bias
    )

    def set_backbone_trainable(flag: bool):
        for p in model.body.parameters(): p.requires_grad = flag

    if freeze_backbone_epochs and freeze_backbone_epochs > 0:
        set_backbone_trainable(False)
        _ = _run_epochs(model, opt, criterion, tr_loader, val_loader,
                        epochs=freeze_backbone_epochs, swa_model=None, swa_scheduler=None,
                        early_stop_patience=0)
        set_backbone_trainable(True)

    run_info = _run_epochs(model, opt, criterion, tr_loader, val_loader,
                           epochs=EPOCHS, swa_model=swa_model, swa_scheduler=swa_scheduler,
                           early_stop_patience=max(0, int(early_stop_patience)))

    if run_info["best_state"] is not None:
        (model.module if hasattr(model, "module") else model).load_state_dict(run_info["best_state"], strict=False)
        print(f"[best] Restored epoch {run_info['best_epoch']} (val_loss={run_info['best_val']:.4f}).")

    hnm_added = 0
    if hnm_rounds and hnm_rounds > 0:
        Xp_tr = tr_loader.dataset.pos
        Xn_pool = tr_loader.dataset.neg
        for _ in range(hnm_rounds):
            hard_neg = pick_hard_negatives(model, Xn_pool, max_eval=hnm_max_eval,
                                           top_k=max(len(Xp_tr), 50))
            if not hard_neg: break
            hnm_added += len(hard_neg)
            Xn_tr_ext = Xn_pool + hard_neg
            tr_loader_hnm = make_loader(Xp_tr, Xn_tr_ext, batch=BATCH_SIZE, train=True, drop_last=True, use_fft=use_fft)
            _ = _run_epochs(model, opt, criterion, tr_loader_hnm, val_loader,
                            epochs=max(2, EPOCHS//6), swa_model=None, swa_scheduler=None,
                            early_stop_patience=0)

    if USE_SWA and early_stop_patience <= 0 and swa_model is not None:
        update_bn(tr_loader, swa_model, device=device)
        model = swa_model

    z_list, y_list = [], []
    with torch.no_grad():
        model.eval()
        for xb, yb, _ in val_loader:
            xb = xb.to(device, non_blocking=True); yb = yb.numpy()
            z, _ = model(xb)
            z_list.append(z.detach().cpu().numpy()); y_list.append(yb)
    z = np.clip(np.concatenate(z_list,0).reshape(-1), -60, 60)
    y = np.concatenate(y_list,0).reshape(-1)

    T_star = calibrate_temperature(z, y)
    pT = sigmoid_np(z / max(T_star, 1e-6))
    thr = tune_f1(pT, y)

    ckpt = os.path.join(MODELS_DIR, f"ovr_{cls_name.replace(' ','_')}_f{fold_idx}.pt")
    Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
    to_save = model.module if hasattr(model, "module") else model
    sd = to_save.state_dict()
    torch.save({"state_dict": sd, "backbone": backbone, "img_size": IMG_SIZE, "in_ch": in_ch,
                "use_fno": use_fno, "fno_w": fno_width, "fno_b": fno_blocks, "fno_m": fno_modes}, ckpt)
    print(f"[SAVE] {cls_name} (fold {fold_idx}) -> {ckpt}")

    yhat = (pT >= thr).astype(np.int32)
    tp = int(np.sum((yhat==1)&(y==1))); fp = int(np.sum((yhat==1)&(y==0))); fn = int(np.sum((yhat==0)&(y==1)))
    prec = tp/(tp+fp+1e-9); rec = tp/(tp+fn+1e-9); f1 = 2*prec*rec/(prec+rec+1e-9)
    acc = float((yhat == y.astype(np.int32)).mean())
    print(f"[{cls_name} f{fold_idx}] T={T_star:.3f} thr={thr:.3f} | P={prec:.3f} R={rec:.3f} F1={f1:.3f} | Acc={acc:.3f}")

    return {
        "hnm_added": int(hnm_added),
        "T": float(T_star),
        "thr": float(min(thr, 1.0)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "val_acc": float(acc)
    }, ckpt

# ----------------------------- OVR Trainer (K-fold) -----------------------------
def train_single_ovr(cls_name: str,
                     pos_paths: List[str],
                     neg_paths: List[str],
                     backbone: str,
                     lr_mode: str,
                     freeze_backbone_epochs: int,
                     loss_asl_gamma_neg: int,
                     ohem: bool,
                     neg_ratio: float,
                     hnm_rounds: int,
                     hnm_max_eval: int,
                     beta_cbw: float,
                     threshold_mode: str,
                     beta_f: float,
                     f_grid: int,
                     max_thr: float,
                     folds: int = 1,
                     fold_seed: int = 42,
                     early_stop_patience: int = 0,
                     use_fft: bool = False,
                     use_fno: bool = False,
                     fno_width: int = 64,
                     fno_blocks: int = 3,
                     fno_modes: int = 16,
                     compile_model: bool=False):

    if neg_ratio is not None and len(pos_paths) > 0:
        target_neg = int(math.ceil(len(pos_paths) * max(1e-6, neg_ratio)))
        neg_used = list(neg_paths) if target_neg >= len(neg_paths) else random.sample(neg_paths, target_neg)
    else:
        neg_used = list(neg_paths)

    X_all = pos_paths + neg_used
    y_all = np.concatenate([
        np.ones((len(pos_paths),), dtype=np.int64),
        np.zeros((len(neg_used),), dtype=np.int64)
    ], axis=0)

    logit_bias = compute_logit_bias(y_all.astype(np.float32), LOGIT_TAU) if LOGIT_TAU > 0 else 0.0
    _ = class_balanced_weights(y_all.astype(np.float32), beta=beta_cbw)

    model_paths, T_list, thr_list, fold_metrics = [], [], [], []
    hnm_added_total = 0

    if folds <= 1:
        Xp_tr, Xp_val = train_test_split(pos_paths, test_size=0.2, random_state=fold_seed, stratify=np.ones(len(pos_paths)))
        Xn_tr, Xn_val = train_test_split(neg_used,   test_size=0.2, random_state=fold_seed, stratify=np.zeros(len(neg_used)))
        tr_loader = make_loader(Xp_tr, Xn_tr, batch=BATCH_SIZE, train=True, weights=None, drop_last=True, use_fft=use_fft)
        val_loader = make_loader(Xp_val, Xn_val, batch=BATCH_SIZE, train=False, use_fft=use_fft)
        stats, ckpt = _train_one_fold_internal(
            cls_name, 1, tr_loader, val_loader, backbone,
            freeze_backbone_epochs, loss_asl_gamma_neg, ohem,
            hnm_rounds, hnm_max_eval, logit_bias,
            early_stop_patience=early_stop_patience,
            use_fft=use_fft, use_fno=use_fno,
            fno_width=fno_width, fno_blocks=fno_blocks, fno_modes=fno_modes,
            compile_model=compile_model
        )
        hnm_added_total += stats.get("hnm_added", 0)
        model_paths.append(ckpt); T_list.append(stats["T"]); thr_list.append(stats["thr"])
        fold_metrics.append({"fold": 1, "precision": stats["precision"], "recall": stats["recall"], "f1": stats["f1"], "val_acc": stats["val_acc"]})
        return {
            "model_paths": model_paths, "T_list": T_list, "thr_list": thr_list,
            "metrics": fold_metrics, "hnm_added_total": hnm_added_total
        }

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=fold_seed)
    X_all_np, y_all_np = np.array(X_all), np.array(y_all)

    fold_idx = 0
    for tr_idx, va_idx in skf.split(X_all_np, y_all_np):
        fold_idx += 1
        X_tr, X_val = X_all_np[tr_idx].tolist(), X_all_np[va_idx].tolist()
        y_tr, y_val = y_all_np[tr_idx], y_all_np[va_idx]

        Xp_tr = [p for p, lab in zip(X_tr, y_tr) if lab == 1]
        Xn_tr = [p for p, lab in zip(X_tr, y_tr) if lab == 0]
        Xp_val = [p for p, lab in zip(X_val, y_val) if lab == 1]
        Xn_val = [p for p, lab in zip(X_val, y_val) if lab == 0]

        tr_loader = make_loader(Xp_tr, Xn_tr, batch=BATCH_SIZE, train=True, weights=None, drop_last=True, use_fft=use_fft)
        val_loader = make_loader(Xp_val, Xn_val, batch=BATCH_SIZE, train=False, use_fft=use_fft)

        stats, ckpt = _train_one_fold_internal(
            cls_name, fold_idx, tr_loader, val_loader, backbone,
            freeze_backbone_epochs, loss_asl_gamma_neg, ohem,
            hnm_rounds, hnm_max_eval, logit_bias,
            early_stop_patience=early_stop_patience,
            use_fft=use_fft, use_fno=use_fno,
            fno_width=fno_width, fno_blocks=fno_blocks, fno_modes=fno_modes,
            compile_model=compile_model
        )
        hnm_added_total += stats.get("hnm_added", 0)
        model_paths.append(ckpt); T_list.append(stats["T"]); thr_list.append(stats["thr"])
        fold_metrics.append({"fold": fold_idx, "precision": stats["precision"], "recall": stats["recall"], "f1": stats["f1"], "val_acc": stats["val_acc"]})

    return {
        "model_paths": model_paths, "T_list": T_list, "thr_list": thr_list,
        "metrics": fold_metrics, "hnm_added_total": hnm_added_total
    }

# ----------------------------- Eval-100 -----------------------------
@torch.no_grad()
def eval_random_100(data_path: str, classes: List[str], manifest_path: str, seed: int=42):
    rng = random.Random(seed)
    with open(manifest_path, "r") as f:
        man = json.load(f)

    models = man.get("models", [])
    temps  = (man.get("head_calibration", {}) or {})

    class_to_paths = {}
    for m in models:
        label = m["class"]; path = m["path"]
        class_to_paths.setdefault(label, []).append(path)

    loaded = {}
    for label, paths in class_to_paths.items():
        loaded[label] = []
        T_mean = float((temps.get(label, {}) or {}).get("T", 1.0))
        for path in paths:
            state = torch.load(path, map_location="cpu")
            in_ch = int(state.get("in_ch", 3))
            mdl = OVRModel(state.get("backbone","mbv3l"),
                           use_fno=bool(state.get("use_fno", False)),
                           in_ch=in_ch,
                           fno_width=int(state.get("fno_w", 64)),
                           fno_blocks=int(state.get("fno_b", 3)),
                           fno_modes=int(state.get("fno_m", 16))).to(device)
            sd = _clean_state_dict(state["state_dict"])
            mdl.load_state_dict(sd, strict=False)
            mdl.eval()
            loaded[label].append((mdl, T_mean, in_ch))

    items = []
    for c in classes:
        d = os.path.join(data_path, c)
        for f in os.listdir(d):
            if f.lower().endswith(IMG_EXTS):
                items.append((c, os.path.join(d,f)))
    if not items:
        print("[EVAL-100] No images."); return
    sample = rng.sample(items, min(100, len(items)))

    correct = 0
    per_tot = Counter(); per_ok = Counter()
    labels = sorted(loaded.keys())

    for true_c, p in sample:
        arr = read_stack(p, IMG_SIZE)
        if arr is None: continue

        def to_tensor(in_ch):
            if in_ch == 6:
                fft_img = compute_fft_features(arr)
                arr6 = np.concatenate([arr, fft_img], axis=-1)
                t = torch.from_numpy(arr6.transpose(2,0,1)).float()/255.0
                rgb = imagenet_normalize(t[:3].unsqueeze(0)).squeeze(0)
                fft = (t[3:] - t[3:].mean()) / (t[3:].std() + 1e-6)
                return torch.cat([rgb, fft], dim=0)
            else:
                t = torch.from_numpy(arr.transpose(2,0,1)).float()/255.0
                return imagenet_normalize(t.unsqueeze(0)).squeeze(0)

        class_probs = []
        for lbl in labels:
            fold_probs = []
            for mdl, T, in_ch in loaded[lbl]:
                x = to_tensor(in_ch).unsqueeze(0).to(device)
                z,_ = mdl(x)
                z = float(np.clip(z.detach().cpu().numpy().reshape(-1)[0], -60, 60))
                fold_probs.append(1.0/(1.0 + math.exp(-z / max(T, 1e-6))))
            class_probs.append(float(np.mean(fold_probs)))

        pred_lbl = labels[int(np.argmax(class_probs))]
        true_lbl = true_c.replace("_"," ")
        per_tot[true_lbl]+=1
        if pred_lbl == true_lbl:
            correct+=1; per_ok[true_lbl]+=1

    acc = correct/max(1,len(sample))
    print(f"\n[EVAL-100] Top-1 accuracy on {len(sample)} random images = {acc:.3f}")
    print("[EVAL-100] Per-class (sample):")
    for lbl in sorted(per_tot.keys()):
        print(f"  - {lbl:>16s}: {per_ok[lbl]}/{per_tot[lbl]} = {(per_ok[lbl] / max(1, per_tot[lbl])):.3f}")

# ----------------------------- Manifest -----------------------------
def write_manifest(out_path: str,
                   classes: List[str],
                   model_entries: List[Dict[str,str]],
                   thresholds: Dict[str, float],
                   temps: Dict[str, Dict[str, float]],
                   img_size: int,
                   tta_num: int = 1,
                   tta_combine: str = "uniform",
                   hnm_stats: Dict[str, Dict] | None = None,
                   class_tuning_dump: Dict[str, Dict] | None = None):
    manifest = {
        "format": {"name": "ovr_ensemble_manifest", "version": 1},
        "classes": classes,
        "img_size": int(img_size),
        "tta": {"num_augmentations": int(tta_num), "combine": tta_combine},
        "models": model_entries,
        "stacking": {"multi_class": "multi", "coef": np.eye(len(classes), len(classes)).tolist(), "intercept": [0.0]*len(classes)},
        "calibration": {"method": "none", "params": {}},
        "head_calibration": {"method": "temperature", "per_class": temps},
        "thresholds": thresholds,
        "metadata": {
            "hnm": hnm_stats or {},
            "class_tuning": class_tuning_dump or {}
        }
    }
    save_json(manifest, out_path)
    print(f"📝 Manifest written → {out_path}")

# ----------------------------- Keep Awake (Windows) -----------------------------
class KeepAwakeWindows:
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    def __init__(self, enabled: bool=False):
        self.enabled = enabled and os.name == "nt"
        self._prev = None
    def __enter__(self):
        if not self.enabled: return self
        try:
            self._prev = ctypes.windll.kernel32.SetThreadExecutionState(
                self.ES_CONTINUOUS | self.ES_SYSTEM_REQUIRED
            )
            print("[keep-awake] Windows sleep prevention active.")
        except Exception as e:
            print(f"[keep-awake] Failed: {e}")
        return self
    def __exit__(self, exc_type, exc, tb):
        if not self.enabled: return False
        try:
            ctypes.windll.kernel32.SetThreadExecutionState(self.ES_CONTINUOUS)
            print("[keep-awake] stopped.")
        except Exception:
            pass
        return False

# ----------------------------- Main -----------------------------
def main():
    global DATA_PATH, MODEL_SAVE_DIR, MODELS_DIR, EARLY_STOP_PATIENCE, USE_FFT, IN_CH

    p = argparse.ArgumentParser()
    p.add_argument("--strategy", required=True, choices=["ovr_separate"])
    p.add_argument("--data_path", default=DATA_PATH)
    p.add_argument("--save_dir",  default=MODEL_SAVE_DIR)
    p.add_argument("--backbone",  default="mbv3l", choices=["mbv3l","effb0","convnext_tiny"])
    p.add_argument("--neg_ratio", type=float, default=2.5)
    p.add_argument("--freeze_backbone_epochs", type=int, default=2)
    p.add_argument("--lr_mode", default="none", choices=["none","cosine","plateau"])
    p.add_argument("--ohem", action="store_true")
    p.add_argument("--hnm_rounds", type=int, default=0)
    p.add_argument("--hnm_max_eval", type=int, default=1500)
    p.add_argument("--beta_cbw", type=float, default=0.9999)
    p.add_argument("--threshold_mode", default="f1", choices=["f1","fbeta"])
    p.add_argument("--beta_f", type=float, default=2.0)
    p.add_argument("--f_grid", type=int, default=199)
    p.add_argument("--max_thr", type=float, default=1.0)
    p.add_argument("--min_images", type=int, default=1)
    p.add_argument("--keep_awake", action="store_true")
    p.add_argument("--eval100", action="store_true")
    p.add_argument("--manifest_tta", type=int, default=1)
    p.add_argument("--manifest_tta_combine", default="uniform")
    p.add_argument("--folds", type=int, default=1)
    p.add_argument("--fold_seed", type=int, default=42)
    p.add_argument("--early_stop_patience", type=int, default=5)
    p.add_argument("--use_fft", action="store_true")
    p.add_argument("--use_fno", action="store_true")
    p.add_argument("--fno_width", type=int, default=64)
    p.add_argument("--fno_blocks", type=int, default=3)
    p.add_argument("--fno_modes", type=int, default=16)
    p.add_argument("--compile", action="store_true")
    args = p.parse_args()

    DATA_PATH = args.data_path
    MODEL_SAVE_DIR = args.save_dir
    MODES_DIR = os.path.join(MODEL_SAVE_DIR, "models")
    MODELS_DIR = MODES_DIR
    EARLY_STOP_PATIENCE = max(0, int(args.early_stop_patience))
    ensure_outdirs()

    USE_FFT = bool(args.use_fft)
    IN_CH = 6 if USE_FFT else 3

    with KeepAwakeWindows(args.keep_awake):
        classes = list_classes(DATA_PATH, min_images=args.min_images)
        print("Detected classes:", classes)

        model_entries = []
        thresholds = {}
        temps = {}
        hnm_stats = {}

        for ci, c in enumerate(classes):
            pos_paths = gather_images_for_class(DATA_PATH, c)
            neg_paths = []
            for c2 in classes:
                if c2 == c: continue
                neg_paths.extend(gather_images_for_class(DATA_PATH, c2))
            print(f"\n==== OVR: {c} vs rest ====")
            print(f"[OVR] {c}: pos={len(pos_paths)}  neg_all={len(neg_paths)}  ratio={args.neg_ratio}")

            stats = train_single_ovr(
                cls_name=c.replace("_"," "),
                pos_paths=pos_paths,
                neg_paths=neg_paths,
                backbone=args.backbone,
                lr_mode=args.lr_mode,
                freeze_backbone_epochs=args.freeze_backbone_epochs,
                loss_asl_gamma_neg=4,
                ohem=bool(args.ohem),
                neg_ratio=args.neg_ratio,
                hnm_rounds=max(0, args.hnm_rounds),
                hnm_max_eval=args.hnm_max_eval,
                beta_cbw=args.beta_cbw,
                threshold_mode=args.threshold_mode,
                beta_f=args.beta_f,
                f_grid=args.f_grid,
                max_thr=args.max_thr,
                folds=args.folds,
                fold_seed=args.fold_seed,
                early_stop_patience=EARLY_STOP_PATIENCE,
                use_fft=USE_FFT,
                use_fno=bool(args.use_fno),
                fno_width=args.fno_width,
                fno_blocks=args.fno_blocks,
                fno_modes=args.fno_modes,
                compile_model=bool(args.compile)
            )

            for mp in stats["model_paths"]:
                model_entries.append({"class": c.replace("_"," "), "path": mp})

            thresholds[c.replace("_"," ")] = float(np.mean(stats["thr_list"]))
            temps[c.replace("_"," ")] = {"T": float(np.mean(stats["T_list"]))}
            if stats.get("hnm_added_total",0) > 0:
                hnm_stats[c] = {"added": int(stats["hnm_added_total"]), "folds": int(args.folds)}

        manifest_path = os.path.join(MODEL_SAVE_DIR, "ensemble_manifest.json")
        write_manifest(
            out_path=manifest_path,
            classes=sorted(set([m["class"] for m in model_entries])),
            model_entries=model_entries,
            thresholds=thresholds,
            temps=temps,
            img_size=IMG_SIZE,
            tta_num=args.manifest_tta,
            tta_combine=args.manifest_tta_combine,
            hnm_stats=hnm_stats
        )
        save_json({
            "format": {"name": "ovr_index", "version": 1},
            "models_dir": MODELS_DIR,
            "classes": [{"name": cls, "files": [m["path"] for m in model_entries if m["class"]==cls]} for cls in sorted(set([m["class"] for m in model_entries]))],
            "thresholds": thresholds,
            "temperature": {k: v.get("T",1.0) for k,v in temps.items()}
        }, os.path.join(MODEL_SAVE_DIR, "ovr_index.json"))
        print("🗂  Wrote ovr_index.json (quick-load map)")

        if args.eval100:
            eval_random_100(DATA_PATH, classes, manifest_path)

if __name__ == "__main__":
    main()
