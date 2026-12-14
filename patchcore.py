"""
Minimal PatchCore (Roth et al., 2022) for MVTec AD.

Usage (Colab or local):
    python patchcore.py --root /content/mvtec_ad --category bottle --out bottle.pt

Expected dataset layout:
    mvtec_ad/bottle/train/good/*.png
    mvtec_ad/bottle/test/good/*.png
    mvtec_ad/bottle/test/broken_large/*.png      (one folder per defect type)
    mvtec_ad/bottle/ground_truth/broken_large/*_mask.png
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, Dataset
from torchvision import models

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
RESIZE, CROP = 256, 224


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def make_image_transform():
    return T.Compose([
        T.Resize(RESIZE, interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(CROP),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def make_mask_transform():
    return T.Compose([
        T.Resize(RESIZE, interpolation=T.InterpolationMode.NEAREST),
        T.CenterCrop(CROP),
        T.ToTensor(),
    ])


def denormalize(x):
    """(3,H,W) normalized tensor -> (H,W,3) uint8 numpy image."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    x = (x.cpu() * std + mean).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


class MVTecDataset(Dataset):
    def __init__(self, root, category, split):
        assert split in ("train", "test")
        self.img_tf = make_image_transform()
        self.mask_tf = make_mask_transform()
        base = os.path.join(root, category)
        self.items = []  # (image_path, mask_path or None, label)
        if split == "train":
            for p in sorted(glob.glob(os.path.join(base, "train", "good", "*.png"))):
                self.items.append((p, None, 0))
        else:
            for d in sorted(os.listdir(os.path.join(base, "test"))):
                for p in sorted(glob.glob(os.path.join(base, "test", d, "*.png"))):
                    if d == "good":
                        self.items.append((p, None, 0))
                    else:
                        stem = os.path.splitext(os.path.basename(p))[0]
                        m = os.path.join(base, "ground_truth", d, f"{stem}_mask.png")
                        self.items.append((p, m, 1))
        if not self.items:
            raise FileNotFoundError(f"No images found under {base}. Check --root / --category.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, mpath, label = self.items[i]
        img = self.img_tf(Image.open(path).convert("RGB"))
        if mpath is None:
            mask = torch.zeros(1, CROP, CROP)
        else:
            mask = (self.mask_tf(Image.open(mpath).convert("L")) > 0.5).float()
        return img, mask, label


# --------------------------------------------------------------------------
# Coreset subsampling (greedy k-center)
# --------------------------------------------------------------------------
@torch.no_grad()
def greedy_coreset(X, n_select, proj_dim=128, seed=0):
    """Pick n_select rows of X that cover the whole set well (approx. k-center greedy).
    Distances are computed in a random low-dim projection to keep it fast."""
    N, D = X.shape
    n_select = min(n_select, N)
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(D, proj_dim, generator=g) / proj_dim ** 0.5).to(X.device)
    Z = X @ proj  # (N, proj_dim)

    first = int(torch.randint(0, N, (1,), generator=g))
    selected = [first]
    min_d = ((Z - Z[first]) ** 2).sum(1)  # squared distance to nearest selected point
    for _ in range(n_select - 1):
        i = int(torch.argmax(min_d))
        selected.append(i)
        min_d = torch.minimum(min_d, ((Z - Z[i]) ** 2).sum(1))
    return torch.tensor(selected, device=X.device)


# --------------------------------------------------------------------------
# PatchCore
# --------------------------------------------------------------------------
class PatchCore:
    def __init__(self, device=None, coreset_ratio=0.1, target_dim=1024, pretrained=True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.coreset_ratio = coreset_ratio
        self.target_dim = target_dim
        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.wide_resnet50_2(weights=weights).to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.memory = None  # (M, target_dim)

    # ---- feature extraction ------------------------------------------------
    @torch.no_grad()
    def embed(self, x):
        """(B,3,H,W) -> (B,h,w,D) patch embeddings (layer2 + layer3, locally aggregated)."""
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        l2 = n.layer2(n.layer1(x))   # stride 8  -> 28x28 for 224 input, 512 ch
        l3 = n.layer3(l2)            # stride 16 -> 14x14,              1024 ch
        # local neighbourhood aggregation (3x3 average pooling)
        l2 = F.avg_pool2d(l2, 3, stride=1, padding=1)
        l3 = F.avg_pool2d(l3, 3, stride=1, padding=1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], dim=1)               # (B,1536,h,w)
        B, C, h, w = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, C)  # one row per patch
        f = F.adaptive_avg_pool1d(f, self.target_dim).squeeze(1)  # reduce dim to 1024
        return f.reshape(B, h, w, self.target_dim)

    # ---- training: build the memory bank -----------------------------------
    @torch.no_grad()
    def fit(self, loader):
        feats = []
        for img, _, _ in loader:
            f = self.embed(img.to(self.device))
            feats.append(f.reshape(-1, f.shape[-1]))
        X = torch.cat(feats)
        n_keep = max(1, int(len(X) * self.coreset_ratio))
        print(f"patches: {len(X):,} -> keeping {n_keep:,} (coreset {self.coreset_ratio:.0%})")
        idx = greedy_coreset(X, n_keep)
        self.memory = X[idx].contiguous()

    # ---- inference ---------------------------------------------------------
    @torch.no_grad()
    def predict(self, x):
        """x: (B,3,H,W). Returns anomaly maps (B,H,W) and image scores (B,) on CPU."""
        f = self.embed(x.to(self.device))
        B, h, w, D = f.shape
        q = f.reshape(-1, D)
        dists = []
        for i in range(0, len(q), 4096):  # chunk to save memory
            dists.append(torch.cdist(q[i:i + 4096], self.memory).min(dim=1).values)
        d = torch.cat(dists).reshape(B, 1, h, w)
        d = F.interpolate(d, size=x.shape[-2:], mode="bilinear", align_corners=False)
        d = TF.gaussian_blur(d, kernel_size=33, sigma=4.0).squeeze(1)
        return d.cpu(), d.flatten(1).max(dim=1).values.cpu()

    # ---- save / load -------------------------------------------------------
    def save(self, path, meta):
        torch.save({"memory": self.memory.half().cpu(), **meta}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location="cpu")
        self.memory = ckpt.pop("memory").float().to(self.device)
        return ckpt  # threshold, vmin, vmax


# --------------------------------------------------------------------------
# Evaluation + visualisation
# --------------------------------------------------------------------------
def evaluate(pc, ds, batch_size=16):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
    maps, scores, labels, masks, imgs = [], [], [], [], []
    for img, mask, label in loader:
        m, s = pc.predict(img)
        maps.append(m); scores.append(s); labels.append(label)
        masks.append(mask.squeeze(1)); imgs.append(img)
    maps = torch.cat(maps).numpy()
    scores = torch.cat(scores).numpy()
    labels = torch.cat(labels).numpy()
    masks = torch.cat(masks).numpy().astype(np.uint8)
    imgs = torch.cat(imgs)

    image_auroc = roc_auc_score(labels, scores)
    pixel_auroc = roc_auc_score(masks.flatten(), maps.flatten())

    # operating threshold for the demo (Youden's J). Note: tuned on the test set.
    fpr, tpr, thr = roc_curve(labels, scores)
    threshold = float(thr[np.argmax(tpr - fpr)])
    return dict(image_auroc=image_auroc, pixel_auroc=pixel_auroc, threshold=threshold,
                maps=maps, scores=scores, labels=labels, masks=masks, imgs=imgs)


def overlay(img_uint8, amap, vmin, vmax, alpha=0.5):
    """Blend a jet heatmap on top of an (H,W,3) uint8 image."""
    a = np.clip((amap - vmin) / (vmax - vmin + 1e-8), 0, 1)
    heat = (cm.jet(a)[..., :3] * 255).astype(np.uint8)
    return ((1 - alpha) * img_uint8 + alpha * heat).astype(np.uint8)


def save_visuals(res, vmin, vmax, out_path, n=6):
    idx = np.where(res["labels"] == 1)[0][:n]
    fig, axes = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9))
    axes = np.atleast_2d(axes).reshape(3, -1)
    for col, i in enumerate(idx):
        img = denormalize(res["imgs"][i])
        axes[0, col].imshow(img)
        axes[1, col].imshow(res["masks"][i], cmap="gray")
        axes[2, col].imshow(overlay(img, res["maps"][i], vmin, vmax))
        axes[2, col].set_xlabel(f"score {res['scores'][i]:.2f}")
        for r in range(3):
            axes[r, col].set_xticks([]); axes[r, col].set_yticks([])
    axes[0, 0].set_ylabel("image"); axes[1, 0].set_ylabel("ground truth"); axes[2, 0].set_ylabel("PatchCore")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing the category folders")
    ap.add_argument("--category", required=True)
    ap.add_argument("--out", default=None, help="checkpoint path (default: <category>.pt)")
    ap.add_argument("--coreset", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    out = args.out or f"{args.category}.pt"

    pc = PatchCore(coreset_ratio=args.coreset)
    train = MVTecDataset(args.root, args.category, "train")
    test = MVTecDataset(args.root, args.category, "test")
    print(f"{args.category}: {len(train)} train images, {len(test)} test images, device={pc.device}")

    pc.fit(DataLoader(train, batch_size=args.batch, shuffle=False, num_workers=2))
    res = evaluate(pc, test, args.batch)
    print(f"image AUROC: {res['image_auroc']:.4f}   pixel AUROC: {res['pixel_auroc']:.4f}")

    vmin = float(res["maps"].min())
    vmax = float(np.percentile(res["maps"], 99.9))
    pc.save(out, {"threshold": res["threshold"], "vmin": vmin, "vmax": vmax})
    save_visuals(res, vmin, vmax, f"{args.category}_results.png")
    print(f"saved {out} and {args.category}_results.png")


if __name__ == "__main__":
    main()
