"""Modul 3 - Latih CNN ringan 11 kelas (0-9 dan tanda negatif). Jalankan: python train.py
Perlu: torch, torchvision, onnx (lihat requirements-train.txt). CPU cukup, sekitar beberapa menit.
Keluaran: cnn.onnx (dipakai app.py) dan cnn.pt.

PENTING - ini baseline hari-H, BUKAN protokol proposal:
 - data = MNIST + tanda minus SINTETIS; belum ada data tulisan siswa;
 - validasi = potongan acak dari data latih, belum per penulis (70/15/15);
 - akurasi yang tercetak di sini TIDAK boleh dilaporkan sebagai akurasi pada penulis uji.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from vision import ke_28x28   # praproses yang sama dengan inferensi

MAKS_EPOCH, SABAR, BATCH = 20, 3, 128


class CNN(nn.Module):
    """Conv3x3(32)-ReLU-MaxPool, Conv3x3(64)-ReLU-MaxPool, Dropout, Dense128, 11 kelas (softmax di luar)."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 11))

    def forward(self, x):
        return self.f(x)


def minus_sintetis(rng):
    """Minus digambar di kanvas 150x150 px (ukuran kotak asli), lalu dilewatkan ke praproses
    YANG SAMA dengan saat inferensi (vision.ke_28x28) agar bentuknya konsisten."""
    k = np.zeros((150, 150), np.uint8)
    L, tebal = rng.uniform(40, 100), int(rng.integers(5, 13))
    ang = math.radians(rng.uniform(-15, 15))
    cx, cy = 75 + rng.uniform(-8, 8), 75 + rng.uniform(-8, 8)
    dx, dy = L / 2 * math.cos(ang), L / 2 * math.sin(ang)
    lengkung = rng.uniform(-8, 8)
    pts = np.array([[cx - dx, cy - dy], [cx, cy + lengkung], [cx + dx, cy + dy]]).round().astype(np.int32)
    cv2.polylines(k, [pts], False, 255, tebal, cv2.LINE_AA)
    k = cv2.GaussianBlur(k, (5, 5), 0)
    return ke_28x28(((k > 128) * 255).astype(np.uint8))


def augmentasi(x):
    """Rotasi +-10 derajat, skala +-10%, geser kecil, ketebalan goresan, derau."""
    B = x.size(0)
    ang = (torch.rand(B) - 0.5) * 2 * math.radians(10)
    sk = 1 + (torch.rand(B) - 0.5) * 0.2
    tx, ty = (torch.rand(B) - 0.5) * 0.2, (torch.rand(B) - 0.5) * 0.2
    c, s = torch.cos(ang) / sk, torch.sin(ang) / sk
    theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)   # (B, 2, 3)
    x = F.grid_sample(x, F.affine_grid(theta, x.size(), align_corners=False), align_corners=False)
    tebal = (torch.rand(B, 1, 1, 1) < 0.3).float()
    x = tebal * F.max_pool2d(x, 3, 1, 1) + (1 - tebal) * x
    derau = (torch.rand(B, 1, 1, 1) < 0.3).float()
    return (x + derau * 0.05 * torch.randn_like(x)).clamp(0, 1)


def ke_tensor(arr):
    return torch.from_numpy(arr).float().div(255).unsqueeze(1)


@torch.no_grad()
def akurasi(model, X, y):
    model.eval()
    benar = sum((model(X[i:i + 1000]).argmax(1) == y[i:i + 1000]).sum().item() for i in range(0, len(X), 1000))
    return benar / len(X)


def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tr = datasets.MNIST("data", train=True, download=True)
    te = datasets.MNIST("data", train=False, download=True)
    mtr = np.stack([minus_sintetis(rng) for _ in range(6000)])
    mte = np.stack([minus_sintetis(rng) for _ in range(1000)])
    X = np.concatenate([tr.data.numpy(), mtr])
    y = np.concatenate([tr.targets.numpy(), np.full(len(mtr), 10)])
    Xuji = np.concatenate([te.data.numpy(), mte])
    yuji = np.concatenate([te.targets.numpy(), np.full(len(mte), 10)])

    perm = rng.permutation(len(X))
    nval = len(X) // 10
    Xv, yv = ke_tensor(X[perm[:nval]]), torch.from_numpy(y[perm[:nval]]).long()
    Xt, yt = ke_tensor(X[perm[nval:]]), torch.from_numpy(y[perm[nval:]]).long()
    Xu, yu = ke_tensor(Xuji), torch.from_numpy(yuji).long()

    model = CNN()
    print("parameter:", sum(p.numel() for p in model.parameters()))     # target proposal: sekitar 0,42 juta
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    terbaik, state, sabar = 0.0, None, 0
    for ep in range(MAKS_EPOCH):
        model.train()
        urut = torch.randperm(len(Xt))
        for i in range(0, len(Xt), BATCH):
            idx = urut[i:i + BATCH]
            opt.zero_grad()
            F.cross_entropy(model(augmentasi(Xt[idx])), yt[idx]).backward()
            opt.step()
        acc = akurasi(model, Xv, yv)
        print(f"epoch {ep + 1}: akurasi validasi {acc:.4f}")
        if acc > terbaik:
            terbaik, sabar = acc, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            sabar += 1
            if sabar >= SABAR:
                break

    model.load_state_dict(state)
    model.eval()
    print(f"akurasi uji MNIST+minus sintetis: {akurasi(model, Xu, yu):.4f}  (BUKAN akurasi pada tulisan siswa)")
    torch.save(model.state_dict(), "cnn.pt")
    kw = dict(input_names=["x"], output_names=["logit"], opset_version=17,
              dynamic_axes={"x": {0: "batch"}, "logit": {0: "batch"}})
    dummy = torch.zeros(1, 1, 28, 28)
    try:
        torch.onnx.export(model, dummy, "cnn.onnx", dynamo=False, **kw)
    except TypeError:                     # torch lama tidak punya argumen dynamo
        torch.onnx.export(model, dummy, "cnn.onnx", **kw)
    print("tersimpan: cnn.onnx, cnn.pt")


if __name__ == "__main__":
    main()
