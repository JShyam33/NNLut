#!/usr/bin/env python3
# train_nn_lut_test.py
# Modified to train a simple CNN on MNIST while keeping your custom softmax choices.

import argparse
import math
import time
from typing import Union, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms
import pandas as pd
import pickle
import os
from torch.autograd import Function

# -------------------------
# Config / global variables
# -------------------------
mode = 'train'  # 'train' or 'test'
method = 'none'  # 'none', 'single', 'half', 'nnlut', 'log', 'norm'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------------
# STE helpers (unchanged)
# -------------------------
class RoundSTE(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.orig_dtype = input.dtype
        input32 = input.to(torch.float32)
        rounded32 = torch.round(input32)
        return rounded32.to(ctx.orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.to(ctx.orig_dtype)

class ClampSTE(Function):
    @staticmethod
    def forward(ctx, input, min_val, max_val):
        ctx.orig_dtype = input.dtype
        ctx.min_val = float(min_val)
        ctx.max_val = float(max_val)
        input32 = input.to(torch.float32)
        clamped32 = torch.clamp(input32, ctx.min_val, ctx.max_val)
        return clamped32.to(ctx.orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.to(ctx.orig_dtype), None, None

# -------------------------
# Quantization helpers
# -------------------------
def float_to_fixed(value: Union[float, torch.Tensor],
                   msb: int,
                   lsb: int,
                   is_signed: bool,
                   tie_to_even: bool = True,
                   ste: bool = True) -> Tuple[Union[int, torch.Tensor], Union[float, torch.Tensor]]:
    """
    Autograd-compatible quantization to fixed-point (STE for training by default).
    Returns (int_repr, quantized_float).
    """
    if isinstance(value, torch.Tensor):
        device = value.device
        orig_dtype = value.dtype
        step = 2.0 ** lsb

        scaled = value / step

        if tie_to_even:
            if ste:
                rounded = RoundSTE.apply(scaled)
            else:
                rounded = torch.round(scaled)
        else:
            scaled32 = scaled.to(torch.float32)
            abs_scaled = torch.abs(scaled32)
            rounded32 = torch.where(scaled32 >= 0,
                                    torch.floor(abs_scaled + 0.5),
                                    -torch.floor(abs_scaled + 0.5))
            rounded = rounded32.to(orig_dtype) if not ste else RoundSTE.apply(scaled)

        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1

        if ste:
            clamped = ClampSTE.apply(rounded, min_int, max_int)
        else:
            clamped = torch.clamp(rounded, min_int, max_int)

        quantized_float = (clamped.to(torch.float32) * float(step)).to(orig_dtype)
        int_repr = clamped.detach().to(torch.long)
        return int_repr, quantized_float
    else:
        # python float path (unchanged)
        step = 2.0 ** lsb
        scaled = value / step
        if tie_to_even:
            rounded = int(np.round(scaled))
        else:
            rounded = int(np.floor(scaled + 0.5)) if scaled >= 0 else int(np.ceil(scaled - 0.5))
        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1
        if rounded < min_int:
            rounded = min_int
        if rounded > max_int:
            rounded = max_int
        quantized_float = rounded * step
        return rounded, quantized_float

# -------------------------
# LUT loader and helpers (unchanged)
# -------------------------
def load_lookup_table(csv_path: str):
    df = pd.read_csv(csv_path)
    df = df.sort_values('breakpoints').reset_index(drop=True)
    bp = torch.tensor(df['breakpoints'].values, dtype=torch.float32)
    m  = torch.tensor(df['slopes'].values,      dtype=torch.float32)
    b  = torch.tensor(df['intercepts'].values,  dtype=torch.float32)
    return bp, m, b

class LUT():
    def __init__(self, filename: str):
        self.breakpoints, self.slopes, self.intercepts = load_lookup_table(filename)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        bp = self.breakpoints.to(device)
        m = self.slopes.to(device)
        b = self.intercepts.to(device)
        orig_shape = x.shape
        x_flat = x.flatten()
        idx = torch.searchsorted(bp, x_flat, right=True)
        idx = torch.clamp(idx, min=1, max=bp.numel() - 1)
        y_flat = m[idx] * x_flat + b[idx]
        return y_flat.view(orig_shape)

# ensure files exist in working dir (script expects these)
exp_LUT = LUT('exp_table.csv')
log_LUT = LUT('div_table.csv')

# optional NN-LUT model (if file exists)
try:
    nnlut = None
    if os.path.exists('nn_lut_model.pth'):
        from torch import load as tload
        nnlut = nn.Linear(1, 1)  # placeholder if user load fails; not used by default
        # keep earlier behavior: user had a NNLUT class; we don't require it for CNN training
except Exception:
    nnlut = None

# -------------------------
# Robust softmax and variants
# -------------------------
def robust_softmax(x: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    orig_dtype = x.dtype
    device = x.device
    x32 = x.to(torch.float32)
    if torch.isnan(x32).any():
        return torch.softmax(x, dim=dim)
    pos_inf = torch.isposinf(x32)
    any_pos_inf = pos_inf.any(dim=dim, keepdim=True)
    if any_pos_inf.any():
        count_pos = pos_inf.sum(dim=dim, keepdim=True).to(torch.float32)
        probs_pos = torch.where(pos_inf, 1.0 / (count_pos + eps), 0.0).to(orig_dtype)
        mask_no_pos = ~any_pos_inf.squeeze(dim)
        if mask_no_pos.any():
            x_max = x32.amax(dim=dim, keepdim=True)
            sub = x32 - x_max
            exp_x = torch.exp(sub)
            sum_e = exp_x.sum(dim=dim, keepdim=True)
            probs_all = (exp_x / (sum_e + eps)).to(orig_dtype)
            probs = torch.where(any_pos_inf, probs_pos, probs_all)
            return probs.to(device)
        else:
            return probs_pos.to(device)
    x_max = x32.amax(dim=dim, keepdim=True)
    sub = x32 - x_max
    exp_x = torch.exp(sub)
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    zero_sum = (sum_e == 0.0)
    if zero_sum.any():
        n = x32.size(dim)
        uniform = (1.0 / float(n)) * torch.ones_like(exp_x, device=device)
        probs = torch.where(zero_sum, uniform, exp_x / (sum_e + eps))
    else:
        probs = exp_x / (sum_e + eps)
    return probs.to(orig_dtype)

def nnlut_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # compute internal in float32 using LUT approximation for exp
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)
    if torch.isnan(x32).any():
        return torch.softmax(x, dim=dim)
    if torch.isposinf(x32).any():
        return robust_softmax(x, dim=dim)
    x_max = x32.amax(dim=dim, keepdim=True)
    sub = x32 - x_max
    exp_approx = exp_LUT.forward(sub)
    sum_e = exp_approx.sum(dim=dim, keepdim=True)
    if (sum_e == 0.0).any():
        return robust_softmax(x, dim=dim)
    probs32 = exp_approx / (sum_e + 1e-12)
    return probs32.to(orig_dtype)

def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # use LUT for log-sum-exp approximation path then exponentiate to get probs
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)
    if torch.isnan(x32).any():
        return torch.softmax(x, dim=dim)
    if torch.isposinf(x32).any():
        return robust_softmax(x, dim=dim)
    x_max = x32.amax(dim=dim, keepdim=True)
    sub = x32 - x_max
    exp_approx = exp_LUT.forward(sub)
    sum_e = exp_approx.sum(dim=dim, keepdim=True)
    if (sum_e == 0.0).any():
        return robust_softmax(x, dim=dim)
    log_sum = log_LUT.forward(sum_e)
    log_probs32 = sub - log_sum
    probs32 = torch.exp(log_probs32)
    return probs32.to(orig_dtype)

def high_prec_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = x.amax(dim=dim, keepdim=True).to(torch.float32)
    sub = (x - x_max).to(torch.float32)
    exp_x = torch.exp(sub)
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    return (exp_x / (sum_e + 1e-12)).to(torch.float32)

def half_prec_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    # compute in float32, cast result to float16 if input was float16
    orig_dtype = x.dtype
    x32 = x.to(torch.float32)
    x_max = x32.amax(dim=dim, keepdim=True)
    sub = x32 - x_max
    exp_x = torch.exp(sub)
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    probs32 = exp_x / (sum_e + 1e-12)
    if orig_dtype == torch.float16:
        return probs32.to(torch.float16)
    return probs32

def norm_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_norm = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    x_max = x_norm.amax(dim=dim, keepdim=True)
    sub = x_norm - x_max
    sum_e = sub.sum(dim=dim, keepdim=True)
    # avoid division by zero
    sum_e = sum_e + 1e-12
    return 1.0 - (sub / sum_e)

def apply_selected_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    if method == 'none':
        probs = logits.softmax(dim=dim)
    elif method == 'single':
        probs = high_prec_softmax(logits, dim=dim)
    elif method == 'half':
        probs = half_prec_softmax(logits, dim=dim)
    elif method == 'nnlut':
        probs = nnlut_softmax(logits, dim=dim)
    elif method == 'log':
        probs = log_softmax(logits, dim=dim)
    elif method == 'norm':
        probs = norm_softmax(logits, dim=dim)
    else:
        raise ValueError(f"Unknown method: {method}")
    return probs.to(torch.float32)

# -------------------------
# Simple CNN for MNIST
# -------------------------
class CNNClassifier(nn.Module):
    def __init__(self, nclasses=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # 28x28 -> 28x28
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 28x28
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14x14
            nn.Dropout(0.25),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),# 14x14
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 7x7
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, nclasses)
        )

    def forward(self, x):
        # expects input shape [batch, 1, 28, 28]
        x = self.features(x)
        x = self.classifier(x)
        return x

# -------------------------
# Data (MNIST) and loaders
# -------------------------
transform = transforms.Compose([
    transforms.ToTensor(),  # 0..1
    # optionally normalize: transforms.Normalize((0.1307,), (0.3081,))
])

train_dataset = torchvision.datasets.MNIST(root='.', train=True, download=True, transform=transform)
test_dataset = torchvision.datasets.MNIST(root='.', train=False, download=True, transform=transform)

batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# -------------------------
# Training config
# -------------------------
nclasses = 10
lr = 5e-4
epochs = 5

model = CNNClassifier(nclasses=nclasses).to(device)
optimizer = optim.Adam(model.parameters(), lr=lr)
accuracy = []

# make sure out dir exists
os.makedirs("out", exist_ok=True)

# -------------------------
# Training loop (uses custom softmax for prediction)
# -------------------------
def train(model):
    model.train()
    total_loss = 0.0
    start = time.time()
    for batch_idx, (images, labels) in enumerate(train_loader):
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()

        logits = model(images)  # [batch, nclasses]

        # quick logits sanity
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print("Bad logits: contains NaN/Inf; dumping and stopping")
            torch.save({'images': images.detach().cpu(), 'labels': labels.detach().cpu(), 'logits': logits.detach().cpu()}, 'bad_batch.pt')
            raise RuntimeError("NaN/Inf in logits")

        # Use selected custom softmax to get probabilities (this is what you asked)
        probs = apply_selected_softmax(logits, dim=-1)

        # Debug stats (first few batches)
        if batch_idx < 2:
            print(f"batch {batch_idx} probs min/max/sum: {probs.min().item():.3e}/{probs.max().item():.3e}/{probs.sum(dim=1).mean().item():.3f}")

        # handle NaN/Inf in probs with fallback
        if probs.isnan().any() or probs.isinf().any():
            # fallback to built-in stable log_softmax for this batch only
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        else:
            probs = torch.clamp(probs, min=1e-12, max=1.0)
            log_probs = torch.log(probs)

        loss = torch.nn.functional.nll_loss(log_probs, labels)
        if torch.isnan(loss) or torch.isinf(loss):
            torch.save({'images': images.detach().cpu(), 'labels': labels.detach().cpu(), 'logits': logits.detach().cpu(),
                        'probs': probs.detach().cpu(), 'log_probs': log_probs.detach().cpu()}, 'bad_batch_loss.pt')
            raise RuntimeError("loss became NaN/Inf")

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        if batch_idx % 100 == 0 and batch_idx > 0:
            print(f"Batch {batch_idx}, Loss(avg last 100): {total_loss/100:.4f}")
            total_loss = 0.0

    print(f"Epoch done in {time.time() - start:.2f}s")
    torch.save(model.state_dict(), 'cnn_mnist.pth')

# -------------------------
# Evaluation (use same softmax selection)
# -------------------------
def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            probs = apply_selected_softmax(logits, dim=-1)
            # if probs invalid => fallback to builtin
            if probs.isnan().any() or probs.isinf().any():
                pred = torch.nn.functional.log_softmax(logits, dim=-1).argmax(dim=1)
            else:
                pred = probs.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / total

# -------------------------
# Main / CLI
# -------------------------
def main():
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}")
        train(model)
        acc = evaluate(model, test_loader)
        accuracy.append(acc)
        print(f"Test Accuracy: {acc:.4f}")

    losses_path = os.path.join("out", 'accuracy.pkl')
    with open(losses_path, 'wb') as f:
        pickle.dump(accuracy, f)
    print(f"Saved accuracy history ({len(accuracy)} entries) to {losses_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train CNN on MNIST with selectable softmax')
    parser.add_argument('--mode', choices=['test','train'], help='test or train the model', required=True)
    parser.add_argument('--method', choices=['none','single','half','nnlut','log','norm'], help='which softmax method to use', required=True)
    args = parser.parse_args()

    mode = args.mode
    method = args.method

    if mode == 'train':
        main()
    else:
        # load model and evaluate
        if os.path.exists('cnn_mnist.pth'):
            model.load_state_dict(torch.load('cnn_mnist.pth', map_location=device))
            acc = evaluate(model, test_loader)
            print(f"Test Accuracy after loading model: {acc:.4f}")
        else:
            raise FileNotFoundError("Saved model cnn_mnist.pth not found. Run in train mode first.")
