import argparse
import math
import time
from typing import Union, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchtext.datasets import AG_NEWS
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import pandas as pd
import pickle
import  os
import bisect
from torch.autograd import Function

mode = 'train'  # 'train' or 'test'
method = 'none'  # 'none', 'single', 'half', 'nnlut', 'log', 'norm'
class RoundSTE(Function):
    @staticmethod
    def forward(ctx, input):
        # perform rounding in float32 for robustness (float16 may not support round on CPU)
        ctx.orig_dtype = input.dtype
        input32 = input.to(torch.float32)
        rounded32 = torch.round(input32)
        # return in original dtype so downstream keeps same dtype semantics
        return rounded32.to(ctx.orig_dtype)

    @staticmethod
    def backward(ctx, grad_output):
        # Straight-through: pass gradient unchanged (in original dtype)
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
        # Straight-through: pass gradient unchanged
        return grad_output.to(ctx.orig_dtype), None, None
def float_to_fixed_old(value: Union[float, torch.Tensor], msb: int, lsb: int, is_signed: bool, tie_to_even: bool = True) -> \
Tuple[Union[int, torch.Tensor], Union[float, torch.Tensor]]:
    """
    Quantize a float or torch tensor to fixed-point with format sfix(msb, lsb) (or ufix if is_signed=False).
    Returns (int_repr, quantized_float_value).

    int_repr is the signed integer (or tensor of integers) that represents the fixed-point (two's complement for signed).
    quantized_float_value = int_repr * (2**lsb)
    Rounding: nearest; tie-to-even if tie_to_even True.
    """
    # Handle torch tensor case
    if isinstance(value, torch.Tensor):
        step = 2.0 ** lsb
        # scaled value that will be rounded to integer
        scaled = value / step

        if tie_to_even:
            # torch.round uses tie-to-even rounding
            # Convert to float32 if needed for operations not supported on half precision
            if scaled.dtype == torch.float16:
                rounded = torch.round(scaled.float()).long()
            else:
                rounded = torch.round(scaled).long()
        else:
            # round half away from zero
            if scaled.dtype == torch.float16:
                scaled_float = scaled.float()
                rounded = torch.where(scaled_float >= 0,
                                      torch.floor(scaled_float + 0.5).long(),
                                      torch.ceil(scaled_float - 0.5).long())
            else:
                rounded = torch.where(scaled >= 0,
                                      torch.floor(scaled + 0.5).long(),
                                      torch.ceil(scaled - 0.5).long())

        # compute representable range
        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1

        # saturate
        rounded = torch.clamp(rounded, min_int, max_int)

        quantized_float = rounded.float() * step
        return rounded, quantized_float

    # Original float case - unchanged logic
    else:
        step = 2.0 ** lsb
        # scaled value that will be rounded to integer
        scaled = value / step

        if tie_to_even:
            # numpy's rounding is tie-to-even for float64
            rounded = int(np.round(scaled))
        else:
            # round half away from zero
            rounded = int(np.floor(scaled + 0.5)) if scaled >= 0 else int(np.ceil(scaled - 0.5))

        # compute representable range
        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1

        # saturate
        if rounded < min_int:
            rounded = min_int
        if rounded > max_int:
            rounded = max_int

        quantized_float = rounded * step
        return rounded, quantized_float

def parse_binary_to_float(binary_str: str, is_signed: bool, msb: int, lsb: int) -> float:
    """
    Convert binary string to floating point value based on fixed-point format

    Args:
        binary_str: Binary representation as string
        is_signed: Whether the number is signed
        msb: Most significant bit position
        lsb: Least significant bit position

    Returns:
        Floating point value
    """
    if not binary_str or len(binary_str) == 0:
        return 0.0

    # Convert binary string to integer
    int_val = int(binary_str, 2)
    total_bits = msb - lsb + 1

    if is_signed and len(binary_str) == total_bits:
        # Handle two's complement for signed numbers
        if int_val >= (1 << (total_bits - 1)):
            int_val = int_val - (1 << total_bits)

    # Scale by 2^lsb to get the actual value
    return int_val * (2.0 ** lsb)



def float_to_fixed(value: Union[float, torch.Tensor],
                   msb: int,
                   lsb: int,
                   is_signed: bool,
                   tie_to_even: bool = True,
                   ste: bool = True) -> Tuple[Union[int, torch.Tensor], Union[float, torch.Tensor]]:
    """
    Autograd-compatible quantization to fixed-point.

    For tensor inputs:
      - returns (int_repr (detached long tensor), quantized_float (tensor, requires_grad=True))
      - quantized_float is computed using STE for round/clamp so gradients flow.

    For Python floats: behavior unchanged (returns python int and float).
    """

    # handle PyTorch tensor case (autograd-compatible)
    if isinstance(value, torch.Tensor):
        device = value.device
        orig_dtype = value.dtype
        step = 2.0 ** lsb

        # scaled value that will be rounded to integer
        scaled = value / step

        # rounding (use STE wrapper)
        if tie_to_even:
            if ste:
                rounded = RoundSTE.apply(scaled)
            else:
                # hard rounding (non-differentiable)
                rounded = torch.round(scaled)
        else:
            # tie-away-from-zero fallback (keep same dtype handling)
            # implement as sign * round(abs(x)) to emulate away-from-zero rounding
            scaled32 = scaled.to(torch.float32)
            abs_scaled = torch.abs(scaled32)
            rounded32 = torch.where(scaled32 >= 0,
                                    torch.floor(abs_scaled + 0.5),
                                    -torch.floor(abs_scaled + 0.5))
            rounded = rounded32.to(orig_dtype) if not ste else RoundSTE.apply(scaled)

        # compute representable integer range
        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1

        # clamp (use STE clamp to avoid zeroing gradients at saturation if desired)
        if ste:
            clamped = ClampSTE.apply(rounded, min_int, max_int)
        else:
            # hard clamp (still autograd-compatible but zeroes grads where clipped)
            clamped = torch.clamp(rounded, min_int, max_int)

        # quantized float value (keep dtype consistent with original)
        # compute in float32 for numerical stability, then cast back to original dtype
        quantized_float = (clamped.to(torch.float32) * float(step)).to(orig_dtype)

        # int representation: detach to avoid influencing autograd; safe to cast to long on CPU/GPU
        int_repr = clamped.detach().to(torch.long)

        return int_repr, quantized_float

    # handle Python float (original behaviour)
    else:
        step = 2.0 ** lsb
        scaled = value / step

        if tie_to_even:
            # numpy's rounding is tie-to-even for float64
            rounded = int(np.round(scaled))
        else:
            rounded = int(np.floor(scaled + 0.5)) if scaled >= 0 else int(np.ceil(scaled - 0.5))

        # compute representable range
        total_bits = msb - lsb + 1
        if is_signed:
            min_int = - (1 << (total_bits - 1))
            max_int = (1 << (total_bits - 1)) - 1
        else:
            min_int = 0
            max_int = (1 << total_bits) - 1

        # saturate
        if rounded < min_int:
            rounded = min_int
        if rounded > max_int:
            rounded = max_int

        quantized_float = rounded * step
        return rounded, quantized_float

def parse_binary_to_nfloat(binary_str: str, wE: int, wF: int) -> float:
    """
    Convert binary string to floating point value based on Nfloat format

    Format: |2 extra bits | 1 sign bit | wE biased exponent bits | wF fractional bits|

    Extra bits meaning:
    - 00: Zero (±0 according to sign bit)
    - 01: Normal number
    - 10: Infinity (±∞ according to sign bit)
    - 11: NaN (Not a Number)

    Args:
        binary_str: Binary representation as string
        wE: Width of exponent field in bits
        wF: Width of fractional field in bits

    Returns:
        Floating point value
    """
    import math

    if not binary_str or len(binary_str) == 0:
        return 0.0

    # Expected total length: 2 (extra) + 1 (sign) + wE (exponent) + wF (fractional)
    expected_length = 2 + 1 + wE + wF

    # Pad with leading zeros if necessary
    if len(binary_str) < expected_length:
        binary_str = binary_str.zfill(expected_length)
    elif len(binary_str) > expected_length:
        # Take the rightmost bits if string is too long
        binary_str = binary_str[-expected_length:]

    # Extract bit fields
    extra_bits = binary_str[0:2]
    sign_bit = int(binary_str[2])
    exponent_bits = binary_str[3:3 + wE]
    fractional_bits = binary_str[3 + wE:3 + wE + wF]

    # Convert to integers
    exponent_val = int(exponent_bits, 2) if exponent_bits else 0
    fractional_val = int(fractional_bits, 2) if fractional_bits else 0

    # Determine sign
    sign = -1 if sign_bit == 1 else 1

    # Process based on extra bits
    if extra_bits == "00":
        # Zero
        return 0.0 if sign == 1 else -0.0

    elif extra_bits == "01":
        # Normal number
        # Bias for exponent (typically 2^(wE-1) - 1)
        bias = (1 << (wE - 1)) - 1

        # Check for special exponent values
        if exponent_val == 0:
            # Subnormal number (exponent is 1-bias, no implicit leading 1)
            actual_exponent = 1 - bias
            mantissa = fractional_val / (1 << wF)
        else:
            # Normal number (implicit leading 1)
            actual_exponent = exponent_val - bias
            mantissa = 1.0 + fractional_val / (1 << wF)

        # Calculate final value: sign × mantissa × 2^exponent
        result = sign * mantissa * (2.0 ** actual_exponent)
        return result

    elif extra_bits == "10":
        # Infinity
        return float('inf') if sign == 1 else float('-inf')

    elif extra_bits == "11":
        # NaN
        return float('nan')

    else:
        # This shouldn't happen with 2-bit extra field
        return float('nan')
def load_lookup_table(csv_path: str):
    """
    Loads breakpoints, slopes, and intercepts from a CSV with columns:
      'breakpoint', 'slope', 'intercept'.
    Returns three 1-D torch.Tensors, all of the same length.
    """
    df = pd.read_csv(csv_path)
    # Ensure sorted by breakpoint
    df = df.sort_values('breakpoints').reset_index(drop=True)

    bp = torch.tensor(df['breakpoints'].values, dtype=torch.float32)
    m  = torch.tensor(df['slopes'].values,      dtype=torch.float32)
    b  = torch.tensor(df['intercepts'].values,  dtype=torch.float32)
    return bp, m, b

class NNLUT(nn.Module):
    """
    Neural Network Look-Up Table (NN-LUT) implementation.
    A one-hidden-layer ReLU network that can be converted to LUT.
    """

    def __init__(self, num_neurons: int = 15):
        super(NNLUT, self).__init__()
        self.num_neurons = num_neurons

        # First layer: linear transformation with ReLU activation
        self.hidden = nn.Linear(1, num_neurons, bias=True)

        # Second layer: linear combination of hidden neurons
        self.output = nn.Linear(num_neurons, 1, bias=False)

        # ReLU activation
        self.relu = nn.ReLU()

    def forward(self, x):
        # Pass through hidden layer with ReLU activation
        hidden_out = self.relu(self.hidden(x))
        # Pass through output layer
        output = self.output(hidden_out)
        return output


class LUT():
    def __init__(self, filename: str):
        self.breakpoints, self.slopes, self.intercepts = load_lookup_table(filename)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Piecewise‐linear approximation using the loaded LUT.
        """
        # Flatten for indexing, remember original shape
        # Figure out where x lives
        device = x.device

        # Move lookup tables to x’s device (no-op if already there)
        bp = self.breakpoints.to(device)
        m = self.slopes.to(device)
        b = self.intercepts.to(device)

        # Flatten for indexing, remember original shape
        orig_shape = x.shape
        x_flat = x.flatten()

        # Find interval indices
        idx = torch.searchsorted(bp, x_flat, right=True)
        idx = torch.clamp(idx, min=1, max=bp.numel() - 1)

        # Gather and compute
        y_flat = m[idx] * x_flat + b[idx]

        return y_flat.view(orig_shape)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# Load once at import / startup

exp_LUT = LUT('exp_table.csv')
log_LUT = LUT('div_table.csv')

nnlut = NNLUT(num_neurons=100).to(device)  # Initialize NN-LUT with 15 neurons
nnlut.load_state_dict(torch.load('nn_lut_model.pth'))  # Load pre-trained weights

# Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

def approximate_exp(x: torch.Tensor) -> torch.Tensor:
    """
    Piecewise‐linear approximation of e^x, now handling arbitrary device.
    """
    # Figure out where x lives
    device = x.device

    # Move lookup tables to x’s device (no-op if already there)
    bp = exp_LUT.breakpoints.to(device)
    m  = exp_LUT.slopes     .to(device)
    b  = exp_LUT.intercepts .to(device)

    # Flatten for indexing, remember original shape
    orig_shape = x.shape
    x_flat = x.flatten()

    # Find interval indices
    idx = torch.searchsorted(bp, x_flat, right=True)
    idx = torch.clamp(idx, min=1, max=bp.numel() - 1)

    # Gather and compute
    y_flat = m[idx] * x_flat + b[idx]

    return y_flat.view(orig_shape)

def nnlut_softmax_old(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = x.amax(dim=dim, keepdim=True)
    sub = float_to_fixed(x - x_max, msb=5,lsb=-11,is_signed=True)[1]
    exp_x = float_to_fixed(exp_LUT.forward(sub),msb=0,lsb=-11,is_signed=True)[1]#approximate_exp(x)  # Subtract max for numerical stability
    sum_e = float_to_fixed(exp_x.sum(dim=dim, keepdim=True),msb=4,lsb=-11,is_signed=True)[1]
    float_exp_x = exp_x.to(torch.float16)
    float_sum_e = sum_e.to(torch.float16)
    div_result = (float_exp_x / float_sum_e).to(torch.float16)
    return float_to_fixed(div_result,msb=0,lsb=-15,is_signed=True)[1]   # Stable softmax implementation

def nnlut_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Differentiable version using LUT-based exp approximation."""
    x_max = x.amax(dim=dim, keepdim=True)
    sub = x - x_max

    # Use differentiable LUT forward (no float_to_fixed)
    exp_x = exp_LUT.forward(sub)  # torch ops only
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    probs = exp_x / (sum_e + 1e-9)  # avoid div-by-zero
    return probs



def high_prec_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = x.amax(dim=dim, keepdim=True).to(torch.float32)
    sub = (x - x_max).to(torch.float32)
    exp_x = torch.exp(sub)  # Subtract max for numerical stability
    sum_e = exp_x.sum(dim=dim, keepdim=True).to(torch.float32)
    return (exp_x / sum_e).to(torch.float32)  # Stable softmax implementation

def half_prec_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = x.amax(dim=dim, keepdim=True).to(torch.float16)
    sub = (x - x_max).to(torch.float32)
    exp_x = torch.exp(sub).to(torch.float16)  # Subtract max for numerical stability
    sum_e = exp_x.sum(dim=dim, keepdim=True).to(torch.float16)
    return (exp_x / sum_e).to(torch.float32)  # Stable softmax implementation

def log_softmax_old(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_max = x.amax(dim=dim, keepdim=True)
    sub = float_to_fixed(x - x_max, msb=5,lsb=-11,is_signed=True)[1]
    exp_x = float_to_fixed(exp_LUT.forward(sub),msb=0,lsb=-11,is_signed=True)[1]#approximate_exp(x)  # Subtract max for numerical stability
    sum_e = float_to_fixed(exp_x.sum(dim=dim, keepdim=True),msb=4,lsb=-11,is_signed=True)[1]
    log_sum = float_to_fixed(log_LUT.forward(sum_e),msb=2,lsb=-11,is_signed=True)[1]
    log_subtract = float_to_fixed(sub - log_sum,msb=5,lsb=-11,is_signed=True)[1]
    exp_final = float_to_fixed(exp_LUT.forward(log_subtract),msb=0,lsb=-15,is_signed=True)[1]
    return exp_final   # Stable softmax implementation

def log_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Differentiable log-softmax using LUT-based exp + log approximations."""
    x_max = x.amax(dim=dim, keepdim=True)
    sub = x - x_max

    exp_x = exp_LUT.forward(sub)
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    log_sum = log_LUT.forward(sum_e)
    log_probs = sub - log_sum
    probs = torch.exp(log_probs)
    return probs

def norm_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    x_norm =  torch.where(torch.isfinite(x), x, torch.zeros_like(x))
    x_max = x_norm.amax(dim=dim, keepdim=True)
    sub = x_norm - x_max
    sum_e = sub.sum(dim=dim, keepdim=True)
    return 1.0 - (sub / sum_e)   # Stable softmax implementation

# Custom Multi-Head Self-Attention and Feedforward
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, nhead, dropout=0.1):
        super().__init__()
        assert embed_dim % nhead == 0, "embed_dim must be divisible by nhead"
        self.d_k = embed_dim // nhead
        self.nhead = nhead
        self.q_linear = nn.Linear(embed_dim, embed_dim)
        self.k_linear = nn.Linear(embed_dim, embed_dim)
        self.v_linear = nn.Linear(embed_dim, embed_dim)
        self.out_linear = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # x: [seq_len, batch, embed_dim]
        # mask: [batch, seq_len]
        seq_len, batch_size, _ = x.size()
        # bring batch to first dim
        x = x.transpose(0, 1)  # [batch, seq_len, embed_dim]
        # linear projections
        q = self.q_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)  # [batch, nhead, seq_len, d_k]
        k = self.k_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.nhead, self.d_k).transpose(1, 2)

        # scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # [batch,nhead,seq_len,seq_len]
        if mask is not None:
            # mask: [batch,seq_len] -> [batch,1,1,seq_len]
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask, float('-inf'))
        #attn = custom_softmax(scores, dim=-1)
        if method == 'none':
            attn = scores.softmax(dim=-1)
        elif method == 'single':
            attn = high_prec_softmax(scores, dim=-1)
        elif method == 'half':
            attn = half_prec_softmax(scores, dim=-1)
        elif method == 'nnlut':
            attn = nnlut_softmax(scores, dim=-1)
        elif method == 'log':
            attn = log_softmax(scores, dim=-1)
        elif method == 'norm':
            attn = norm_softmax(scores, dim=-1)
        else:
            raise ValueError(f"Unknown method: {method}")

        #
        attn = self.dropout(attn)
        context = torch.matmul(attn, v)  # [batch,nhead,seq_len,d_k]

        # concat heads
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)  # [batch,seq_len,embed_dim]
        out = self.out_linear(context)  # [batch,seq_len,embed_dim]
        # return to original shape
        return out.transpose(0, 1)  # [seq_len,batch,embed_dim]

class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(embed_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(torch.relu(self.linear1(x))))

# Transformer Encoder Layer
class TransformerEncoderLayerCustom(nn.Module):
    def __init__(self, embed_dim, nhead, hidden_dim, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(embed_dim, nhead, dropout)
        self.feed_forward = FeedForward(embed_dim, hidden_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, src, src_mask=None):
        # src: [seq_len, batch, embed_dim], src_mask: [batch, seq_len]
        attn_out = self.self_attn(src, mask=src_mask)
        src = src + self.dropout1(attn_out)
        src = self.norm1(src)
        ff_out = self.feed_forward(src)
        src = src + self.dropout2(ff_out)
        return self.norm2(src)

# Transformer Model
class TransformerClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, nhead, hidden_dim, nlayers, nclasses, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_encoder = PositionalEncoding(embed_dim, dropout)
        self.layers = nn.ModuleList([
            TransformerEncoderLayerCustom(embed_dim, nhead, hidden_dim, dropout)
            for _ in range(nlayers)
        ])
        self.fc = nn.Linear(embed_dim, nclasses)
        self.embed_dim = embed_dim

    def forward(self, src, src_mask=None):
        # src: [batch, seq_len], src_mask: [batch, seq_len]
        emb = self.embedding(src) * math.sqrt(self.embed_dim)
       # assert torch.all(emb != torch.inf) and torch.all(emb != -torch.inf) and not torch.all(torch.isnan(emb))
        emb = self.pos_encoder(emb)
        #assert torch.all(emb != torch.inf) and torch.all(emb != -torch.inf) and not torch.all(torch.isnan(emb))
        x = emb.transpose(0, 1)  # [seq_len, batch, embed_dim]
        for layer in self.layers:
           # assert torch.all(x != torch.inf) and torch.all(x != -torch.inf) and not torch.all(torch.isnan(x))
            x = layer(x, src_mask)
        out = x.mean(dim=0)
        return self.fc(out)

# Data Preparation and Pipelines
tokenizer = get_tokenizer('basic_english')
def yield_tokens(data_iter):
    for _, text in data_iter:
        yield tokenizer(text)

train_iter = AG_NEWS(split='train')
vocab = build_vocab_from_iterator(yield_tokens(train_iter), specials=['<unk>'])
vocab.set_default_index(vocab['<unk>'])

text_pipeline = lambda x: vocab(tokenizer(x))
label_pipeline = lambda x: int(x) - 1

def collate_batch(batch):
    labels, texts = [], []
    for label, text in batch:
        labels.append(label_pipeline(label))
        tokens = torch.tensor(text_pipeline(text), dtype=torch.long)
        texts.append(tokens)
    labels = torch.tensor(labels, dtype=torch.long)
    padded = nn.utils.rnn.pad_sequence(texts, batch_first=True, padding_value=0)
    mask = (padded == 0)
    return padded, mask, labels

# Hyperparameters

vocab_size = len(vocab)
embed_dim = 128
nhead = 8
hidden_dim = 256
nlayers = 2
nclasses = 4
batch_size = 64
lr = 5e-4
epochs = 5

# DataLoaders
train_dataset = AG_NEWS(split='train')
test_dataset = AG_NEWS(split='test')
train_loader = DataLoader(list(train_dataset), batch_size=batch_size, shuffle=True, collate_fn=collate_batch)
test_loader = DataLoader(list(test_dataset), batch_size=batch_size, shuffle=False, collate_fn=collate_batch)

# Model, Loss, Optimizer
model = TransformerClassifier(vocab_size, embed_dim, nhead, hidden_dim, nlayers, nclasses).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=lr)
accuracy = [] # to store the loss history for later plotting

def apply_selected_softmax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Return probabilities from logits using the selected custom softmax (based on global `method`)."""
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
    # Ensure float tensor on same device, avoid exact zeros for logs
    probs = probs.to(torch.float32)
    return probs

# Training Loop
def train(model):
    model.train()
    total_loss = 0.
    start = time.time()
    for batch, (texts, mask, labels) in enumerate(train_loader):
        texts, mask, labels = texts.to(device), mask.to(device), labels.to(device)
        optimizer.zero_grad()
        assert torch.all(texts != torch.inf) and torch.all(texts != -torch.inf) and not torch.all(torch.isnan(texts))
        output = model(texts, src_mask=mask)
        logits = output  # keep name clear

        # Basic sanity checks
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            print(">>> Bad logits: contains NaN/Inf:",
                  "nan:", torch.isnan(logits).any().item(),
                  "inf:", torch.isinf(logits).any().item())
            # Save the offending batch for inspection
            print(logits)
            torch.save(
                {'texts': texts.cpu(), 'mask': mask.cpu(), 'labels': labels.cpu(), 'logits': logits.detach().cpu()},
                'bad_batch.pt')
            raise RuntimeError("Stopping due to NaN/Inf in logits")

        # If you're using a custom softmax, inspect its output:
        probs = apply_selected_softmax(logits, dim=-1)
        print("probs stats — min, max, sum, nan, inf:",
              probs.min().item(), probs.max().item(), probs.sum(dim=1).min().item(),
              probs.isnan().any().item(), probs.isinf().any().item())

        if probs.isnan().any() or probs.isinf().any():
            print(">>> NaN/Inf in probs, falling back to torch.log_softmax for this batch")
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)  # stable fallback
        else:
            # safe clamp to avoid log(0)
            probs = torch.clamp(probs, min=1e-12, max=1.0)
            log_probs = torch.log(probs)

        # label range check
        if labels.min().item() < 0 or labels.max().item() >= logits.size(1):
            print(">>> label out of range:", labels.min().item(), labels.max().item(), "num classes:", logits.size(1))
            torch.save({'labels': labels.cpu(), 'logits_shape': logits.shape}, 'bad_labels.pt')
            raise RuntimeError("Labels out of range")

        # compute loss via NLL on log_probs (numerically stable)
        loss = torch.nn.functional.nll_loss(log_probs, labels)
        if torch.isnan(loss) or torch.isinf(loss):
            print(">>> loss NaN/Inf even after fallback. Dumping batch for investigation.")
            torch.save(
                {'texts': texts.cpu(), 'mask': mask.cpu(), 'labels': labels.cpu(), 'logits': logits.detach().cpu(),
                 'probs': probs.detach().cpu(), 'log_probs': log_probs.detach().cpu()}, 'bad_batch_loss.pt')
            raise RuntimeError("loss became NaN/Inf")
        #print("probs.requires_grad:", probs.requires_grad)
        #print("logits.requires_grad:", output.requires_grad)
        #print("loss.requires_grad:", loss.requires_grad)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Gradient clipping
        optimizer.step()
        total_loss += loss.item()
        if batch % 100 == 0 and batch > 0:
            print(f"Batch {batch}, Loss: {total_loss/100:.4f}")
            total_loss = 0
    print(f"Epoch done in {time.time() - start:.2f}s")

    # Save model checkpoint#
    torch.save(model.state_dict(), 'transformer_classifier.pth')



# Evaluation
def evaluate(model,loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for texts, mask, labels in loader:
            texts, mask, labels = texts.to(device), mask.to(device), labels.to(device)
            output = model(texts, src_mask=mask)
            pred = output.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    return correct / total

# Run
def main():
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}")
        train(model)
        acc = evaluate(model,test_loader)
        accuracy.append(acc)
        print(f"Test Accuracy: {acc:.4f}")

    # Save the accuracy history

    losses_path = os.path.join("out", 'accuracy.pkl')
    with open(losses_path, 'wb') as f:
        pickle.dump(accuracy, f)
    print(f"Saved loss history ({len(accuracy)} entries) to {losses_path}")

def approximate_exp_test():
    model = TransformerClassifier(vocab_size, embed_dim, nhead, hidden_dim, nlayers, nclasses).to(device)
    model.load_state_dict(torch.load('transformer_classifier.pth'))
    acc = evaluate(model,test_loader)
    print(f"Test Accuracy after loading model: {acc:.4f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Analyze Softmax operator results')
    parser.add_argument('--mode', choices=['test','train'], help='test or train the model', required=True)
    parser.add_argument('--method', choices=['none','single','half','nnlut','log','norm'], help='which softmax method to use', required=True)
    args = parser.parse_args()

    mode = args.mode
    method = args.method
    if mode == 'train':
        main()
    else:
        approximate_exp_test()
