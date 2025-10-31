# train_nn_lut_test.py  (modified)
import math
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchtext.datasets import AG_NEWS
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import pandas as pd
import bisect
import numpy as np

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

# Load once at import / startup
breakpoints, slopes, intercepts = load_lookup_table('exp_table.csv')

# ---------- Softmax input tracking ----------

# If True, each call's full flattened input will be appended to a list.
# WARNING: this can use enormous memory for large models/datasets.
STORE_ALL_INPUTS = True

class SoftmaxStats:
    """
    Numerical stable running statistics for large streams of numbers.
    Tracks count, sum, sumsq (for variance), min, max.
    Works without NumPy.
    """
    def __init__(self, store_all=False):
        self.store_all = store_all
        self.reset()

    def reset(self):
        self.count = 0
        self.sum = 0.0
        self.sumsq = 0.0
        self.min = float('inf')
        self.max = float('-inf')
        if self.store_all:
            self.samples = []
        else:
            self.samples = None

    def add_tensor(self, t: torch.Tensor):
        if t.numel() == 0:
            return
        # Flatten and move to CPU for scalar ops
        arr = t.detach().reshape(-1).to('cpu')
        n = arr.numel()
        self.count += n
        s = torch.sum(arr).item()
        ss = torch.sum(arr * arr).item()
        self.sum += s
        self.sumsq += ss
        cur_min = torch.min(arr).item()
        cur_max = torch.max(arr).item()
        if cur_min < self.min:
            self.min = cur_min
        if cur_max > self.max:
            self.max = cur_max
        if self.store_all:
            self.samples.append(arr.clone())

    def summary(self):
        if self.count == 0:
            return {
                'count': 0,
                'min': None,
                'max': None,
                'mean': None,
                'std': None
            }
        mean = self.sum / self.count
        var = max(0.0, (self.sumsq / self.count) - (mean * mean))
        std = math.sqrt(var)
        return {
            'count': int(self.count),
            'min': self.min,
            'max': self.max,
            'mean': mean,
            'std': std
        }



# Create two global stats objects: one for training, one for eval/inference.
softmax_stats_train = SoftmaxStats(store_all=STORE_ALL_INPUTS)
softmax_stats_eval = SoftmaxStats(store_all=STORE_ALL_INPUTS)

# CURRENT_PHASE used by custom_softmax to decide where to log inputs.
# Values: None | 'train' | 'eval'
CURRENT_PHASE = None

def print_softmax_stats():
    train_s = softmax_stats_train.summary()
    eval_s = softmax_stats_eval.summary()
    print("Softmax inputs stats (training):", train_s)
    print("Softmax inputs stats (evaluation/inference):", eval_s)

# ---------- Positional Encoding, approx exp, softmax, model as before ----------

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
    bp = breakpoints.to(device)
    m  = slopes     .to(device)
    b  = intercepts .to(device)

    # Flatten for indexing, remember original shape
    orig_shape = x.shape
    x_flat = x.flatten()

    # Find interval indices
    idx = torch.searchsorted(bp, x_flat, right=True)
    idx = torch.clamp(idx, min=1, max=bp.numel() - 1)

    # Gather and compute
    y_flat = m[idx] * x_flat + b[idx]

    return y_flat.view(orig_shape)

def custom_softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Tracked softmax: collects statistics about 'x' (the input to softmax).
    Note: x is the raw scores (before exp / normalization).
    """
    global CURRENT_PHASE, softmax_stats_train, softmax_stats_eval

    # Record inputs for statistics
    try:
        if CURRENT_PHASE == 'train':
            if x is not None and not torch.isnan(x).any() and not torch.isinf(x).any():
                softmax_stats_train.add_tensor(x)
        elif CURRENT_PHASE == 'eval':
            if x is not None and not torch.isnan(x).any() and not torch.isinf(x).any():
                softmax_stats_eval.add_tensor(x)
        else:
            # If phase not set, we still record into eval by default to not lose info
            if x is not None and not torch.isnan(x).any() and not torch.isinf(x).any():
                softmax_stats_eval.add_tensor(x)
    except Exception as e:
        # Do not break forward pass for stats collection; just print once if something unexpected happens.
        print("Warning: softmax stats collection failed:", e)

    x_max = x.amax(dim=dim, keepdim=True)
    exp_x = approximate_exp(torch.clamp(x - x_max, min=-50, max=50))  # Subtract max for numerical stability
    sum_e = exp_x.sum(dim=dim, keepdim=True)
    return exp_x / sum_e   # Stable softmax implementation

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
        attn = custom_softmax(scores, dim=-1)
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
        emb = self.pos_encoder(emb)
        x = emb.transpose(0, 1)  # [seq_len, batch, embed_dim]
        for layer in self.layers:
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
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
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


# Training Loop
def train(model):
    global CURRENT_PHASE, softmax_stats_train
    model.train()
    CURRENT_PHASE = 'train'
    total_loss = 0.
    start = time.time()
    for batch, (texts, mask, labels) in enumerate(train_loader):
        texts, mask, labels = texts.to(device), mask.to(device), labels.to(device)
        optimizer.zero_grad()
        output = model(texts, src_mask=mask)
        loss = criterion(output, labels)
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

    # Print and reset training softmax stats
    print("=== Softmax inputs stats after training epoch ===")
    print_softmax_stats()
    softmax_stats_train.reset()
    # Keep eval stats across epochs unless you want to reset them too.


# Evaluation
def evaluate(model, loader):
    global CURRENT_PHASE
    model.eval()
    CURRENT_PHASE = 'eval'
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
        acc = evaluate(model, test_loader)
        print(f"Test Accuracy: {acc:.4f}")
        # Print eval stats after evaluation
        print("=== Softmax inputs stats after evaluation ===")
        print_softmax_stats()
        softmax_stats_eval.reset()

def approximate_exp_test():
    # Load the saved model and run evaluation (inference) stats collection
    model = TransformerClassifier(vocab_size, embed_dim, nhead, hidden_dim, nlayers, nclasses).to(device)
    model.load_state_dict(torch.load('transformer_classifier.pth'))
    acc = evaluate(model, test_loader)
    print(f"Test Accuracy after loading model: {acc:.4f}")
    print("=== Softmax inputs stats after approximate_exp_test (inference) ===")
    print_softmax_stats()
    # Reset if desired:
    # softmax_stats_eval.reset()

if __name__ == '__main__':
    approximate_exp_test()
    #main()
