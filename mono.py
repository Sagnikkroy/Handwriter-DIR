"""
Stroke-based Handwriting Recognizer Starter
File: stroke_recognizer_starter.py

This single-file starter implements:
- stroke preprocessing (normalization, resampling, feature extraction)
- synthetic stroke dataset generator (so you can test without datasets)
- a Transformer-based sequence model with a CTC head
- training loop (small, demo-friendly)
- inference script that takes JSON stroke input

Requirements (pip):
torch torchvision torchaudio
numpy
python-Levenshtein (optional, for CER)

Run examples:
# train on synthetic data quickly (debug):
python stroke_recognizer_starter.py --mode train --epochs 3 --batch_size 16

# infer from a JSON file (see synth sample generator):
python stroke_recognizer_starter.py --mode infer --input sample_stroke.json

Notes:
- This is a starter; replace synthetic data with real stroke datasets (InkML, IAM online) for production.
- Model uses CTC; tokenizer is simple char-level (lowercase + space + punctuation).

"""

import argparse
import json
import math
import random
import os
import sys
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# Utilities: charset & tokenizer
# -----------------------------
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789 .,!?'""
# ensure space included
if ' ' not in CHARS:
    CHARS = ' ' + CHARS

# create mappings
IDX_TO_CHAR = ['<blank>'] + list(CHARS)
CHAR_TO_IDX = {c:i+1 for i,c in enumerate(CHARS)}  # 0 reserved for blank

VOCAB_SIZE = len(IDX_TO_CHAR)

# -----------------------------
# Stroke preprocessing helpers
# -----------------------------

def normalize_and_resample(strokes: List[List[Tuple[float,float,float]]],
                            target_points: int = 128) -> np.ndarray:
    """Convert list of strokes to a single sequence array of shape (N,4):
       [x_norm, y_norm, dt, pen_up]
       - normalize coordinates to [0,1]
       - resample across entire stroke sequence to target_points
    """
    # flatten points with pen up flag
    pts = []  # (x,y,t,pen_up)
    last_t = None
    for s in strokes:
        for i,pt in enumerate(s):
            x,y,t = pt
            pen_up = 0.0 if i>0 or len(pts)==0 else 0.0
            pts.append([x,y,t, 0.0])
        # mark pen lift after stroke
        if len(pts)>0:
            pts[-1][3] = 1.0

    if len(pts) < 2:
        # pad small sequences
        arr = np.zeros((target_points,4), dtype=np.float32)
        return arr

    arr = np.array(pts, dtype=np.float32)
    xs = arr[:,0]
    ys = arr[:,1]
    ts = arr[:,2]

    # normalize coordinates to 0..1
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    if maxx - minx < 1e-3:
        maxx = minx + 1e-3
    if maxy - miny < 1e-3:
        maxy = miny + 1e-3
    xs = (xs - minx) / (maxx - minx)
    ys = (ys - miny) / (maxy - miny)

    # dt as time differences (normalized)
    dts = np.diff(ts, prepend=ts[0])
    dts = dts / (dts.max() + 1e-8)

    full = np.stack([xs, ys, dts, arr[:,3]], axis=1)

    # resample to fixed length along cumulative distance
    cumdist = np.zeros(len(full), dtype=np.float32)
    for i in range(1, len(full)):
        dx = full[i,0] - full[i-1,0]
        dy = full[i,1] - full[i-1,1]
        cumdist[i] = cumdist[i-1] + math.hypot(dx, dy)
    total = cumdist[-1]
    if total == 0:
        # jitter tiny
        full = full + np.random.normal(scale=1e-3, size=full.shape)
        cumdist = np.cumsum(np.ones(len(full)))
        total = cumdist[-1]

    target_dist = np.linspace(0, total, num=target_points)
    resampled = np.zeros((target_points,4), dtype=np.float32)
    j = 0
    for i,td in enumerate(target_dist):
        while j+1 < len(cumdist) and cumdist[j+1] < td:
            j += 1
        if j+1 == len(cumdist):
            resampled[i] = full[-1]
        else:
            t0, t1 = cumdist[j], cumdist[j+1]
            if t1 - t0 <= 1e-8:
                resampled[i] = full[j]
            else:
                alpha = (td - t0) / (t1 - t0)
                resampled[i] = full[j] * (1-alpha) + full[j+1] * alpha
    return resampled

# -----------------------------
# Synthetic stroke generator
# -----------------------------

def simple_text_to_strokes(text: str, jitter: float = 0.02) -> List[List[Tuple[float,float,float]]]:
    """Create toy strokes for words by mapping characters to sinusoidal segments.
       This is ONLY for testing the pipeline.
    """
    strokes = []
    x = 0.0
    t = 0.0
    for ch in text.lower():
        if ch == ' ':
            x += 0.12
            t += 0.05
            continue
        # encode char as waveform
        amp = (ord(ch) % 10) / 20.0 + jitter * (random.random()-0.5)
        freq = (ord(ch) % 5) + 1
        length = 8 + (ord(ch) % 5)
        stroke = []
        for i in range(length):
            xx = x + i * 0.01
            yy = 0.5 + amp * math.sin(2*math.pi*freq*(i/length))
            stroke.append((xx + random.uniform(-jitter,jitter), yy + random.uniform(-jitter,jitter), t))
            t += 0.01
        strokes.append(stroke)
        x += 0.06
        t += 0.02
    return strokes

class SyntheticStrokeDataset(Dataset):
    def __init__(self, size=2000, seq_len=128, max_chars=12):
        self.size = size
        self.seq_len = seq_len
        self.max_chars = max_chars
        self.words = self._build_word_list()

    def _build_word_list(self):
        # small dictionary
        base = ["hello", "world", "test", "handwriting", "demo", "quick", "brown", "fox", "data", "ai"]
        # expand with random alphanum
        for _ in range(100):
            w = ''.join(random.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(random.randint(3,8)))
            base.append(w)
        return base

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        text = random.choice(self.words)
        strokes = simple_text_to_strokes(text)
        seq = normalize_and_resample(strokes, target_points=self.seq_len)
        # encode label to indices (CTC expects ints)
        label = [CHAR_TO_IDX.get(c, 1) for c in text.lower() if c in CHAR_TO_IDX]
        return torch.from_numpy(seq).float(), torch.tensor(label, dtype=torch.int32), text

# collate fn
def collate_batch(batch):
    seqs, labels, texts = zip(*batch)
    seqs = torch.stack(seqs, dim=0)  # (B, T, 4)
    label_lens = [len(l) for l in labels]
    labels_concat = torch.cat([l for l in labels]).int()
    return seqs, labels_concat, torch.tensor(label_lens, dtype=torch.int32), texts

# -----------------------------
# Model: Transformer encoder + linear CTC
# -----------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (seq_len, batch, d_model)
        seq_len = x.size(0)
        return x + self.pe[:seq_len, :].unsqueeze(1)

class StrokeRecognizer(nn.Module):
    def __init__(self, input_dim=4, d_model=128, nhead=8, num_layers=3, dim_feedforward=256, dropout=0.1, vocab_size=VOCAB_SIZE):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, vocab_size)  # logits for CTC (including blank index 0)

    def forward(self, x, src_key_padding_mask=None):
        # x: (B, T, input_dim)
        x = self.input_proj(x)
        x = x.permute(1,0,2)  # (T, B, D)
        x = self.pos_enc(x)
        out = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        logits = self.fc(out)  # (T, B, V)
        return logits

# -----------------------------
# Training & inference helpers
# -----------------------------

def greedy_ctc_decode(probs: torch.Tensor) -> str:
    # probs: (T, V) or (T, V) numpy
    seq = []
    prev = 0
    for t in range(probs.shape[0]):
        idx = int(probs[t].argmax())
        if idx != prev and idx != 0:
            seq.append(IDX_TO_CHAR[idx])
        prev = idx
    return ''.join(seq)

# beam search simple (small beam)
def ctc_beam_search(logits: torch.Tensor, beam_width=10) -> str:
    # logits: (T, V)
    # naive implementation: convert to probs and pick top beams by incremental expansion
    T, V = logits.shape
    logp = F.log_softmax(torch.from_numpy(logits) if isinstance(logits, np.ndarray) else logits, dim=-1).cpu().numpy()
    beams = [(tuple(), 0.0)]  # (sequence (ints), score)
    for t in range(T):
        new_beams = {}
        for seq, score in beams:
            for c in np.argsort(-logp[t])[:beam_width]:
                new_seq = seq + (int(c),)
                new_score = score + float(logp[t,c])
                # keep best per seq
                if new_seq not in new_beams or new_beams[new_seq] < new_score:
                    new_beams[new_seq] = new_score
        # keep top beam_width by score
        beams = sorted(new_beams.items(), key=lambda x: -x[1])[:beam_width]
        beams = [(b, s) for b,s in beams]
    # pick best and collapse
    best_seq = beams[0][0]
    out = []
    prev = 0
    for idx in best_seq:
        if idx != prev and idx != 0:
            out.append(IDX_TO_CHAR[idx])
        prev = idx
    return ''.join(out)

# -----------------------------
# Train loop
# -----------------------------

def train_loop(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = SyntheticStrokeDataset(size=2000, seq_len=args.seq_len)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)

    model = StrokeRecognizer(input_dim=4, d_model=args.d_model, nhead=args.nhead, num_layers=args.num_layers, vocab_size=VOCAB_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for i, (seqs, labels_concat, label_lens, texts) in enumerate(dl):
            seqs = seqs.to(device)  # (B, T, 4)
            B, T, _ = seqs.shape
            logits = model(seqs)  # (T, B, V)
            log_probs = F.log_softmax(logits, dim=2)
            input_lengths = torch.full(size=(B,), fill_value=T, dtype=torch.int32)

            # CTC expects (T, B, V) -> needs to be (T,B,V) float
            loss = ctc_loss(log_probs, labels_concat.to(device), input_lengths.to(device), label_lens.to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
            if (i+1) % 20 == 0:
                print(f"Epoch {epoch+1}/{args.epochs} step {i+1} avg_loss {total_loss/(i+1):.4f}")
        print(f"Epoch {epoch+1} finished. avg_loss {total_loss/len(dl):.4f}")
        # save checkpoint
        ckpt = {'model': model.state_dict(), 'args': vars(args)}
        torch.save(ckpt, f'stroke_recog_epoch{epoch+1}.pt')
    print('Training completed')

# -----------------------------
# Inference
# -----------------------------

def infer_file(args):
    # load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = StrokeRecognizer().to(device)
    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ck['model'])
        print('Loaded checkpoint', args.checkpoint)
    model.eval()

    with open(args.input, 'r') as f:
        data = json.load(f)
    strokes = data['strokes']
    seq = normalize_and_resample(strokes, target_points=args.seq_len)
    seq_t = torch.from_numpy(seq).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(seq_t)  # (T, B, V)
        logits = logits.squeeze(1).cpu()
        probs = F.softmax(logits, dim=1).numpy()
        greedy = greedy_ctc_decode(probs)
        beam = ctc_beam_search(logits.numpy(), beam_width=20)
    print('Greedy:', greedy)
    print('Beam:', beam)
    return greedy, beam

# -----------------------------
# CLI
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train', choices=['train','infer','gen_sample'])
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--seq_len', type=int, default=128)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--checkpoint', type=str, default='stroke_recog_epoch3.pt')
    parser.add_argument('--input', type=str, default='sample_stroke.json')
    args = parser.parse_args()

    if args.mode == 'train':
        train_loop(args)
    elif args.mode == 'gen_sample':
        # create a sample JSON using the synthetic generator
        text = random.choice(['hello', 'world', 'test', 'data', 'handwriting'])
        strokes = simple_text_to_strokes(text)
        with open('sample_stroke.json', 'w') as f:
            json.dump({'text': text, 'strokes': strokes}, f)
        print('Wrote sample_stroke.json with text="%s"' % text)
    elif args.mode == 'infer':
        if not os.path.exists(args.input):
            print('Input file not found. Generating sample...')
            text = 'hello'
            strokes = simple_text_to_strokes(text)
            with open(args.input, 'w') as f:
                json.dump({'text': text, 'strokes': strokes}, f)
            print('Wrote', args.input)
        infer_file(args)

if __name__ == '__main__':
    main()
