import json
import math
import time
import argparse
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import WaveFormerNES
from tokenizer import NESTokenizer

class MusicDataset(Dataset):
    def __init__(self, sequences: list[list[int]], tokenizer: NESTokenizer, seq_len: int = 512, augment: bool = True, samples_per_epoch: int = 8192, deterministic: bool = False):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.augment = augment
        self.samples_per_epoch = samples_per_epoch
        self.deterministic = deterministic

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        seq = self.sequences[idx % len(self.sequences)]

        header = seq[:2]
        body = seq[2:]

        target_body_len = (self.seq_len + 1) - len(header)
        if len(body) > target_body_len:
            rng = random.Random(idx) if self.deterministic else random
            max_start = len(body) - target_body_len
            start = (idx * 17) % (max_start + 1) if self.deterministic else rng.randint(0, max_start)
            chunk = header + body[start : start + target_body_len]
        else:
            chunk = header + body

        if self.augment:
            chunk = self.tokenizer.augment_tokens(chunk)

        if len(chunk) < self.seq_len + 1:
            chunk = chunk + [0] * ((self.seq_len + 1) - len(chunk))
        else:
            chunk = chunk[: self.seq_len + 1]

        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

@torch.no_grad()
def evaluate(model: WaveFormerNES, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    batches = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=0)
        total_loss += loss.item()
        batches += 1

    avg_loss = total_loss / max(1, batches)
    ppl = math.exp(min(avg_loss, 20.0))
    model.train()
    return avg_loss, ppl

def train(dataset_path: str):
    ckpt_dir = Path("build/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "vocab_size": 385,
        "d_model": 256,
        "nhead": 8,
        "num_layers": 6,
        "dim_feedforward": 1024,
        "max_seq_len": 512,
    }

    device = get_device()
    print(f"Training on device: {device}")

    batch_size = 32 if device.type == "cuda" else 8
    accum_steps = 1 if device.type == "cuda" else 4
    epochs = 25
    lr = 3e-4


    raw = json.loads(Path(dataset_path).read_text())
    config["vocab_size"] = raw["vocab_size"]
    tok = NESTokenizer()

    train_ds = MusicDataset(raw["train"], tok, seq_len=config["max_seq_len"], augment=True, samples_per_epoch=8192)
    val_ds = MusicDataset(raw["val"], tok, seq_len=config["max_seq_len"], augment=False, samples_per_epoch=1024, deterministic=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = WaveFormerNES(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * (len(train_loader) // accum_steps))

    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for step, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type in ("mps", "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, config["vocab_size"]), y.view(-1), ignore_index=0)

            (loss / accum_steps).backward()
            running_loss += loss.item()

            if step % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % 256 == 0:
                print(f"Epoch {epoch:02d} | Step {step:03d}/{len(train_loader)} | Train Loss: {running_loss / 256:.4f}")
                running_loss = 0.0

        val_loss, val_ppl = evaluate(model, val_loader, device)
        if device.type == "mps":
            torch.mps.empty_cache()
        elapsed = time.time() - t0
        print(f"--> Epoch {epoch:02d} {elapsed:.1f}s | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model_state": model.state_dict(), "config": config}, ckpt_dir / "best_model.pt")
            print(f"    Saved best_model ckpt | Val PPL: {val_ppl:.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", choices=["local", "kaggle"], default="local")
    args = parser.parse_args()

    paths = {
        "local": "data/processed/dataset.json",
        "kaggle": "/kaggle/input/datasets/snxhitd/nesmdb-json/dataset.json",
    }
    train(paths[args.env])