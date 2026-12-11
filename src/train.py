import json
import random

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import WaveFormerNES
from tokenizer import NESTokenizer

class MusicDataset(Dataset):
    def __init__(self, sequences: list[list[int]], tokenizer: NESTokenizer, seq_len: int = 512, augment: bool = True, samples_per_epoch: int = 8192):
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.augment = augment
        self.samples_per_epoch = samples_per_epoch

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        seq = self.sequences[idx % len(self.sequences)]

        header = seq[:2]
        body = seq[2:]

        target_body_len = (self.seq_len + 1) - len(header)
        if len(body) > target_body_len:
            start = random.randint(0, len(body) - target_body_len)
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

def smoke_test():
    device = get_device()
    print(f"Running phase 1 smoke test on device: {device}")

if __name__ == "__main__":
    smoke_test()