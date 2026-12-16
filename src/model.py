import torch
import torch.nn as nn

class WaveFormerNES(nn.Module):
    def __init__(self, vocab_size: int = 385, d_model: int = 256, nhead: int = 8, num_layers: int = 6, dim_feedforward: int = 1024, max_seq_len: int = 512, dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)

        encoding_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(encoder_layer=encoding_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.head.weight = self.tok_emb.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (batch_size, seqlen) int tensor
        # returns: logits (batch_size, seq_len, vocab_size) float32 tensor

        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            input_ids = input_ids[:, -self.max_seq_len :]
            seq_len = self.max_seq_len

        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(positions))

        casual_mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=input_ids.device), diagonal=1)

        x = self.blocks(x, mask=casual_mask, is_causal=True)
        x = self.ln_f(x)
        return self.head(x)

if __name__ == "__main__":
    model = WaveFormerNES(vocab_size=385)
    params = sum(p.numel() for p in model.parameters())
    dummy = torch.randint(0, 385, (2, 128), dtype=torch.long)
    out = model(dummy)
    print(f"Model initialised | Params: {params:,} | Out shape: {tuple(out.shape)}")