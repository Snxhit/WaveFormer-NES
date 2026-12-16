from pathlib import Path
import time
import torch
import torch.nn.functional as F

from model import WaveFormerNES
from tokenizer import NESTokenizer

def _build_masks(tok):
    id_to_token = tok.id_to_token
    note_on = {}
    note_off = {}
    for tid, name in id_to_token.items():
        if "_ON_" in name:
            ch = name[1:3]
            note_on.setdefault(ch, []).append(tid)
        elif name.endswith("_OFF>"):
            ch = name[1:3]
            note_off[ch] = tid
    vel_ids = [tok.token_to_id[f"<VEL_{v}>"] for v in range(1, 16)]
    time_ids = [tok.token_to_id[f"<TIME_{s}>"] for s in range(1, 101)]
    return note_on, note_off, vel_ids, time_ids

def _apply_constraints(logits, seq, tok, note_on, note_off, vel_ids, time_ids):
    eos_id = tok.token_to_id["<EOS>"]
    active = {"P1": False, "P2": False, "TR": False, "NO": False}
    pending_vel = False
    last = None
    for tid in seq[2:]:
        name = tok.id_to_token.get(tid)
        if name is None:
            continue
        last = name
        if name.startswith("<VEL_"):
            pending_vel = True
        elif "_ON_" in name:
            ch = name[1:3]
            active[ch] = True
            pending_vel = False
        elif name.endswith("_OFF>"):
            ch = name[1:3]
            active[ch] = False
            pending_vel = False
        elif name.startswith("<TIME_"):
            pending_vel = False

    banned = set(range(10))
    if len(seq) < 16:
        banned.add(eos_id)

    if last is not None and last.startswith("<VEL_"):
        allowed = []
        for ch in ["P1", "P2", "NO"]:
            if not active[ch]:
                allowed.extend(note_on.get(ch, []))
        if not allowed:
            allowed = time_ids + [eos_id]
        allow = set(allowed)
        for i in range(logits.size(-1)):
            if i not in allow:
                logits[i] = float("-inf")
        return logits

    for tid in banned:
        if 0 <= tid < logits.size(-1):
            logits[tid] = float("-inf")
    for ch in ["P1", "P2", "NO"]:
        for tid in note_on.get(ch, []):
            if active[ch] or pending_vel:
                logits[tid] = float("-inf")
    for tid in note_on.get("TR", []):
        if active["TR"] or pending_vel:
            logits[tid] = float("-inf")
    for ch, off_id in note_off.items():
        if not active[ch]:
            logits[off_id] = float("-inf")
    if pending_vel:
        for tid in vel_ids + time_ids + [eos_id]:
            logits[tid] = float("-inf")
    if not any(active.values()):
        for tid in time_ids:
            logits[tid] = float("-inf")
    return logits

def _sample_next(logits, seq, tok, note_on, note_off, vel_ids, time_ids, temp, top_k, rep):
    recent = seq[-64:]
    if recent:
        counts = {}
        for tid in recent:
            counts[tid] = counts.get(tid, 0) + 1
        for tid, c in counts.items():
            if logits[tid] > 0:
                logits[tid] = logits[tid] / (1.0 + rep * c)
            else:
                logits[tid] = logits[tid] * (1.0 + rep * c)
    logits = logits / max(temp, 1e-5)
    logits = _apply_constraints(logits, seq, tok, note_on, note_off, vel_ids, time_ids)
    v, _ = torch.topk(logits, min(top_k, logits.numel()))
    logits[logits < v[-1]] = float("-inf")
    probs = F.softmax(logits, dim=-1)
    if torch.isnan(probs).any() or probs.sum() <= 0:
        probs = torch.zeros_like(logits)
        probs[tok.token_to_id["<EOS>"]] = 1.0
    return torch.multinomial(probs, num_samples=1)

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load("build/checkpoints/best_model.pt", map_location=device)
    model = WaveFormerNES(**ckpt["config"]).to(device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tok = NESTokenizer()
    eos_id = tok.token_to_id["<EOS>"]
    note_on, note_off, vel_ids, time_ids = _build_masks(tok)
    out_dir = Path("build/generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    seeds = {
        "<PRESET_BOSS>": [1, 4, 13, 99, 13, 171, 285, 191, 285, 26, 13, 172, 290, 25, 26, 11, 96, 11, 168, 286, 26, 13, 169, 291, 25, 26, 11, 93, 11, 165, 285, 26, 13, 166, 291, 25, 26, 11, 90, 11, 163, 292, 25, 26, 11, 87, 11, 160],
        "<PRESET_DUNGEON>": [1, 8, 24, 71, 20, 139, 208, 24, 283, 287, 28, 291, 17, 283, 28, 17, 284, 287, 28, 291, 25, 14, 75, 17, 284, 287, 28, 291, 17, 284, 287, 28, 291, 25, 14, 80, 24, 280, 294, 28, 17, 284, 287, 28, 291, 25, 14, 75],
        "<PRESET_STAGE>": [1, 9, 217, 297, 24, 72, 24, 145, 298, 25, 26, 24, 74, 24, 146, 297, 25, 26, 24, 72, 24, 145, 324, 25, 26, 27, 24, 77, 24, 150, 229, 324, 27, 217, 297, 27, 221, 297, 27, 224, 298, 27, 246, 27, 214, 337, 25, 26],
    }

    print("Model ready, available presets:")
    for i, p in enumerate(tok.presets):
        print(f"    [{i}] - {p}")

    while True:
        choice = input("\nPick a preset [0-6] ('q' to quit): ").strip()
        if choice.lower() == "q":
            break

        preset_idx = int(choice) if choice.isdigit() and 0 <= int(choice) < len(tok.presets) else 0
        preset_tok = tok.presets[preset_idx]
        prompt = list(seeds.get(preset_tok, [tok.token_to_id["<BOS>"], tok.token_to_id[preset_tok]]))

        print(f"Composing {preset_tok} preset track... ")
        ids = torch.tensor([prompt], dtype=torch.long, device=device)

        with torch.no_grad():
            for _ in range(1024):
                logits = model(ids[:, -512:])[:, -1, :].squeeze(0).float().clone()
                next_id = _sample_next(logits, ids[0].tolist(), tok, note_on, note_off, vel_ids, time_ids, temp=0.95, top_k=48, rep=0.15)
                ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)
                if next_id.item() == eos_id:
                    break

        seq = ids[0].tolist()
        out_path = out_dir / f"{preset_tok.strip('<>').lower()}_{int(time.time())}.mid"
        tok.tokens_to_midi(seq, out_path=out_path)
        print(f"Saved {len(seq)} tokens to {out_path}")
        print(f"Preview tokens: {' '.join(tok.decode_ids(seq[:15]))} ...")

if __name__ == "__main__":
    main()