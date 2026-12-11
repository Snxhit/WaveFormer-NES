# using this to test out the best_model.pt file that was generated quickly before movuing to onnx export

from pathlib import Path
import time
import torch
import torch.nn.functional as F

from model import WaveFormerNES
from tokenizer import NESTokenizer

def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load("build/checkpoints/best_model.pt", map_location=device)
    model = WaveFormerNES(**ckpt["config"]).to(device=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    tok = NESTokenizer()
    eos_id = tok.token_to_id["<EOS>"]
    out_dir = Path("build/generated")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Model ready, available presets:")
    for i, p in enumerate(tok.presets):
        print(f"    [{i}] - {p}")

    while True:
        choice = input("\nPick a preset [0-6] ('q' to quit): ").strip()
        if choice.lower() == "q":
            break

        preset_idx = int(choice) if choice.isdigit() and 0 <= int(choice) < len(tok.presets) else 0
        preset_tok = tok.presets[preset_idx]
        prompt = [tok.token_to_id["<BOS>"], tok.token_to_id[preset_tok]]

        print(f"Composing {preset_tok} preset track... ")
        ids = torch.tensor([prompt], dtype=torch.long, device=device)

        with torch.no_grad():
            for _ in range(512):
                logits = model(ids[:, -512:])[:, -1, :] / 0.9
                v, _ = torch.topk(logits, 40)
                logits[logits < v[:, [-1]]] = float("-inf")
                next_id = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
                ids = torch.cat([ids, next_id], dim=1)
                if next_id.item() == eos_id:
                    break

        seq = ids[0].tolist()
        out_path = out_dir / f"{preset_tok.strip('<>').lower()}_{int(time.time())}.mid"
        tok.tokens_to_midi(seq, out_path=out_path)
        print(f"Saved {len(seq)} tokens to {out_path}")
        print(f"Preview tokens: {' '.join(tok.decode_ids(seq[:15]))} ...")

if __name__ == "__main__":
    main()