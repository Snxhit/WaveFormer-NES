from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from model import WaveFormerNES
from tokenizer import NESTokenizer

def export_to_onnx(ckpt_path: Path, onnx_path: Path, int8_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    config = ckpt["config"]

    model = WaveFormerNES(**config)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    dummy_input = torch.tensor([[1, 7]], dtype=torch.long)

    print(f"Export {ckpt_path} to {onnx_path}...")
    torch.onnx.export(model, (dummy_input,), str(onnx_path), input_names=["input_ids"], output_names=["logits"], dynamic_axes={"input_ids": {0: "batch_size", 1: "seq_len"}, "logits": {0: "batch_size", 1: "seq_len"}}, opset_version=17, dynamo=False)

    fp32_mb = onnx_path.stat()

    fp32_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Saved FP32 ONNX: {onnx_path} ({fp32_mb:.2f} MB)")

    quantize_dynamic(model_input=str(onnx_path), model_output=str(int8_path), weight_type=QuantType.QInt8)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Saved INT8 ONNX: {int8_path} ({int8_mb:.2f} MB)")

def sample_next_token(logits: np.ndarray, temp: float = 0.95, top_k: int = 32) -> int:
    logits = logits / max(temp, 1e-5)

    logits[0] = -1e9
    logits[1] = -1e9

    if 0 < top_k < len(logits):
        top_indices = np.argpartition(logits, -top_k)[-top_k:]
        filtered = np.full_like(logits, -1e9)
        filtered[top_indices] = logits[top_indices]
        logits = filtered

    logits = logits - np.max(logits)
    probs = np.exp(logits) / np.sum(np.exp(logits))
    return int(np.random.choice(len(probs), p=probs))

def generate_with_onnx(onnx_path: Path, preset: str = "<PRESET_BOSS>", max_new_tokens: int = 800, max_seq_lens: int = 512, temp: float = 0.95, top_k: int = 32) -> list[int]:
    tok = NESTokenizer()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    prompt = [tok.token_to_id["<BOS>"], tok.token_to_id[preset]]
    generated = list(prompt)
    eos_id = tok.token_to_id["<EOS>"]

    for _ in range(max_new_tokens):
        if len(generated) <= max_seq_lens:
            context = generated
        else:
            context = generated[:2] + generated[-(max_seq_lens - 2) :]

        inp = np.array([context], dtype=np.int64)
        logits = session.run(["logits"], {"input_ids": inp})[0]
        last_logits = logits[0, -1, :]

        next_id = sample_next_token(last_logits, temp=temp, top_k=top_k)
        generated.append(next_id)

        if next_id == eos_id:
            break

    return generated

if __name__ == "__main__":
    ckpt = Path("build/checkpoints/best_model.pt")
    fp32_onnx = Path("build/onnx/waveformer_nes.onnx")
    int8_onnx = Path("build/onnx/waveformer_nes_int8.onnx")
    fp32_onnx.parent.mkdir(exist_ok=True)

    export_to_onnx(ckpt, fp32_onnx, int8_onnx)

    print("\nGenerating track via INT8 ONNX...")
    tok = NESTokenizer()
    song_ids = generate_with_onnx(int8_onnx, preset="<PRESET_STAGE>", max_new_tokens=800)
    tok.tokens_to_midi(song_ids, "build/onnx/onnx_preview.mid")