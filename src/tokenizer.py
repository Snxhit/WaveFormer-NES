import json
import mido
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import random

CHANNEL_LIST = ["P1", "P2", "TR", "NO"]
CHANNEL_ORDER = {"P1": 0, "P2": 1, "TR": 2, "NO": 3}
TICKS_PER_10MS = 441.0

def _tokenize_worker(args: tuple[Path, str | None]) -> list[int] | None:
    midi_path, preset = args
    tkznr = NESTokenizer()
    try:
        ids = tkznr.midi_to_tokens(midi_path=midi_path, preset=preset)
        return ids if len(ids) >= 12 else None
    except Exception:
        return None

class NESTokenizer:
    def __init__(self):
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self._build_vocab()

    def _add_token(self, token: str):
        idx = len(self.token_to_id)
        self.token_to_id[token] = idx
        self.id_to_token[idx] = token

    def _build_vocab(self):
        for tok in ["<PAD>", "<BOS>", "<EOS>"]:
            self._add_token(tok)

        self.presets = ["<PRESET_GEN>", "<PRESET_BOSS>", "<PRESET_JINGLE>", "<PRESET_ENDING>", "<PRESET_TITLE>", "<PRESET_DUNGEON>", "<PRESET_STAGE>"]
        for tok in self.presets:
            self._add_token(tok)

        for v in range(1, 16):
            self._add_token(f"<VEL_{v}>")

        for ch in ["P1", "P2", "TR", "NO"]:
            self._add_token(f"<{ch}_OFF>")

        for pitch in range(33, 109):
            self._add_token(f"<P1_ON_{pitch}>")
        for pitch in range(33, 109):
            self._add_token(f"<P2_ON_{pitch}>")
        for pitch in range(21, 109):
            self._add_token(f"<TR_ON_{pitch}>")
        for noise in range(1, 17):
            self._add_token(f"<NO_ON_{noise}>")

        for step in range(1, 101):
            self._add_token(f"<TIME_{step}>")

        assert len(self.token_to_id) == 385, f"Expected 385 tokens, got {len(self.token_to_id)}"

    def encoded_time_ms(self, dt_ms: float) -> list[int]:
        steps = int(round(dt_ms / 10.0))
        if steps <= 0:
            return []
        tokens = []
        while steps > 100:
            tokens.append(self.token_to_id["<TIME_100>"])
            steps -= 100
        tokens.append(self.token_to_id[f"<TIME_{steps}>"])
        return tokens

    def encode_events(self, events: list[dict], preset: str = "<PRESET_GEN>") -> list[int]:
        if preset not in self.token_to_id:
            preset = "<PRESET_GEN>"

        ids = [self.token_to_id["<BOS>"], self.token_to_id[preset]]

        for ev in events:
            etype = ev["type"]
            if etype == "time":
                ids.extend(self.encoded_time_ms(ev["ms"]))
            elif etype == "note_off":
                ids.append(self.token_to_id[f"<{ev['ch']}_OFF>"])
            elif etype == "note_on":
                ch = ev["ch"]
                if ch != "TR":
                    vel = max(1, min(15, int(ev.get("vel", 15))))
                    ids.append(self.token_to_id[f"<VEL_{vel}>"])
                ids.append(self.token_to_id[f"<{ch}_ON_{ev['pitch']}>"])

        ids.append(self.token_to_id["<EOS>"])
        return ids

    def decode_ids(self, ids: list[int]) -> list[str]:
        return [self.id_to_token[i] for i in ids]

    def save_vocab(self, path: str = "vocab.json"):
        blk = {
            "vocab_size": len(self.token_to_id),
            "time_step_ms": 10,
            "token_to_id": self.token_to_id,
            "id_to_token": {str(k): v for k, v in self.id_to_token.items()},
        }
        Path(path).write_text(json.dumps(blk, indent=2))

    def midi_to_tokens(self, midi_path: str | Path, preset: str | None = None) -> list[int]:
        mid = mido.MidiFile(str(midi_path))

        if preset is None:
            stem_upper = Path(midi_path).stem.upper()
            matched = next((p for p in self.presets if p.strip("<>").replace("PRESET_", "") in stem_upper), None)
            preset = matched or "<PRESET_GEN>"

        raw_events = []
        for track in mid.tracks:
            ch_name = track.name.strip().upper()
            if ch_name not in CHANNEL_ORDER:
                continue

            abs_ticks = 0
            for msg in track:
                abs_ticks += msg.time
                step = int(round(abs_ticks / TICKS_PER_10MS))

                if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    raw_events.append((step, 0, CHANNEL_ORDER[ch_name], ch_name, "off", msg.note, 0))
                elif msg.type == "note_on" and msg.velocity > 0:
                    raw_events.append((step, 1, CHANNEL_ORDER[ch_name], ch_name, "on", msg.note, msg.velocity))

        raw_events.sort(key=lambda x: (x[0], x[1], x[2]))

        events = []
        active_notes = {"P1": False, "P2": False, "TR": False, "NO": False}
        current_step = 0

        for step, _, _, ch, kind, pitch, vel in raw_events:
            dt_steps = step - current_step
            if dt_steps > 0:
                events.append({"type": "time", "ms": dt_steps * 10})
                current_step = step

            if kind == "off":
                if active_notes[ch]:
                    events.append({"type": "note_off", "ch": ch})
                    active_notes[ch] = False
            elif kind == "on":
                if active_notes[ch]:
                    events.append({"type": "note_off", "ch": ch})
                events.append({"type": "note_on", "ch": ch, "pitch": pitch, "vel": vel})
                active_notes[ch] = True

        for ch in CHANNEL_LIST:
            if active_notes[ch]:
                events.append({"type": "note_off", "ch": ch})

        return self.encode_events(events, preset=preset)

    def tokens_to_midi(self, ids: list[int], out_path: str | Path):
        mid = mido.MidiFile(ticks_per_beat=22050)

        meta = mido.MidiTrack()
        meta.append(mido.MetaMessage("set_tempo", tempo=500000, time=0))
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))
        meta.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(meta)

        channel_cfg = {
            "P1": {"channel": 0, "program": 80},
            "P2": {"channel": 1, "program": 81},
            "TR": {"channel": 2, "program": 38},
            "NO": {"channel": 9, "program": 121},
        }
        tracks = {}
        last_tick = {}

        for ch in CHANNEL_LIST:
            tr = mido.MidiTrack()
            tr.name = ch.lower()
            tr.append(mido.Message("program_change", program=channel_cfg[ch]["program"], channel=channel_cfg[ch]["channel"], time=0))
            mid.tracks.append(tr)
            tracks[ch] = tr
            last_tick[ch] = 0

        current_tick = 0
        pending_vel = 15
        active_pitch = {"P1": None, "P2": None, "TR": None, "NO": None}

        for tid in ids:
            tok = self.id_to_token.get(tid, "<PAD>")
            if tok in ("<PAD>", "<BOS>") or tok.startswith("<PRESET_"):
                continue
            if tok == "<EOS>":
                break

            if tok.startswith("<TIME_"):
                steps = int(tok[6:-1])
                current_tick += int(steps * TICKS_PER_10MS)
            elif tok.startswith("<VEL_"):
                pending_vel = int(tok[5:-1])
            elif tok.endswith("_OFF>"):
                ch = tok[1:3]
                if active_pitch[ch] is not None:
                    dt = current_tick - last_tick[ch]
                    tracks[ch].append(mido.Message("note_off", note=active_pitch[ch], velocity=0, time=dt, channel=channel_cfg[ch]["channel"]))
                    last_tick[ch] = current_tick
                    active_pitch[ch] = None
            elif "_ON_" in tok:
                ch = tok[1:3]
                pitch = int(tok[7:-1])
                if active_pitch[ch] is not None:
                    dt = current_tick - last_tick[ch]
                    tracks[ch].append(mido.Message("note_off", note=active_pitch[ch], velocity=0, time=dt, channel=channel_cfg[ch]["channel"]))
                    last_tick[ch] = current_tick

                dt = current_tick - last_tick[ch]
                vel = 1 if ch == "TR" else pending_vel
                tracks[ch].append(mido.Message("note_on", note=pitch, velocity=vel, time=dt, channel=channel_cfg[ch]["channel"]))
                last_tick[ch] = current_tick
                active_pitch[ch] = pitch
                pending_vel = 15

        for ch in CHANNEL_LIST:
            tracks[ch].append(mido.MetaMessage("end_of_track", time=0))

        mid.save(str(out_path))

    def build_dataset(self, train_dir: str | Path, val_dir: str | Path | None = None, out_path: str | Path = "data/processed/dataset.json", val_split: float = 0.1):
        train_files = sorted(Path(train_dir).rglob("*.mid"))
        if val_dir and Path(val_dir).exists():
            val_files = sorted(Path(val_dir).rglob("*.mid"))
        else:
            random.Random(42).shuffle(train_files)
            cut = int(len(train_files) * (1.0 - val_split))
            val_files = train_files[cut:]
            train_files = train_files[:cut]

        print(f"Tokenizing {len(train_files)} train and {len(val_files)} val MIDI files...")

        with ProcessPoolExecutor() as pool:
            # hehe
            train_seqs = [s for s in pool.map(_tokenize_worker, [(p, None) for p in train_files]) if s]
            val_seqs = [s for s in pool.map(_tokenize_worker, [(p, None) for p in val_files]) if s]

        segment = {"vocab_size": len(self.token_to_id), "train_count": len(train_seqs), "val_count": len(val_seqs), "train": train_seqs, "val": val_seqs}
        Path(out_path).write_text(json.dumps(segment))
        total_toks = sum(len(s) for s in train_seqs) + sum(len(s) for s in val_seqs)
        print(f"Saved {out_path} ({len(train_seqs)} train , {len(val_seqs)} val | {total_toks:,} total tokens)")

    def augment_tokens(self, ids: list[int]) -> list[int]:
        shift = random.randint(-6, 5)
        tempo_scale = random.uniform(0.95, 1.05)
        swap_p1_p2 = random.random() < 0.5
        drop_channels = set()
        if random.random() < 0.5:
            candidates = ["P1", "P2", "TR", "NO"]
            drop_channels = set(random.sample(candidates, k=random.randint(1, 2)))

        if shift != 0:
            for tid in ids:
                tkn = self.id_to_token[tid]
                if tkn.startswith(("<P1_ON_", "<P2_ON_")):
                    p = int(tkn[7:-1]) + shift
                    if not (33 <= p <= 108):
                        shift = 0
                        break
                elif tkn.startswith("<TR_ON_"):
                    p = int(tkn[7:-1]) + shift
                    if not (21 <= p <= 108):
                        shift = 0
                        break

        out = []
        pending_vel = None

        for tid in ids:
            tkn = self.id_to_token[tid]

            if tkn.startswith("<VEL_"):
                pending_vel = tid
                continue

            if tkn.startswith("<TIME_"):
                steps = max(1, min(100, int(round(int(tkn[6:-1]) * tempo_scale))))
                out.append(self.token_to_id[f"<TIME_{steps}>"])
                continue

            if tkn.endswith("_OFF>"):
                ch = tkn[1:3]
                if ch in drop_channels:
                    continue
                if swap_p1_p2 and ch in ("P1", "P2"):
                    ch = "P2" if ch == "P1" else "P1"
                out.append(self.token_to_id[f"<{ch}_OFF>"])
                continue

            if "_ON_" in tkn:
                ch = tkn[1:3]
                pitch = int(tkn[7:-1])
                if ch in drop_channels:
                    pending_vel = None
                    continue
                if swap_p1_p2 and ch in ("P1", "P2"):
                    ch = "P2" if ch == "P1" else "P1"
                if ch in ("P1", "P2", "TR"):
                    pitch += shift
                if pending_vel is not None:
                    out.append(pending_vel)
                    pending_vel = None
                out.append(self.token_to_id[f"<{ch}_ON_{pitch}>"])
                continue

            out.append(tid)

        return out

        
if __name__ == "__main__":
    tknzr = NESTokenizer()
    tknzr.save_vocab("vocab.json")
    print(f"Vocab built successfully, tokens saved to vocab.json")

    tknzr.build_dataset(train_dir="data/midi/train", val_dir="data/midi/valid", out_path="data/processed/dataset.json")
    data = json.loads(Path("data/processed/dataset.json").read_text())
    sample = data["train"][0][:40]
    aug = tknzr.augment_tokens(sample)
    print("Augmented: ", tknzr.decode_ids(aug[:15]))