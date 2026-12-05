import json
import mido
from pathlib import Path

CHANNEL_LIST = ["P1", "P2", "TR", "NO"]
CHANNEL_ORDER = {"P1": 0, "P2": 1, "TR": 2, "NO": 3}
TICKS_PER_10MS = 441.0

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
        
if __name__ == "__main__":
    tknzr = NESTokenizer()
    tknzr.save_vocab("vocab.json")
    print(f"Vocab built successfully, tokens saved to vocab.json")

    sample_events = [
        {"type": "note_on", "ch": "P1", "pitch": 64, "vel": 13},
        {"type": "note_on", "ch": "TR", "pitch": 40, "vel": 8},
        {"type": "time", "ms": 1500},
        {"type": "note_off", "ch": "P1"},
        {"type": "note_on", "ch": "NO", "pitch": 4, "vel": 10},
        {"type": "time", "ms": 120},
        {"type": "note_off", "ch": "TR"},
        {"type": "note_off", "ch": "NO"},
    ]

    file_name = "405_ZombieNation_17_18EibaFinalBoss"
    sample_midi = Path(f"data/midi/train/{file_name}.mid")
    if sample_midi.exists():
        token_ids = tknzr.midi_to_tokens(sample_midi)
        print(tknzr.decode_ids(token_ids))
        tknzr.tokens_to_midi(token_ids, f"data/reconstructed/{file_name}_recon.mid")
    #encoded = tknzr.encode_events(sample_events, preset="<PRESET_BOSS>")
    #decoded = tknzr.decode_ids(encoded)
    #print("\nEncoded IDs: ", encoded)
    #print("\nDecoded IDs: ", decoded)