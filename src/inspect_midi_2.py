from collections import Counter
import glob
import os
import mido
from tqdm import tqdm

train_files = sorted(glob.glob("data/midi/train/*.mid"))

pitch_stats = {ch: {"min": 127, "max": 0, "velc": set()} for ch in ["p1", "p2", "tr", "no"]}
tpbs = set()
preset_counts = Counter()

PRESET_KEYWORDS = {
    "BOSS": ["boss", "battle", "final", "bowser", "dracula", "ganon", "willy"],
    "TITLE": ["title", "opening", "intro", "menu", "select"],
    "STAGE": ["stage", "bgm", "theme", "overworld", "world", "level", "area"],
    "DUNGEON": ["dungeon", "castle", "cave", "dark", "underground", "fortress"],
    "JINGLE": ["clear", "gameover", "over", "start", "victory", "fanfare", "die", "death"],
}

def classify_preset(filename):
    name = filename.lower()
    for preset, keywords in PRESET_KEYWORDS.items():
        if any(kw in name for kw in keywords):
            return preset
    return "GENERAL"

for path in tqdm(train_files, desc="Scanning train MIDIs"):
    preset_counts[classify_preset(os.path.basename(path))] += 1
    mid = mido.MidiFile(path)
    tpbs.add(mid.ticks_per_beat)

    for track in mid.tracks:
        ch = track.name.strip()
        if ch not in pitch_stats:
            continue
        for msg in track:
            if msg.type == "note_on" and msg.velocity > 0:
                pitch_stats[ch]["min"] = min(pitch_stats[ch]["min"], msg.note)
                pitch_stats[ch]["max"] = min(pitch_stats[ch]["max"], msg.note)
                pitch_stats[ch]["velc"].add(msg.velocity)

print("\n=== INSPECTION RESULTS ====")
print("Unique ticks per beat found: ", tpbs)

for ch, stats in pitch_stats.items():
    vels = sorted(stats["velc"])
    print(f"Channel '{ch}', pitch [{stats['min']} .. {stats['max']}] | velocs: {vels}")

print("\nPreset distribution across train data:")
for preset, count in preset_counts.most_common():
    print(f"   {preset:<10}: {count}")