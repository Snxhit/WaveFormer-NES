from collections import Counter
import glob
import os
import re
import mido
from tqdm import tqdm

train_files = sorted(glob.glob("data/midi/train/*.mid"))

TRACK_RE = re.compile(r"^(\d+)_(.+)_(\d{2})_(\d{2})(.+)\.mid$")
FALLBACK_RE = re.compile(r"_\d{2}_?([A-Za-z][A-Za-z0-9]*)\.mid$")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+")

def track_text(basename):
    m = TRACK_RE.match(basename)
    if m:
        return m.group(5)
    m = FALLBACK_RE.search(basename)
    return m.group(1) if m else basename[:-4]

def tokens(text):
    return tuple(word.lower() for word in CAMEL_RE.findall(text))

PRESET_PRIORITY = ["BOSS", "JINGLE", "ENDING", "TITLE", "DUNGEON", "STAGE"]

LOOSE_TOKENS = {
    "title", "opening", "intro", "introduction", "menu", "screen", "credit",
    "credits", "stage", "bgm", "theme", "level", "dungeon", "castle", "cave",
    "cavern", "underground", "fortress", "labyrinth", "maze", "mine", "tomb",
    "crypt", "sewer", "pyramid", "sanctuary", "field", "town", "course",
    "planet", "road", "forest", "mountain", "desert", "snow", "jungle",
    "ship", "shipyard", "train", "factory", "overground", "password",
    "nameentry", "shop", "prologue", "options", "treasure", "powerup",
    "extend", "boss", "battle", "fight", "fighting", "encounter", "combat",
    "duel", "dragon", "demon", "monster", "evil", "bowser", "bowsers",
    "dracula", "ganon", "willy", "clear", "victory", "fanfare", "death",
    "died", "defeated", "complete", "completed", "finish", "rescued", "jingle",
}

PRESET_KEYWORDS = {
    "BOSS": [
        ("boss",), ("battle",), ("fight",), ("fighting",), ("war",),
        ("wars",), ("warlock",), ("encounter",), ("combat",), ("duel",),
        ("dragon",), ("demon",), ("monster",), ("evil",), ("bowser",),
        ("bowsers",), ("dracula",), ("ganon",), ("willy",),
        ("final", "boss"), ("final", "battle"),
    ],
    "JINGLE": [
        ("clear",), ("jingle",), ("game", "over"), ("time", "over"),
        ("round", "over"), ("victory",), ("fanfare",), ("death",), ("died",),
        ("miss",), ("bonus",), ("item",), ("treasure",), ("powerup",),
        ("extend",), ("rescue",), ("rescued",), ("complete",),
        ("completed",), ("defeated",), ("finish",), ("level", "up"),
        ("all", "clear"), ("stage", "clear"), ("boss", "clear"),
        ("battle", "clear"), ("level", "clear"), ("area", "clear"),
        ("game", "start"), ("fight", "start"), ("period", "start"),
        ("round", "start"), ("stage", "start"),
    ],
    "ENDING": [
        ("ending",), ("credit",), ("credits",), ("epilogue",),
        ("staff", "roll"), ("end", "theme"),
    ],
    "TITLE": [
        ("title",), ("opening",), ("intro",), ("introduction",), ("menu",),
        ("select",), ("selection",), ("selected",), ("screen",),
        ("credit",), ("credits",), ("ending",), ("prologue",),
        ("password",), ("nameentry",), ("shop",), ("story",), ("demo",),
        ("scene",), ("options",), ("result",), ("continue",),
        ("stage", "select"), ("area", "select"), ("level", "select"),
        ("course", "select"), ("game", "select"), ("mode", "select"),
        ("player", "select"), ("character", "select"), ("team", "select"),
        ("round", "select"), ("final", "selection"),
    ],
    "DUNGEON": [
        ("dungeon",), ("castle",), ("cave",), ("cavern",), ("dark",),
        ("underground",), ("underworld",), ("fortress",), ("tower",),
        ("temple",), ("ruin",), ("ruins",), ("labyrinth",), ("maze",),
        ("mine",), ("tomb",), ("crypt",), ("sewer",), ("pyramid",),
        ("sanctuary",),
    ],
    "STAGE": [
        ("stage",), ("bgm",), ("theme",), ("world",), ("overworld",),
        ("level",), ("area",), ("field",), ("town",), ("map",), ("course",),
        ("planet",), ("road",), ("sky",), ("sea",), ("forest",),
        ("mountain",), ("desert",), ("snow",), ("ice",), ("fire",),
        ("water",), ("jungle",), ("ship",), ("shipyard",), ("train",),
        ("base",), ("factory",), ("tower",), ("temple",), ("overground",),
        ("bonus", "stage"), ("dark", "man", "stage"),
    ],
}

def keyword_matches(words, keyword):
    n = len(keyword)
    if n == 1:
        word = keyword[0]
        return any(
            (word in w) if word in LOOSE_TOKENS else (w == word) for w in words
        )
    return any(words[i:i + n] == keyword for i in range(len(words) - n + 1))

def classify_preset(filename):
    words = tokens(track_text(basename=filename))
    best = None
    for preset in PRESET_PRIORITY:
        longest = 0
        for keyword in PRESET_KEYWORDS[preset]:
            size = len(keyword)
            if size > longest and keyword_matches(words, keyword):
                longest = size
        if longest and (best is None or longest > best[0]):
            best = (longest, preset)
    return best[1] if best else "GENERAL"


pitch_stats = {ch: {"min": 127, "max": 0, "velc": set()} for ch in ["p1", "p2", "tr", "no"]}
tpbs = set()
preset_counts = Counter()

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
                pitch_stats[ch]["max"] = max(pitch_stats[ch]["max"], msg.note)
                pitch_stats[ch]["velc"].add(msg.velocity)

print("\n=== INSPECTION RESULTS ====")
print("Unique ticks per beat found: ", tpbs)

for ch, stats in pitch_stats.items():
    vels = sorted(stats["velc"])
    print(f"Channel '{ch}', pitch [{stats['min']} .. {stats['max']}] | velocs: {vels}")

print("\nPreset distribution across train data:")
for preset, count in preset_counts.most_common():
    print(f"   {preset:<10}: {count}")