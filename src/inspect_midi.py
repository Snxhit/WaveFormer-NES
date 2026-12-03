import glob
import os
import mido

train_files = sorted(glob.glob("data/midi/train/*.mid"))
print(f"Total train files: {len(train_files)}")

print("\nSample filenames:")
for f in train_files[:10]:
    print(" ", os.path.basename(f))

mid = mido.MidiFile(train_files[190])
print(f"\nInspecting file 1 | TPB: {mid.ticks_per_beat}")

for i, track in enumerate(mid.tracks):
    notes = [m for m in track if m.type == "note_on" and m.velocity > 0]
    vels = sorted(set(m.velocity for m in notes))
    print(f"  Track {i} ('{track.name}'): {len(notes)} notes | velocs: {vels}")