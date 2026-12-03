## Rudimentary Token Vocab Dictionary

**Time Resolution**: `10ms` per step
**Total Tokens**: `384` tokens

---

### Token Map

COUNT ======= FORMAT =========================== DESC =============================================
3             `<PAD>`, `<BOS>`, `<EOS>`          Padding, Beginning of Szong, End of Song
6             `<PRESET_GEN>`, `<PRESET_BOSS>`... Conditioning token w presets to steer direction
15            `<VEL_1>`...`<VEC_15>`             Velocity/Volume control token, emitted before ON
                                                 No `<VEC_0>` cuz that would represent OFF.
1             `<P1_OFF>`                         Stops active note on Pulse 1.
1             `<P2_OFF>`                         Stops active note on Pulse 2.
1             `<TR_OFF>`                         Stops active note on Triangle.
1             `<NO_OFF>`                         Stops active note on Noise channel.
                                                 There is only 1 OFF for each channel because NES
                                                 is monophonic (only plays 1 note at a time!)./
76            `<P1_ON_33>`...`<P1_ON_108>`       Triggers Pulse 1 (MIDI Pitches 33-108)
76            `<P2_ON_33>`...`<P2_ON_108>`       Triggers Pulse 2 (MIDI Pitches 33-108)
88            `<TR_ON_21>`...`<TR_ON_108>`       Triggers Triangle (MIDI Pitches 21-108) Fixed VEL
16            `<NO_ON_1>`...`<NO_ON_16>`         Triggers Noise channel (MIDI Pitches 1-16)
                                                 MIDI Pitch ranges for each channel was decided on
                                                 basis of output from inspection scripts.
                                                 The scripts show the low and high ends of pitches.
100           `<TIME_1>`...`<TIME_100>`          Advances time by increments of 10. TIME_1 = 10ms
                                                 TIME_12 = 120ms. For delays of more than 1 sec,
                                                 1.5s = TIME_100 followed by TIME_50

---