## Rudimentary Token Vocab Dictionary

**Time Resolution**: `10ms` per step
**Total Tokens**: `384` tokens

---

### Token Map

COUNT ======= FORMAT =========================== DESC =============================================<br>
3             `<PAD>`, `<BOS>`, `<EOS>`          Padding, Beginning of Szong, End of Song<br>
6             `<PRESET_GEN>`, `<PRESET_BOSS>`... Conditioning token w presets to steer direction<br>
15            `<VEL_1>`...`<VEC_15>`             Velocity/Volume control token, emitted before ON<br>
                                                 No `<VEC_0>` cuz that would represent OFF.<br>
1             `<P1_OFF>`                         Stops active note on Pulse 1.<br>
1             `<P2_OFF>`                         Stops active note on Pulse 2.<br>
1             `<TR_OFF>`                         Stops active note on Triangle.<br>
1             `<NO_OFF>`                         Stops active note on Noise channel.<br>
                                                 There is only 1 OFF for each channel because NES<br>
                                                 is monophonic (only plays 1 note at a time!)./<br>
76            `<P1_ON_33>`...`<P1_ON_108>`       Triggers Pulse 1 (MIDI Pitches 33-108)<br>
76            `<P2_ON_33>`...`<P2_ON_108>`       Triggers Pulse 2 (MIDI Pitches 33-108)<br>
88            `<TR_ON_21>`...`<TR_ON_108>`       Triggers Triangle (MIDI Pitches 21-108) Fixed VEL<br>
16            `<NO_ON_1>`...`<NO_ON_16>`         Triggers Noise channel (MIDI Pitches 1-16)<br>
                                                 MIDI Pitch ranges for each channel was decided on<br>
                                                 basis of output from inspection scripts.<br>
                                                 The scripts show the low and high ends of pitches.<br>
100           `<TIME_1>`...`<TIME_100>`          Advances time by increments of 10. TIME_1 = 10ms<br>
                                                 TIME_12 = 120ms. For delays of more than 1 sec,<br>
                                                 1.5s = TIME_100 followed by TIME_50<br>

---