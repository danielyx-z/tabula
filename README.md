# Tabula


I'd frequently listen to guitar covers on Youtube but many would have paid or no sheets, so I built this to help me transcribe audio into guitar tabs. A live [Demo](https://tabula.yuxuanz.xyz) is hosted on my own PC with Cloudflare and Caddy. I use my GPU often, so the transcription may fallback to CPU (which takes a bit longer.)

### Comparison Against Leading Models (Songscription (paid), Klang.io (paid), Muscriptor (free))
**Original Audio:** *Lover Girl* by Laufey, played by matthewnjee on YouTube

https://github.com/user-attachments/assets/1c53f549-2176-48d3-8766-60d2aff74caf

**Tabula** Correctly identifies dead notes with guitar-tuned transcription :)

https://github.com/user-attachments/assets/a924ca8c-54b0-4307-ab9a-ed669d544e36

**Songscription** Timing is overall the cleanest, but doesn't detect dead notes

https://github.com/user-attachments/assets/58a79516-ab12-4169-a119-5717edb3888e

**Klang.io** Fails to identify dead notes and excessively simplifies the tab

https://github.com/user-attachments/assets/0290b27f-cfa7-4730-ad33-2c6129cc495e


**MuScriptor** Output is illegible

<img width="1483" height="1009" alt="muscriptorimage" src="https://github.com/user-attachments/assets/a12ca3ce-4700-4a97-8605-7d526d0b1bd7" />


Overall, Songscription is the best out of the available models, but it is not tailored for guitar tablature. Only Tabula correctly identifies the percussive dead-notes at the beginning of the song. 

Klang.io transcription quality is technically correct, but it strips away the detail of the original song, making it boring to listen to. Muscriptor is the base model used in part of Tabula to derive MIDI from audio, but its outputted tablature offers very little practical use.


### How does it work?
A small T5 encoder-decoder (2.79M params) reads symbolic MIDI note events (`NOTE_ON`, `NOTE_OFF`, `TIME_SHIFT`) and writes tablature events (`TAB`, `TIME_SHIFT`). A local web app wraps the model: paste a link (yt-dlp) or drop an audio file, MuScriptor transcribes it, and Tabula builds the tab.

**Pipeline:** audio → MuScriptor → MIDI → T5 → tab events → playability pass (string assignment, 3-fret hand span, common chord shapes, capo) → audio analysis (dead notes, hammer-ons/pull-offs, downstrokes) → Guitar Pro tab with chord names → export (PDF, MIDI, ASCII tab).

In the workbench you can play the tab against the source recording: one slider blends the source audio with a MIDI render of the tab (80% MIDI by default), both on the same audio clock as the cursor. Chord names are a toggle, the score always scrolls with the playhead, and tempo marks are filtered in the toolbar. Takes have their own address (`/?job=<id>`) and are kept for a day.

Time is quantised to a 20-tick grid at PPQ 960. `TIME_SHIFT` is compositional with 11 values (20–3840 ticks).

### Other notes
Training corpus: GuitarSet (360 tracks, 62k notes, split by performance).

A separate XGBoost model trained on my own labelled recordings is used for guitar-specific tab corrections: notably, dead (muted) notes are changed to a percussive X in the output tablature.

Tabula is trained on clean, single-note lines and fingerstyle pieces. It does not model strummed chords well, and is not intended to do so.

See `docs/` for format specs, data contract, labelling workflow, cluster notes, and verification.


This project is based on the paper **Fretting-Transformer: Encoder-Decoder Model for MIDI to Tablature Transcription**.


