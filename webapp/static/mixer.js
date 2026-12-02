// Two-source player on ONE AudioContext clock: the original recording and the
// MIDI render of the tab.  Both buffers are started with the same `when` and
// buffer offset, so they cannot drift against each other, and the score cursor
// is driven from the same clock (ctx.currentTime), never from a timer.
//
// Timeline: "media time" is the score's time (what alphaTab calls time).  The
// score drops leading silent bars, so media time 0 is `lead` seconds into both
// files.  Both files share the recording's own timeline; the MIDI render is
// already shifted server-side by the measured audio/MIDI offset.

const START_DELAY = 0.06; // seconds of scheduling headroom

export class Mixer {
  constructor() {
    this.ctx = null;
    this.buffers = { audio: null, midi: null };
    this.lead = 0;
    this.blend = 1; // 0 = original recording, 1 = MIDI
    this.volume = 1;
    this.ready = false;
    this.playing = false;
    this.offset = 0; // media seconds at `startCtx`
    this.startCtx = 0;
    this.sources = [];
    this.gains = null;
    this.master = null;
    this.onEnded = null;
    this.onReady = null;
    this._loadId = 0;
  }

  _ensureContext() {
    if (this.ctx) return;
    const Ctx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new Ctx({ latencyHint: "interactive" });
    this.master = this.ctx.createGain();
    this.master.connect(this.ctx.destination);
    this.gains = {
      audio: this.ctx.createGain(),
      midi: this.ctx.createGain(),
    };
    this.gains.audio.connect(this.master);
    this.gains.midi.connect(this.master);
    this._applyGains();
  }

  async load({ audio, midi, lead = 0 }) {
    const id = ++this._loadId;
    this.stop();
    this.ready = false;
    this.buffers = { audio: null, midi: null };
    this.lead = Math.max(0, Number(lead) || 0);
    this._ensureContext();
    const [a, m] = await Promise.all([this._decode(audio), this._decode(midi)]);
    if (id !== this._loadId) return false; // a newer take replaced this one
    this.buffers = { audio: a, midi: m };
    this.ready = Boolean(a || m);
    if (this.onReady) this.onReady(this.ready);
    return this.ready;
  }

  // Fetch + decode once per URL.  The recording is on the server long before
  // the take finishes, so it can be preloaded while the tab is still being made.
  _decode(url) {
    if (!url) return Promise.resolve(null);
    // Stream the small MP3 the server makes from each WAV (about a tenth of
    // the size); older saved takes still point at the WAV.
    url = url.replace(/\.wav(\?.*)?$/, ".mp3$1");
    this._ensureContext();
    this._cache = this._cache || new Map();
    if (!this._cache.has(url)) {
      // Revalidate: a regenerated take must not play a stale cached render.
      const pending = fetch(url, { cache: "no-cache" })
        .then((response) => {
          if (!response.ok) throw new Error(`${url} returned HTTP ${response.status}`);
          return response.arrayBuffer();
        })
        .then((data) => this.ctx.decodeAudioData(data));
      pending.catch(() => this._cache.delete(url));
      // Keep only the two most recent files in memory.
      if (this._cache.size >= 4) this._cache.delete(this._cache.keys().next().value);
      this._cache.set(url, pending);
    }
    return this._cache.get(url);
  }

  preload(url) {
    this._decode(url).catch(() => {});
  }

  get hasBoth() {
    return Boolean(this.buffers.audio && this.buffers.midi);
  }

  // Media length in ms (what alphaTab calls backingTrackDuration).
  get durationMs() {
    const lengths = [this.buffers.audio, this.buffers.midi]
      .filter(Boolean)
      .map((buffer) => buffer.duration);
    if (!lengths.length) return 0;
    return Math.max(0, Math.max(...lengths) - this.lead) * 1000;
  }

  // Equal-power crossfade, so 50% is as loud as either end.
  _applyGains() {
    if (!this.gains) return;
    const x = Math.max(0, Math.min(1, this.blend));
    const audioGain = this.buffers.midi ? Math.cos(x * Math.PI / 2) : 1;
    const midiGain = this.buffers.audio ? Math.sin(x * Math.PI / 2) : 1;
    const t = this.ctx.currentTime;
    this.gains.audio.gain.setTargetAtTime(audioGain, t, 0.01);
    this.gains.midi.gain.setTargetAtTime(midiGain, t, 0.01);
    this.master.gain.setTargetAtTime(Math.max(0, Math.min(1, this.volume)), t, 0.01);
  }

  setBlend(value) {
    this.blend = Math.max(0, Math.min(1, Number(value)));
    this._applyGains();
  }

  setVolume(value) {
    this.volume = Math.max(0, Math.min(1, Number(value)));
    this._applyGains();
  }

  // Current position, in ms of media time, read from the audio clock.
  positionMs() {
    if (!this.ctx) return 0;
    const seconds = this.playing
      ? this.offset + Math.max(0, this.ctx.currentTime - this.startCtx)
      : this.offset;
    return Math.max(0, Math.min(seconds * 1000, this.durationMs));
  }

  _spawn() {
    this._killSources();
    const when = this.ctx.currentTime + START_DELAY;
    const media = this.offset;
    for (const key of ["audio", "midi"]) {
      const buffer = this.buffers[key];
      if (!buffer) continue;
      const position = media + this.lead;
      if (position >= buffer.duration) continue;
      const node = this.ctx.createBufferSource();
      node.buffer = buffer;
      node.connect(this.gains[key]);
      // Same `when`, same buffer offset: sample-locked start.
      node.start(when, position);
      this.sources.push(node);
    }
    this.startCtx = when;
    const longest = this.sources[0];
    if (longest) {
      const target = longest;
      target.onended = () => {
        if (this.playing && this.sources.includes(target) && this.positionMs() >= this.durationMs - 50) {
          this.stop();
          if (this.onEnded) this.onEnded();
        }
      };
    }
  }

  _killSources() {
    for (const node of this.sources) {
      node.onended = null;
      try { node.stop(); } catch {}
      try { node.disconnect(); } catch {}
    }
    this.sources = [];
  }

  async play() {
    if (!this.ready) return;
    this._ensureContext();
    if (this.ctx.state === "suspended") await this.ctx.resume();
    if (this.playing) return;
    if (this.offset * 1000 >= this.durationMs - 20) this.offset = 0;
    this.playing = true;
    this._spawn();
  }

  pause() {
    if (!this.ctx || !this.playing) return;
    this.offset = this.positionMs() / 1000;
    this.playing = false;
    this._killSources();
  }

  stop() {
    this.playing = false;
    this.offset = 0;
    this._killSources();
  }

  seek(ms) {
    const seconds = Math.max(0, Math.min(Number(ms) || 0, this.durationMs)) / 1000;
    this.offset = seconds;
    if (this.playing) this._spawn();
  }
}
