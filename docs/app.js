ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1;

const MAX_SEQ_LEN = 512;
const TOP_K = 32;

let session = null;
let vocab = null;
let audioCtx = null;
let isPlaying = false;
let activeNodes = [];

class NESSynth {
    constructor(ctx) {
        this.ctx = ctx;
        this.master = ctx.createGain();
        this.master.gain.value = 0.25;
        this.master.connect(ctx.destination);

        this.pulse25Wave = this._createPulseWave(0.25);

        const sampleRate = ctx.sampleRate;
        this.noiseBuffer = ctx.createBuffer(1, sampleRate, sampleRate);
        const data = this.noiseBuffer.getChannelData(0);
        for (let i = 0; i < sampleRate; i++) data[i] = Math.random() * 2 - 1;

        this.channels = { P1: null, P2: null, TR: null, NO: null };
    }

    _setIndicator(ch, on) {
        const el = document.querySelector(`.channel[data-ch="${ch}"]`);
        if (el) el.classList.toggle("active", on);
    }

    _createPulseWave(duty) {
        const n = 64;
        const real = new Float32Array(n);
        const imag = new Float32Array(n);
        for (let k = 1; k < n; k++) {
            // wtv tf this is
            imag[k] = (2 / (k * Math.PI)) * Math.sin(k * Math.PI * duty);
        }
        return this.ctx.createPeriodicWave(real, imag);
    }

    midiToFreq(note) {
        return 440 * Math.pow(2, (note - 69) / 12);
    }

    noteOff(ch, time) {
        const active = this.channels[ch];
        if (!active) {
            this._setIndicator(ch, false);
            return;
        }
        try {
            active.gain.gain.setValueAtTime(active.gain.gain.value, time);
            active.gain.gain.linearRampToValueAtTime(0.0001, time + 0.01);
            active.src.stop(time + 0.015);
        } catch (_) {}
        this.channels[ch] = null;
        const delay = Math.max(0, (time - this.ctx.currentTime) * 1000);
        setTimeout(() => {
            if (!this.channels[ch]) this._setIndicator(ch, false);
        }, delay + 20);
    }

    noteOn(ch, pitch, vel15, time) {
        this.noteOff(ch, time);

        const gainNode = this.ctx.createGain();
        const amp = ch == "TR" ? 0.45 : (vel15 / 15) * 0.35;
        gainNode.gain.setValueAtTime(amp, time);
        gainNode.connect(this.master);

        let src;
        if (ch === "P1" || ch === "P2") {
            src = this.ctx.createOscillator();
            src.setPeriodicWave(this.pulse25Wave);
            src.frequency.setValueAtTime(this.midiToFreq(pitch), time);
        } else if (ch === "TR") {
            src = this.ctx.createOscillator();
            src.type = "triangle";
            src.frequency.setValueAtTime(this.midiToFreq(pitch), time);
        } else if (ch === "NO") {
            src = this.ctx.createBufferSource();
            src.buffer = this.noiseBuffer;
            src.loop = true;

            const filter = this.ctx.createBiquadFilter();
            filter.type = "bandpass";
            filter.Q.value = 1.8;
            const freq = 120 * Math.pow(62.5, (pitch - 1) / 15);
            filter.frequency.setValueAtTime(freq, time);

            src.connect(filter);
            filter.connect(gainNode);
            src.start(time);
            this.channels[ch] = { src, gain: gainNode };
            this._setIndicator(ch, true);
            activeNodes.push(src);
            return;
        }

        src.connect(gainNode);
        src.start(time);
        this.channels[ch] = { src, gain: gainNode };
        this._setIndicator(ch, true);
        activeNodes.push(src);
    }

    stopAll() {
        const now = this.ctx.currentTime;
        for (const ch of ["P1", "P2", "TR", "NO"]) this.noteOff(ch, now);
        for (const node of activeNodes) {
            try { node.stop(); } catch (_) {}
        }
        activeNodes = [];
        for (const ch of ["P1", "P2", "TR", "NO"]) this._setIndicator(ch, false);
    }
}

function* mockTokenStream(vocabObj) {
    const tok_to_id = vocabObj.token_to_id;
    console.log(tok_to_id);
    const test = [
        "<VEL_12>", "<P1_ON_64>", "<TR_ON_40>", "<TIME_15>",
        "<P1_ON_67>", "<TIME_15>",
        "<P1_ON_71>", "<VEL_10>", "<NO_ON_12>", "<TIME_15>",
        "<P1_ON_72>", "<TR_ON_45>", "<TIME_30>",
        "<P1_OFF>", "<TR_OFF>", "<NO_OFF>", "<TIME_10>",
    ];
    for (let loop = 0; loop < 8; loop++) {
        for (const tok of test) {
            if (tok_to_id[tok] !== undefined) {
                yield tok_to_id[tok];
            }
        }
    }
    yield tok_to_id["<EOS>"];
}

function sampleNextToken(logits, temperature = 0.95, topK = TOP_K) {
    const scaled = new Float32Array(logits.length);
    const invTemp = 1.0 / Math.max(temperature, 1e-5);

    for (let i = 0; i < logits.length; i++) {
        scaled[i] = logits[i] * invTemp;
    }
    scaled[0] = -1e9;
    scaled[1] = -1e9;
    for (const [tok, id] of Object.entries(vocab.token_to_id)) {
        if (tok.startsWith("<PRESET_")) {
            scaled[id] = -1e9;
        }
    }

    const indices = Array.from({ length: scaled.length }, (_, i) => i);
    indices.sort((a, b) => scaled[b] - scaled[a]);
    const topIndices = indices.slice(0, topK);

    let maxLogit = -Infinity;
    for (const idx of topIndices) {
        if (scaled[idx] > maxLogit) {
            maxLogit = scaled[idx];
        }
    }

    let sumExp = 0;
    const probs = new Float32Array(topK);
    for (let i = 0; i < topK; i++) {
        const e = Math.exp(scaled[topIndices[i]] - maxLogit);
        probs[i] = e;
        sumExp += e;
    }

    let r = Math.random() * sumExp;
    for (let i = 0; i < topK; i++) {
        r -= probs[i];
        if (r <= 0) {
            return topIndices[i];
        }
    }
    return topIndices[0];
}

// fml i dont understand SMF docs
function writeVarLen(value) {
    const bytes = [value & 0x7f];
    value >>= 7;
    while (value > 0) {
        bytes.unshift((value & 0x7f) | 0x80);
        value >>= 7;
    }
    return bytes;
}

function uint16BE(v) {
    return [(v >> 8) & 0xff, v & 0xff];
}

function uint32BE(v) {
    return [(v >> 24) & 0xff, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff];
}

function tokensToMidiBytes(tokenIds, vocabObj, timeScale = 1.0) {
    // hardcoded hexadec numbers are from SMF
    const tpb = 22050;
    const ticksPer10ms = 441 * timeScale;

    const channels = ["P1", "P2", "TR", "NO"];
    const midiChannels = { P1: 0, P2: 1, TR: 2, NO: 9 };
    const tracker = { P1: [], P2: [], TR: [], NO: [] };
    const lastTick = { P1: 0, P2: 0, TR: 0, NO: 0 };
    const activePitch = { P1: null, P2: null, TR: null, NO: null };

    for (const ch of channels) {
        const nameBytes = Array.from(ch.toLowerCase()).map((c) => c.charCodeAt(0));
        tracker[ch].push(0x00, 0xff, 0x03, nameBytes.length, ...nameBytes);
    }

    let currentTick = 0;
    let pendingVel = 15;

    for (const tid of tokenIds) {
        const tok = vocabObj.id_to_token[String(tid)] || "<PAD>";
        if (tok == "<PAD>" || tok == "<BOS>" || tok.startsWith("<PRESET_")) {
            continue;
        }
        if (tok == "<EOS>") {
            break;
        }

        if (tok.startsWith("<TIME_")) {
            const steps = parseInt(tok.slice(6, -1), 10);
            currentTick += Math.round(steps * ticksPer10ms);
        } else if (tok.startsWith("<VEL_")) {
            pendingVel = parseInt(tok.slice(5, -1), 10);
        } else if (tok.endsWith("_OFF>")) {
            const ch = tok.slice(1, 3);
            if (activePitch[ch] !== null) {
                const dt = currentTick - lastTick[ch];
                tracker[ch].push(...writeVarLen(dt), 0x80 | midiChannels[ch], activePitch & 0x7f, 0x00);
                lastTick[ch] = currentTick;
                activePitch[ch] = null;
            }
        } else if (tok.includes("_ON_")) {
            const ch = tok.slice(1, 3);
            const pitch = parseInt(tok.slice(7, -1), 10);

            if (activeNodes[ch] != null) {
                const dt = currentTick - lastTick[ch];
                tracker[ch].push(...writeVarLen(dt), 0x80 | midiChannels[ch], activePitch[ch] & 0x7f, 0x00);
                lastTick[ch] = currentTick;
            }

            const dt = currentTick - lastTick[ch];
            const rawVel = ch === "TR" ? 1 : pendingVel;
            // normalise vel, convert to MIDI values (unlike dataset)
            const midiVel = Math.max(1, Math.min(127, Math.round((rawVel / 15) * 127)));
            tracker[ch].push(...writeVarLen(dt),  0x90 | midiChannels[ch], pitch & 0x7f, midiVel);
            
            lastTick[ch] = currentTick;
            activePitch[ch] = pitch;
            pendingVel = 15;
        }
    }

    const tracks = [];
    for (const ch of channels) {
        if (activePitch[ch] !== null) {
            const dt = currentTick - lastTick[ch];
            tracker[ch].push(...writeVarLen(dt), 0x80 | midiChannels[ch], activePitch[ch] & 0x7f, 0x00);
        }
        tracker[ch].push(0x00, 0xff, 0x2f, 0x00);
        tracks.push([0x4d, 0x54, 0x72, 0x6b, ...uint32BE(tracker[ch].length), ...tracker[ch]]);
    }

    const header = [0x4d, 0x54, 0x68, 0x64, ...uint32BE(6), ...uint16BE(1), ...uint16BE(tracks.length), ...uint16BE(tpb)];

    const allBytes = [...header];
    for (const t of tracks) {
        allBytes.push(...t);
    }
    return new Uint8Array(allBytes);
}

let lastGenedTokens = [];
let lastPresetName = "general";

function midiExport() {
    if (!lastGenedTokens.length || !vocab) {
        return;
    }

    const timeScaleEle = document.getElementById("time-scale");
    const timeScale = parseFloat(timeScaleEle.value);

    const midiBytes = tokensToMidiBytes(lastGenedTokens, vocab, timeScale);
    const blob = new Blob([midiBytes], { type: "audio/midi" });
    const url = URL.createObjectURL(blob);

    const a = document.createElement("a");
    a.href = url;
    a.download = `waveformer_${lastPresetName.toLowerCase()}_${Date.now()}.mid`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function setStatus(text, state) {
    const statusEle = document.getElementById("status");
    const bar = statusEle ? statusEle.closest(".status-bar") : null;
    if (statusEle) statusEle.textContent = text;
    if (bar) {
        if (state) bar.dataset.state = state;
        else delete bar.dataset.state;
    }
}

function syncReadouts() {
    const temp = document.getElementById("temp");
    const tempValue = document.getElementById("temp-value");
    if (temp && tempValue) tempValue.textContent = Number(temp.value).toFixed(2);
    const timeScale = document.getElementById("time-scale");
    const timeScaleValue = document.getElementById("time-scale-value");
    if (timeScale && timeScaleValue) timeScaleValue.textContent = `${Number(timeScale.value).toFixed(1)}x`;
}

function setLoadProgress(label, pct, state) {
    const wrap = document.getElementById("load-wrap");
    const bar = document.getElementById("load-bar");
    const pctEl = document.getElementById("load-pct");
    const labelEl = document.getElementById("load-label");
    const track = wrap ? wrap.querySelector(".load-track") : null;
    const clamped = Math.max(0, Math.min(100, pct));
    if (labelEl) labelEl.textContent = label;
    if (pctEl) pctEl.textContent = `${Math.round(clamped)}%`;
    if (bar) bar.style.width = `${clamped}%`;
    if (track) track.setAttribute("aria-valuenow", String(Math.round(clamped)));
    if (wrap) {
        if (state) wrap.dataset.state = state;
        else delete wrap.dataset.state;
    }
}

async function fetchWithProgress(url, label, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${label} (${res.status})`);
    const total = Number(res.headers.get("content-length") || 0);
    if (!res.body) {
        const buf = await res.arrayBuffer();
        onProgress(1);
        return new Uint8Array(buf);
    }
    const reader = res.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        if (total) onProgress(received / total);
    }
    const out = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.byteLength;
    }
    onProgress(1);
    return out;
}

async function init() {
    syncReadouts();
    const btnGen = document.getElementById("btn-gen");
    if (btnGen) btnGen.disabled = true;
    setLoadProgress("Loading vocab", 2, "loading");
    try {
        const vocabRes = await fetch("./vocab.json");
        if (!vocabRes.ok) throw new Error(`vocab (${vocabRes.status})`);
        vocab = await vocabRes.json();
        setLoadProgress("Loading model", 8, "loading");

        try {
            const modelBytes = await fetchWithProgress("./waveformer_nes_int8.onnx", "model", (p) => {
                setLoadProgress("Loading model", 8 + p * 86, "loading");
            });
            setLoadProgress("Starting model", 96, "loading");
            session = await ort.InferenceSession.create(modelBytes.buffer, {
                executionProviders: ["wasm"],
            });
            setLoadProgress("Model ready", 100, "ready");
            setStatus("Ready. INT8 model loaded.", "ready");
        } catch (modelErr) {
            session = null;
            setLoadProgress("Model unavailable, using fallback", 100, "fallback");
            setStatus("Ready. Mock mode (no ONNX model).", "ready");
            console.log("ONNX file not found: ", modelErr);
        }
        if (btnGen) btnGen.disabled = false;
    } catch (err) {
        setLoadProgress("Load failed", 100, "error");
        setStatus(`Error loading vocab: ${err.message}`, "error");
    }
}

async function run() {
    if (!vocab || isPlaying) {
        return;
    }
    isPlaying = true;
    const runId = (window._runId = (window._runId || 0) + 1);

    const btnGen = document.getElementById("btn-gen");
    const btnStop = document.getElementById("btn-stop");
    const btnSave = document.getElementById("btn-save");
    const logEle = document.getElementById("log");
    if (btnGen) btnGen.disabled = true;
    if (btnStop) btnStop.disabled = false;
    if (btnSave) btnSave.disabled = true;
    if (logEle) logEle.textContent = "";

    lastGenedTokens = [];
    lastPresetName = document.getElementById("preset").value.replace(/<PRESET_|>/g, "");

    try {
        if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (audioCtx.state === "suspended") {
            await audioCtx.resume();
        }

        const synth = new NESSynth(audioCtx);
        window._activeSynth = synth;

        const presetTok = document.getElementById("preset").value;
        const temperature = parseFloat(document.getElementById("temp").value);
        const maxTokens = parseInt(document.getElementById("steps").value, 10);
        const rawScale = parseFloat(document.getElementById("time-scale")?.value || "2.5");
        const timeScale = Math.min(3.5, Math.max(0.5, Number.isFinite(rawScale) ? rawScale : 2.5));
        setStatus("Generating...", "playing");

        const bosId = vocab.token_to_id["<BOS>"];
        const eosId = vocab.token_to_id["<EOS>"];
        const fallbackPresId = Object.entries(vocab.token_to_id).find(([k]) => k.startsWith("<PRESET_"))?.[1];
        const presetId = vocab.token_to_id[presetTok] ?? fallbackPresId;

        const generated = [bosId, presetId];
        let playheadTime = audioCtx.currentTime + 0.15;
        let pendingVel = 15;
        const mockGen = session ? null : mockTokenStream(vocab);

        for (let step = 0; step < maxTokens && isPlaying && runId === window._runId; step++) {
            let nextId;

            if (session) {
                const context = generated.length <= MAX_SEQ_LEN ? generated : [...generated.slice(0, 2), ...generated.slice(-(MAX_SEQ_LEN - 2))];
                const inputTensor = new ort.Tensor("int64", BigInt64Array.from(context.map(BigInt)), [1, context.length]);
                const results = await session.run({ input_ids: inputTensor });
                const logitsData = results.logits.data;
                const offset = (context.length - 1) * vocab.vocab_size;
                const lastLogits = logitsData.subarray(offset, offset + vocab.vocab_size);
                nextId = sampleNextToken(lastLogits, temperature, TOP_K);
            } else {
                const next = mockGen.next();
                if (next.done) break;
                nextId = next.value;
            }

            generated.push(nextId);
            const tokStr = vocab.id_to_token[String(nextId)] || "<PAD>";
            if (logEle) {
                logEle.textContent += tokStr + " ";
            }
            if (nextId === eosId) break;

            playheadTime = Math.max(playheadTime, audioCtx.currentTime + 0.02);

            if (tokStr.startsWith("<TIME_")) {
                playheadTime += parseInt(tokStr.slice(6, -1), 10) * 0.01 * timeScale;
            } else if (tokStr.startsWith("<VEL_")) {
                pendingVel = parseInt(tokStr.slice(5, -1), 10);
            } else if (tokStr.endsWith("_OFF>")) {
                synth.noteOff(tokStr.slice(1, 3), playheadTime);
            } else if (tokStr.includes("_ON_")) {
                const ch = tokStr.slice(1, 3);
                const pitch = parseInt(tokStr.slice(7, -1), 10);
                synth.noteOn(ch, pitch, pendingVel, playheadTime);
                pendingVel = 15;
            }

            if (step % 8 === 0) {
                await new Promise((r) => setTimeout(r, 0));
            }
        }

        if (isPlaying && runId === window._runId && generated.length > 2) {
            lastGenedTokens = generated;
            if (btnSave) {
                btnSave.disabled = false;
            }
        }

        const endTime = Math.max(playheadTime + 0.05, audioCtx.currentTime + 0.05);
        for (const ch of ["P1", "P2", "TR", "NO"]) {
            synth.noteOff(ch, endTime);
        }

        if (isPlaying && runId === window._runId) {
            setStatus(`Playing... ${generated.length} tokens.`, "playing");
            while (isPlaying && runId === window._runId && audioCtx.currentTime < endTime - 0.02) {
                const remaining = (endTime - audioCtx.currentTime) * 1000;
                await new Promise((r) => setTimeout(r, Math.min(remaining, 100)));
            }
        }

        if (runId !== window._runId) return;
        isPlaying = false;
        if (btnGen) btnGen.disabled = false;
        if (btnStop) btnStop.disabled = true;
        setStatus(`Generated ${generated.length} tokens.`, "ready");
    } catch (err) {
        console.error(err);
        isPlaying = false;
        if (window._activeSynth) window._activeSynth.stopAll();
        if (btnGen) btnGen.disabled = false;
        if (btnStop) btnStop.disabled = true;
        setStatus(`Error: ${err.message || err}`, "error");
    }
}

function stopPlayback() {
    window._runId = (window._runId || 0) + 1;
    isPlaying = false;
    if (window._activeSynth) {
        window._activeSynth.stopAll();
    }
    const btnGen = document.getElementById("btn-gen");
    const btnStop = document.getElementById("btn-stop");
    if (btnGen) {
        btnGen.disabled = false;
    }
    if (btnStop) {
        btnStop.disabled = true;
    }
    setStatus("Stopped.", "ready");
}

function bindUi() {
    document.getElementById("btn-gen").addEventListener("click", run);
    document.getElementById("btn-stop").addEventListener("click", stopPlayback);
    document.getElementById("btn-save").addEventListener("click", midiExport);
    document.getElementById("temp").addEventListener("input", syncReadouts);
    document.getElementById("time-scale").addEventListener("input", syncReadouts);
}

if (document.readyState === "loading") {
    window.addEventListener("DOMContentLoaded", () => { bindUi(); init(); });
} else {
    bindUi();
    init();
}