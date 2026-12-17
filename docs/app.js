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
            return;
        }
        try {
            active.gain.gain.setValueAtTime(active.gain.gain.value, time);
            active.gain.gain.linearRampToValueAtTime(0.0001, time + 0.01);
            active.src.stop(time + 0.015);
        } catch (_) {}
        this.channels[ch] = null;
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
            activeNodes.push(src);
            return;
        }

        src.connect(gainNode);
        src.start(time);
        this.channels[ch] = { src, gain: gainNode };
        activeNodes.push(src);
    }

    stopAll() {
        const now = this.ctx.currentTime;
        for (const ch of ["P1", "P2", "TR", "NO"]) this.noteOff(ch, now);
        for (const node of activeNodes) {
            try { node.stop(); } catch (_) {}
        }
        activeNodes = [];
    }
}

function playEventStrings(synth, tokenStrings) {
    let playheadTime = audioCtx.currentTime + 0.15;
    let pendingVel = 15;

    for (const tokStr of tokenStrings) {
        if (tokStr.startsWith("<TIME_")) {
            const ticks = parseInt(tokStr.slice(6, -1), 10);
            playheadTime += ticks * 0.01;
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
    }
}

async function run() {
    if (isPlaying) return;
    isPlaying = true;

    if (!audioCtx) {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        if (audioCtx.state === "suspended") {
            await audioCtx.resume();
        }
    }

    const synth = new NESSynth(audioCtx);
    window._activeSynth = synth;

    const test = [
        "<VEL_12>", "<P1_ON_64>", "<TR_ON_40>", "<TIME_15>", "<P1_ON_67>", "<TIME_15>", "<P1_ON_71>", "<VEL_10>", "<NO_ON_12>", "<TIME_15>", "<P1_ON_72>", "<TR_ON_45>", "<TIME_30>", "<P1_OFF>", "<TR_OFF>", "<NO_OFF>", "<TIME_10>",
    ];

    const fullSequence = Array(4).fill(test).flat();
    playEventStrings(synth, fullSequence);

    const statusEle = document.getElementById("status");
    if (statusEle) {
        statusEle.textContent = "Playing hardcoded synth test.";
    }
}

function stopPlayback() {
    isPlaying = false;
    if (window._activeSynth) {
        window._activeSynth.stopAll();
    }
}

window.addEventListener("DOMContentLoaded", () => {
    const statusEle = document.getElementById("status");
    if (statusEle) {
        statusEle.textContent = "Testing phase ready.";
    }
    document.getElementById("btn-gen").addEventListener("click", run);
    document.getElementById("btn-stop").addEventListener("click", stopPlayback);
})