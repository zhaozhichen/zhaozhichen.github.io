/**
 * ScaleFlow Real-Time Voice Recognition & Audio Level Controller
 *
 * Uses Web Speech API (interimResults: true, maxAlternatives: 5) for ~150-300ms
 * latency live shouting detection, plus Web Audio API AnalyserNode for real-time
 * microphone volume bars and resilient auto-restart across Chrome silence timeouts.
 */

const SpeechRecognitionCtor =
  typeof window !== 'undefined'
    ? window.SpeechRecognition || window.webkitSpeechRecognition || null
    : null;

export function isSpeechSupported() {
  return Boolean(SpeechRecognitionCtor);
}

export class VoiceController {
  constructor({ lang = 'zh-CN', onState, onTranscript, onLevel } = {}) {
    this.lang = lang;
    this.onState = onState || (() => {});
    this.onTranscript = onTranscript || (() => {});
    this.onLevel = onLevel || (() => {});

    this.recognition = null;
    this.active = false;
    this.state = isSpeechSupported() ? 'idle' : 'unsupported';
    this.restartTimer = null;
    this.consecutiveErrors = 0;

    // Track per-round transcript window so prior round speech never leaks into new round
    this.resultOffset = 0;
    this.ignoreUntilTs = 0;

    // Audio level meter state
    this.mediaStream = null;
    this.audioCtx = null;
    this.analyser = null;
    this.levelRaf = null;
  }

  setLang(lang) {
    if (this.lang === lang) return;
    this.lang = lang;
    if (this.active) {
      this._teardownRecognition();
      this._startRecognition();
    }
  }

  /**
   * Call at the start of every new round so leftover speech from the previous round
   * cannot accidentally trigger the new image.
   */
  resetRoundWindow() {
    this.ignoreUntilTs = performance.now() + 260;
    if (this.active && this.recognition) {
      // Restart recognition cleanly to flush Chrome's interim buffer
      try {
        this.recognition.abort();
      } catch {}
    }
  }

  async start() {
    if (!isSpeechSupported()) {
      this._emitState('unsupported', '当前浏览器不支持实时语音识别，请使用 Chrome / Edge，或使用下方文字输入猜词。');
      return false;
    }
    if (this.active) return true;
    this.active = true;
    this.consecutiveErrors = 0;
    this._emitState('starting');
    this._startLevelMeter();
    this._startRecognition();
    return true;
  }

  stop() {
    this.active = false;
    if (this.restartTimer) {
      clearTimeout(this.restartTimer);
      this.restartTimer = null;
    }
    this._teardownRecognition();
    this._stopLevelMeter();
    this._emitState(isSpeechSupported() ? 'idle' : 'unsupported');
  }

  _emitState(state, message = '') {
    this.state = state;
    this.onState({ state, message, supported: isSpeechSupported() });
  }

  _startRecognition() {
    if (!this.active || !SpeechRecognitionCtor) return;
    this._teardownRecognition();

    const rec = new SpeechRecognitionCtor();
    rec.lang = this.lang;
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 5;

    this.recognition = rec;
    this.resultOffset = 0;

    rec.onstart = () => {
      if (this.recognition !== rec) return;
      this.consecutiveErrors = 0;
      this._emitState('listening');
    };

    rec.onresult = (event) => {
      if (this.recognition !== rec || !this.active) return;
      if (performance.now() < this.ignoreUntilTs) return;

      const alternatives = [];
      let latestInterim = '';
      let latestFinal = '';

      const startIdx = Math.max(event.resultIndex, this.resultOffset);
      for (let i = startIdx; i < event.results.length; i++) {
        const res = event.results[i];
        const top = (res[0]?.transcript || '').trim();
        if (res.isFinal) {
          latestFinal += (latestFinal ? ' ' : '') + top;
          this.resultOffset = i + 1;
        } else {
          latestInterim += (latestInterim ? ' ' : '') + top;
        }
        // Collect N-best hypotheses from every fresh segment
        for (let alt = 0; alt < res.length; alt++) {
          const text = (res[alt]?.transcript || '').trim();
          if (text) alternatives.push(text);
        }
      }

      // Also include combined tail window (handles phrases split across two segments)
      const combined = `${latestFinal} ${latestInterim}`.trim();
      if (combined && !alternatives.includes(combined)) {
        alternatives.unshift(combined);
      }

      if (alternatives.length > 0) {
        this.onTranscript({
          display: combined || alternatives[0],
          interim: latestInterim,
          final: latestFinal,
          isFinal: Boolean(latestFinal && !latestInterim),
          alternatives: Array.from(new Set(alternatives)),
        });
      }
    };

    rec.onerror = (event) => {
      if (this.recognition !== rec) return;
      const err = event.error;
      if (err === 'not-allowed' || err === 'service-not-allowed') {
        this.active = false;
        this._stopLevelMeter();
        this._emitState('denied', '麦克风权限被拒绝，请在浏览器地址栏允许麦克风访问后重试。');
        return;
      }
      if (err === 'audio-capture') {
        this.active = false;
        this._stopLevelMeter();
        this._emitState('error', '未检测到可用麦克风设备。');
        return;
      }
      if (err === 'no-speech' || err === 'aborted') {
        // Benign silence timeout or intentional round-flush abort; onend will restart
        return;
      }
      this.consecutiveErrors++;
      if (err === 'network' && this.consecutiveErrors >= 3) {
        this._emitState('error', '语音识别网络服务暂时不可用，仍可继续使用键盘猜词。');
      }
    };

    rec.onend = () => {
      if (this.recognition !== rec) return;
      this.recognition = null;
      if (!this.active) return;

      const delay = this.consecutiveErrors > 0 ? Math.min(2000, 350 * this.consecutiveErrors) : 140;
      this.restartTimer = setTimeout(() => {
        this.restartTimer = null;
        if (this.active) this._startRecognition();
      }, delay);
    };

    try {
      rec.start();
    } catch {
      if (this.active) {
        this.restartTimer = setTimeout(() => {
          this.restartTimer = null;
          if (this.active) this._startRecognition();
        }, 300);
      }
    }
  }

  _teardownRecognition() {
    if (!this.recognition) return;
    const rec = this.recognition;
    this.recognition = null;
    rec.onstart = null;
    rec.onresult = null;
    rec.onerror = null;
    rec.onend = null;
    try {
      rec.abort();
    } catch {}
  }

  async _startLevelMeter() {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) return;
    if (this.mediaStream) return;
    try {
      this.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) return;
      this.audioCtx = new AudioCtx();
      const source = this.audioCtx.createMediaStreamSource(this.mediaStream);
      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.fftSize = 256;
      this.analyser.smoothingTimeConstant = 0.72;
      source.connect(this.analyser);

      const data = new Uint8Array(this.analyser.frequencyBinCount);
      const tick = () => {
        if (!this.active || !this.analyser) return;
        this.analyser.getByteFrequencyData(data);
        let sum = 0;
        for (let i = 2; i < 36; i++) sum += data[i];
        const avg = sum / (34 * 255);
        this.onLevel(Math.min(1, avg * 2.4));
        this.levelRaf = requestAnimationFrame(tick);
      };
      this.levelRaf = requestAnimationFrame(tick);
    } catch {
      // Optional visual meter; SpeechRecognition still works even if getUserMedia fails
    }
  }

  _stopLevelMeter() {
    if (this.levelRaf) {
      cancelAnimationFrame(this.levelRaf);
      this.levelRaf = null;
    }
    if (this.mediaStream) {
      for (const track of this.mediaStream.getTracks()) track.stop();
      this.mediaStream = null;
    }
    if (this.audioCtx) {
      this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    this.analyser = null;
    this.onLevel(0);
  }
}

/**
 * Lightweight Web Audio synthesizer for crisp gallery sound cues (no external audio files).
 */
export class SoundCues {
  constructor() {
    this.enabled = true;
    this.ctx = null;
  }

  _ensureCtx() {
    if (!this.enabled || typeof window === 'undefined') return null;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!this.ctx) this.ctx = new AudioCtx();
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  playStepTick(stepIndex) {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    // Subtle rising pitch as scale refines
    osc.frequency.setValueAtTime(320 + stepIndex * 38, now);
    gain.gain.setValueAtTime(0.035, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.075);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.08);
  }

  playHit() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    // Warm gallery chime triad (C5 - E5 - G5 - C6)
    const freqs = [523.25, 659.25, 783.99, 1046.5];
    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'triangle';
      const t = now + idx * 0.055;
      osc.frequency.setValueAtTime(f, t);
      gain.gain.setValueAtTime(0.001, t);
      gain.gain.linearRampToValueAtTime(0.11, t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.45);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 0.46);
    });
  }

  playReveal() {
    const ctx = this._ensureCtx();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(440, now);
    osc.frequency.exponentialRampToValueAtTime(330, now + 0.22);
    gain.gain.setValueAtTime(0.06, now);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.25);
  }
}
