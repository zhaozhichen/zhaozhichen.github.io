/**
 * ScaleFlow · 尺度流 — Main Game Application
 */

import {
  DEFAULT_GRID_STEPS,
  buildPyramidFromImage,
  drawPooledLevel,
  drawPooledTransition,
} from './pooling.mjs';
import { compileTarget, matchAlternatives, matchSinglePhrase } from './matcher.mjs';
import { VoiceController, SoundCues, isSpeechSupported } from './voice.mjs';

const STAGE_SCORES = {
  1: 1000,
  2: 920,
  4: 840,
  8: 720,
  16: 580,
  32: 440,
  64: 320,
  128: 220,
  256: 150,
  original: 100,
};

const $ = (id) => document.getElementById(id);

const state = {
  categories: [],
  items: [],
  selectedCategory: 'animals',
  customPacksCount: 0,
  pendingCustomItems: [],

  config: {
    intervalMs: 1000,
    roundCount: 10,
    lang: 'zh-CN',
    startGrid: 1,
  },

  queue: [],
  roundIdx: 0,
  totalScore: 0,
  streak: 0,
  history: [],
  voiceLogVisible: true,
  voiceLogCount: 0,

  currentItem: null,
  currentTarget: null,
  currentPyramid: null,
  currentImg: null,
  steps: [],
  stepIdx: 0,
  stepStartedAt: 0,
  roundStartedAt: 0,
  paused: false,
  pausedElapsedMs: 0,
  resolved: false,
  rafId: null,
  transitionRafId: null,
};

const sound = new SoundCues();
const voice = new VoiceController({
  lang: state.config.lang,
  onState: handleVoiceState,
  onTranscript: handleVoiceTranscript,
  onLevel: handleVoiceLevel,
});

// Light-dismiss fallback for <dialog closedby="any">
function setupDialogFallbacks() {
  if ('closedBy' in HTMLDialogElement.prototype) return;
  const outside = (e, dialog) => {
    const r = dialog.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
    let pressedOutside = false;
    dialog.addEventListener('pointerdown', (e) => {
      pressedOutside = outside(e, dialog);
    });
    dialog.addEventListener('pointerup', (e) => {
      if (pressedOutside && outside(e, dialog)) dialog.close();
    });
  }
}

function showView(name) {
  $('view-lobby').hidden = name !== 'lobby';
  $('view-stage').hidden = name !== 'stage';
  $('view-summary').hidden = name !== 'summary';
  $('view-answers').hidden = name !== 'answers';
  if (name !== 'stage') {
    setAmbientColor(36, 40, 48, 0);
  }
}

function setAmbientColor(r, g, b, alpha) {
  const root = document.documentElement.style;
  root.setProperty('--ambient-r', String(r));
  root.setProperty('--ambient-g', String(g));
  root.setProperty('--ambient-b', String(b));
  root.setProperty('--ambient-alpha', String(alpha));
}

// ---------- Catalog & Lobby ----------
async function initCatalog() {
  const res = await fetch('./catalog.json');
  if (!res.ok) throw new Error('图库加载失败');
  const data = await res.json();
  state.categories = data.categories;
  state.items = data.items;
  renderCategoryGrid();
  updateLobbyState();
}

function getItemsForCategory(catId) {
  return state.items.filter((it) => it.category === catId);
}

function renderCategoryGrid() {
  const grid = $('category-grid');
  grid.innerHTML = '';

  for (const cat of state.categories) {
    const catItems = getItemsForCategory(cat.id);
    const isSelected = state.selectedCategory === cat.id;

    const tile = document.createElement('button');
    tile.type = 'button';
    tile.className = 'cat-tile';
    tile.setAttribute('role', 'radio');
    tile.setAttribute('aria-checked', String(isSelected));
    tile.dataset.catId = cat.id;
    tile.innerHTML = `
      <span class="cat-name">${escapeHtml(cat.name)}</span>
      <span class="cat-count">${catItems.length}</span>
    `;

    tile.addEventListener('click', () => {
      if (state.selectedCategory === cat.id) return;
      state.selectedCategory = cat.id;
      renderCategoryGrid();
      updateLobbyState();
    });

    grid.appendChild(tile);
  }
}

function updateLobbyState() {
  const disabled = getItemsForCategory(state.selectedCategory).length === 0;
  $('btn-start-voice').disabled = disabled;
  $('btn-open-answers').disabled = disabled;
}

function showAnswersView() {
  const cat = state.categories.find((c) => c.id === state.selectedCategory);
  const items = getItemsForCategory(state.selectedCategory);
  $('answers-title').textContent = cat ? cat.name : state.selectedCategory;
  $('answers-count').textContent = String(items.length);

  const grid = $('answers-grid');
  grid.innerHTML = '';
  for (const item of items) {
    const tags = Array.from(new Set(item.aliases || [])).filter((t) => t !== item.title).slice(0, 5);
    const card = document.createElement('article');
    card.className = 'answer-card';
    card.innerHTML = `
      <div class="answer-thumb">
        <img src="${item.image}" alt="${escapeHtml(item.title)}" loading="lazy" />
      </div>
      <div class="answer-body">
        <div class="answer-title">${escapeHtml(item.title)}</div>
        ${item.subtitle ? `<div class="answer-sub">${escapeHtml(item.subtitle)}</div>` : ''}
        ${tags.length ? `<div class="answer-tags">${tags.map((t) => `<span class="answer-tag">${escapeHtml(t)}</span>`).join('')}</div>` : ''}
      </div>
    `;
    grid.appendChild(card);
  }
  showView('answers');
  window.scrollTo(0, 0);
}

// ---------- Session Lifecycle ----------
function shuffle(arr) {
  const copy = [...arr];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

async function startSession({ withVoice }) {
  state.config.intervalMs = Number($('cfg-interval').value) || 1000;
  state.config.roundCount = Number($('cfg-rounds').value) || 10;
  voice.setLang(state.config.lang);

  const pool = shuffle(getItemsForCategory(state.selectedCategory));
  if (pool.length === 0) return;

  state.queue = pool.slice(0, Math.min(pool.length, state.config.roundCount));
  state.roundIdx = 0;
  state.totalScore = 0;
  state.streak = 0;
  state.history = [];

  showView('stage');
  clearVoiceLog();
  syncRightRail();
  updateHud();

  if (withVoice) voice.start();
  else voice.stop();

  await startRound(0);
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`加载失败: ${src}`));
    img.src = src;
  });
}

function layoutArtworkFrame(aspectRatio) {
  const shell = $('artwork-shell');
  const frame = $('artwork-frame');
  const canvas = $('stage-canvas');
  const availW = Math.max(180, shell.clientWidth - 8);
  const availH = Math.max(180, shell.clientHeight - 8);

  let w = availW;
  let h = w / aspectRatio;
  if (h > availH) {
    h = availH;
    w = h * aspectRatio;
  }

  w = Math.round(w);
  h = Math.round(h);
  frame.style.width = `${w}px`;
  frame.style.height = `${h}px`;

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.max(1, Math.round(w * dpr));
  canvas.height = Math.max(1, Math.round(h * dpr));
}

function hideOriginalImage() {
  const frame = $('artwork-frame');
  const imgEl = $('reveal-img');
  frame.classList.remove('is-revealed');
  imgEl.hidden = true;
  imgEl.removeAttribute('src');
}

function showOriginalImage(item) {
  if (!item) return;
  const frame = $('artwork-frame');
  const imgEl = $('reveal-img');
  imgEl.alt = item.title;
  if (imgEl.getAttribute('src') !== item.image) {
    imgEl.src = item.image;
  }
  imgEl.hidden = false;
  requestAnimationFrame(() => {
    if (state.currentItem === item && !imgEl.hidden) {
      frame.classList.add('is-revealed');
    }
  });
}

async function startRound(idx) {
  cancelRoundLoop();
  state.roundIdx = idx;
  state.resolved = false;
  state.paused = false;
  state.pausedElapsedMs = 0;
  $('btn-pause').textContent = '⏸';

  const item = state.queue[idx];
  state.currentItem = item;
  state.currentTarget = compileTarget(item);

  const frame = $('artwork-frame');
  frame.classList.remove('is-hit');
  hideOriginalImage();
  const canvas = $('stage-canvas');
  canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);

  $('plaque-panel').hidden = true;
  $('btn-next-round').hidden = true;
  $('stage-loading').hidden = false;
  $('guess-input').value = '';
  $('btn-manual-hit').disabled = false;
  $('btn-reveal').disabled = false;
  setTranscriptDisplay('', 'placeholder');
  setVoiceLogInterim('');
  syncRightRail();

  const catObj = state.categories.find((c) => c.id === item.category);
  const catName = catObj ? catObj.name : item.category;
  $('stage-category').textContent = catName;
  if (state.voiceLogCount > 0) {
    addVoiceLogSeparator(`#${idx + 1}`);
  }
  updateHud();
  voice.resetRoundWindow();

  try {
    const img = await loadImage(item.image);
    if (state.currentItem !== item) return;
    state.currentImg = img;

    const pyramid = buildPyramidFromImage(img, DEFAULT_GRID_STEPS);
    state.currentPyramid = pyramid;

    const gridSteps = DEFAULT_GRID_STEPS.filter((b) => b >= state.config.startGrid);
    state.steps = [...gridSteps, 'original'];
    state.stepIdx = 0;

    const [r, g, b] = pyramid.avgColor;
    setAmbientColor(r, g, b, 0.22);

    layoutArtworkFrame(pyramid.aspectRatio);
    renderRulerTicks();
    renderCurrentStep(false, null, true);
    $('stage-loading').hidden = true;

    state.roundStartedAt = performance.now();
    state.stepStartedAt = state.roundStartedAt;
    startRoundLoop();
  } catch (err) {
    $('stage-loading').textContent = err.message;
  }
}

function renderRulerTicks() {
  const container = $('ruler-ticks');
  container.innerHTML = '';
  state.steps.forEach((step, idx) => {
    const el = document.createElement('span');
    el.className = 'ruler-tick';
    el.dataset.idx = String(idx);
    el.textContent = step === 'original' ? '原图' : String(step);
    container.appendChild(el);
  });
}

function updateRulerTickStates(crackedIdx = -1) {
  const ticks = $('ruler-ticks').children;
  for (let i = 0; i < ticks.length; i++) {
    ticks[i].classList.toggle('passed', i < state.stepIdx);
    ticks[i].classList.toggle('active', i === state.stepIdx && crackedIdx < 0);
    ticks[i].classList.toggle('cracked', i === crackedIdx);
  }
}

function currentStepPotentialScore() {
  const step = state.steps[state.stepIdx];
  const base = STAGE_SCORES[step] ?? 100;
  if (step === 1) return 1000;
  const elapsed = state.paused
    ? state.pausedElapsedMs
    : Math.max(0, performance.now() - state.stepStartedAt);
  const fracLeft = Math.max(0, 1 - elapsed / state.config.intervalMs);
  return Math.min(1000, Math.round(base + fracLeft * 40));
}

const prefersReducedMotion = () =>
  typeof window !== 'undefined' &&
  window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

function cancelTransition() {
  if (state.transitionRafId) {
    cancelAnimationFrame(state.transitionRafId);
    state.transitionRafId = null;
  }
}

function triggerFrameJelly(step, { gleam = false } = {}) {
  if (prefersReducedMotion()) return;
  const frame = $('artwork-frame');
  frame.classList.remove('jelly-soft', 'jelly-mid', 'jelly-crisp', 'focus-gleam');
  // Force reflow so rapid step transitions re-trigger the spring cleanly
  void frame.offsetWidth;
  if (step === 'original' || step >= 64) {
    frame.classList.add('jelly-crisp');
    if (gleam || step === 'original') frame.classList.add('focus-gleam');
  } else if (step >= 16) {
    frame.classList.add('jelly-mid');
  } else {
    frame.classList.add('jelly-soft');
  }
}

function renderCurrentStep(playTick = true, fromStep = null, animateJelly = playTick) {
  cancelTransition();
  const step = state.steps[state.stepIdx];
  const canvas = $('stage-canvas');

  if (step === 'original') {
    showOriginalImage(state.currentItem);
    $('ruler-grid-label').textContent = '原图';
  } else {
    hideOriginalImage();
    const toLevel = state.currentPyramid.levels.find((lv) => lv.b === step);
    const fromLevel =
      typeof fromStep === 'number'
        ? state.currentPyramid.levels.find((lv) => lv.b === fromStep)
        : null;

    if (toLevel && fromLevel && fromLevel.b !== toLevel.b && !prefersReducedMotion()) {
      const duration = toLevel.b <= 32 ? 320 : 190;
      const startTs = performance.now();
      const stepAnim = (now) => {
        const rawT = Math.min(1, (now - startTs) / duration);
        drawPooledTransition(canvas, fromLevel, toLevel, rawT);
        if (rawT < 1 && !state.resolved) {
          state.transitionRafId = requestAnimationFrame(stepAnim);
        } else {
          state.transitionRafId = null;
          drawPooledLevel(canvas, toLevel);
        }
      };
      state.transitionRafId = requestAnimationFrame(stepAnim);
    } else if (toLevel) {
      drawPooledLevel(canvas, toLevel);
    }
    $('ruler-grid-label').textContent = `${step}×${step}`;
  }

  if (animateJelly) {
    triggerFrameJelly(step);
  }

  $('ruler-potential').textContent = `+${STAGE_SCORES[step] ?? 100}`;
  updateRulerTickStates();
  if (playTick) sound.playStepTick(state.stepIdx);
}

function startRoundLoop() {
  cancelRoundLoop();
  const tick = (now) => {
    if (state.resolved || state.paused) return;

    const isLast = state.stepIdx >= state.steps.length - 1;
    if (isLast) {
      $('ruler-fill').style.width = '100%';
      $('ruler-countdown').textContent = '聆听中';
      state.rafId = null;
      return;
    }

    const elapsed = now - state.stepStartedAt;
    const duration = state.config.intervalMs;
    const progress = Math.min(1, elapsed / duration);
    const overallProgress =
      ((state.stepIdx + progress) / Math.max(1, state.steps.length - 1)) * 100;
    $('ruler-fill').style.width = `${Math.min(100, overallProgress).toFixed(1)}%`;

    const remSec = Math.max(0, (duration - elapsed) / 1000);
    $('ruler-countdown').textContent = `${remSec.toFixed(1)}s`;

    if (elapsed >= duration) {
      const prevStep = state.steps[state.stepIdx];
      state.stepIdx++;
      state.stepStartedAt = now;
      renderCurrentStep(true, prevStep, true);
    }

    state.rafId = requestAnimationFrame(tick);
  };
  state.rafId = requestAnimationFrame(tick);
}

function cancelRoundLoop() {
  if (state.rafId) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  cancelTransition();
}

function togglePause() {
  if (state.resolved || !state.currentPyramid) return;
  if (!state.paused) {
    state.paused = true;
    state.pausedElapsedMs = performance.now() - state.stepStartedAt;
    cancelRoundLoop();
    $('btn-pause').textContent = '▶';
    $('ruler-countdown').textContent = '暂停';
  } else {
    state.paused = false;
    state.stepStartedAt = performance.now() - state.pausedElapsedMs;
    $('btn-pause').textContent = '⏸';
    startRoundLoop();
  }
}

function manualStep(delta) {
  if (state.resolved || !state.currentPyramid) return;
  const nextIdx = Math.max(0, Math.min(state.steps.length - 1, state.stepIdx + delta));
  if (nextIdx === state.stepIdx) return;
  const prevStep = state.steps[state.stepIdx];
  state.stepIdx = nextIdx;
  state.stepStartedAt = performance.now();
  state.pausedElapsedMs = 0;
  renderCurrentStep(true, prevStep, true);
  if (!state.paused) startRoundLoop();
}

// ---------- Resolution & Plaque ----------
function resolveRound({ hit, source, spoken = '' }) {
  if (state.resolved || !state.currentItem) return;
  state.resolved = true;
  cancelRoundLoop();

  const item = state.currentItem;
  const step = state.steps[state.stepIdx];
  const elapsedSec = Math.max(0.1, (performance.now() - state.roundStartedAt) / 1000);
  const points = hit ? currentStepPotentialScore() : 0;

  if (hit) {
    state.totalScore += points;
    state.streak += 1;
    sound.playHit();
    $('artwork-frame').classList.add('is-hit');
    setTranscriptDisplay(spoken || item.title, 'is-match');
  } else {
    state.streak = 0;
    sound.playReveal();
  }

  showOriginalImage(item);
  triggerFrameJelly('original', { gleam: true });
  $('ruler-fill').style.width = '100%';
  $('ruler-countdown').textContent = `${elapsedSec.toFixed(1)}s`;
  $('btn-manual-hit').disabled = true;
  $('btn-reveal').disabled = true;
  updateRulerTickStates(hit ? state.stepIdx : -1);
  updateHud();

  state.history.push({ item, hit, source, spoken, step, points, elapsedSec });

  const scaleLabel = step === 'original' ? '原图' : `${step}×${step}`;
  const statusEl = $('plaque-status');
  if (hit) {
    statusEl.textContent = `✓ ${scaleLabel}`;
    statusEl.classList.remove('is-missed');
  } else {
    statusEl.textContent = '已揭晓';
    statusEl.classList.add('is-missed');
  }

  $('plaque-points').textContent = hit ? `+${points}` : '0';
  $('plaque-title').textContent = item.title;
  $('plaque-subtitle').textContent = item.subtitle || item.titleEn || '';
  $('plaque-subtitle').hidden = !item.subtitle && !item.titleEn;

  renderEntropySvg(state.currentPyramid, hit ? step : null);

  const isLastRound = state.roundIdx >= state.queue.length - 1;
  $('btn-next-round').textContent = isLastRound ? '查看结果' : '下一题';
  $('btn-next-round').hidden = false;

  $('plaque-panel').hidden = false;
  syncRightRail();
}

function renderEntropySvg(pyramid, crackedStep) {
  const svg = $('entropy-svg');
  const curve = pyramid.entropyCurve || [];
  if (curve.length === 0) {
    svg.innerHTML = '';
    return;
  }

  const W = 300;
  const H = 96;
  const padL = 14;
  const padR = 14;
  const padT = 12;
  const padB = 22;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxBits = Math.max(4.2, ...curve.map((c) => c.bits)) * 1.08;
  const xFor = (i) => padL + (i / Math.max(1, curve.length - 1)) * plotW;
  const yFor = (bits) => padT + plotH - (bits / maxBits) * plotH;

  const points = curve.map((c, i) => [xFor(i), yFor(c.bits)]);
  const linePath = points.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${points[points.length - 1][0].toFixed(1)},${(padT + plotH).toFixed(1)} L${points[0][0].toFixed(1)},${(padT + plotH).toFixed(1)} Z`;

  const peak = pyramid.peakTransition;
  const peakIdx = curve.findIndex((c) => c === peak);

  let crackIdx = -1;
  if (typeof crackedStep === 'number') {
    crackIdx = curve.findIndex((c) => c.fromB === crackedStep);
    if (crackIdx < 0 && crackedStep === curve[curve.length - 1].toB) {
      crackIdx = curve.length - 1;
    }
  }

  let xLabels = '';
  curve.forEach((c, i) => {
    const x = xFor(i);
    xLabels += `<text x="${x.toFixed(1)}" y="${H - 5}" text-anchor="middle" fill="#7b7f88" font-size="9">${c.fromB}</text>`;
  });

  let crackMarker = '';
  if (crackIdx >= 0) {
    const [cx, cy] = points[crackIdx];
    crackMarker = `
      <line x1="${cx.toFixed(1)}" y1="${padT}" x2="${cx.toFixed(1)}" y2="${(padT + plotH).toFixed(1)}" stroke="#3ecf8e" stroke-width="1.5" stroke-dasharray="3,2"/>
      <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.2" fill="#3ecf8e" stroke="#101113" stroke-width="1.5"/>
    `;
  }

  let peakMarker = '';
  if (peakIdx >= 0) {
    const [px, py] = points[peakIdx];
    peakMarker = `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="3.6" fill="#d4af6a" stroke="#101113" stroke-width="1.4"/>`;
  }

  svg.innerHTML = `
    <defs>
      <linearGradient id="entGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#d4af6a" stop-opacity="0.28"/>
        <stop offset="100%" stop-color="#d4af6a" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
    <path d="${areaPath}" fill="url(#entGrad)"/>
    <path d="${linePath}" fill="none" stroke="#d4af6a" stroke-width="2" stroke-linejoin="round"/>
    ${peakMarker}
    ${crackMarker}
    ${xLabels}
  `;

  if (peak) {
    $('entropy-peak-label').textContent = `峰值 ${peak.fromB}→${peak.toB}`;
  }
}

function advanceRound() {
  if (state.roundIdx < state.queue.length - 1) {
    startRound(state.roundIdx + 1);
  } else {
    showSummary();
  }
}

function updateHud() {
  $('stage-round').textContent = `${state.roundIdx + 1} / ${state.queue.length}`;
  $('stage-score').textContent = state.totalScore.toLocaleString();
  const streakEl = $('stage-streak');
  if (state.streak >= 2) {
    streakEl.textContent = `×${state.streak}`;
    streakEl.hidden = false;
  } else {
    streakEl.hidden = true;
  }
}

// ---------- Summary ----------
function showSummary() {
  cancelRoundLoop();
  voice.stop();
  showView('summary');

  const hits = state.history.filter((h) => h.hit);
  $('sum-total-score').textContent = state.totalScore.toLocaleString();
  $('sum-hit-rate').textContent = `${hits.length} / ${state.history.length}`;

  const numericHits = hits.filter((h) => typeof h.step === 'number');
  if (numericHits.length > 0) {
    const avgLog2 =
      numericHits.reduce((acc, h) => acc + Math.log2(h.step), 0) / numericHits.length;
    const nearestPow2 = Math.pow(2, Math.round(avgLog2));
    $('sum-avg-scale').textContent = `${nearestPow2}×${nearestPow2}`;
    const best = numericHits.reduce((a, b) => (a.step < b.step ? a : b));
    $('sum-best-scale').textContent = `${best.step}×${best.step}`;
  } else if (hits.length > 0) {
    $('sum-avg-scale').textContent = '原图';
    $('sum-best-scale').textContent = '原图';
  } else {
    $('sum-avg-scale').textContent = '—';
    $('sum-best-scale').textContent = '—';
  }

  const gallery = $('summary-gallery');
  gallery.innerHTML = '';
  for (const h of state.history) {
    const card = document.createElement('article');
    card.className = 'summary-card';
    const scaleText = h.hit
      ? h.step === 'original' ? '原图' : `${h.step}×${h.step}`
      : '—';
    card.innerHTML = `
      <div class="summary-thumb">
        <img src="${h.item.image}" alt="${escapeHtml(h.item.title)}" loading="lazy" />
      </div>
      <div class="summary-card-body">
        <div class="summary-card-title">${escapeHtml(h.item.title)}</div>
        <div class="summary-card-meta">
          <span class="${h.hit ? 'summary-badge-hit' : ''}">${scaleText}</span>
          <span>${h.hit ? `+${h.points}` : '0'}</span>
        </div>
      </div>
    `;
    gallery.appendChild(card);
  }
}

// ---------- Voice & Live Feed ----------
function handleVoiceState({ state: vState, message }) {
  const pill = $('btn-mic-toggle');
  const txt = $('mic-status-text');
  pill.classList.remove('is-error');

  if (vState === 'listening') {
    pill.setAttribute('aria-pressed', 'true');
    txt.textContent = '聆听';
  } else if (vState === 'starting') {
    pill.setAttribute('aria-pressed', 'true');
    txt.textContent = '…';
  } else if (vState === 'denied' || vState === 'error' || vState === 'unsupported') {
    pill.setAttribute('aria-pressed', 'false');
    pill.classList.add('is-error');
    txt.textContent = '未就绪';
    if (message) setTranscriptDisplay(message, 'placeholder');
  } else {
    pill.setAttribute('aria-pressed', 'false');
    txt.textContent = '麦克风';
  }
}

function handleVoiceTranscript({ display, interim = '', final = '', alternatives = [] }) {
  if ($('view-stage').hidden) return;

  if (!state.resolved && !state.voiceLogVisible) {
    setTranscriptDisplay(display, '');
  }
  setVoiceLogInterim(interim);

  if (!state.resolved && state.currentTarget) {
    const res = matchAlternatives(alternatives, state.currentTarget);
    if (res.matched) {
      setVoiceLogInterim('');
      appendVoiceLogEntry({
        text: res.spoken || display,
        alternatives,
        hit: true,
      });
      resolveRound({
        hit: true,
        source: 'voice',
        spoken: res.spoken || display,
      });
      return;
    }
  }

  if (final && final.trim()) {
    appendVoiceLogEntry({
      text: final.trim(),
      alternatives,
      hit: false,
    });
  }
}

function syncRightRail() {
  const plaqueOpen = !$('plaque-panel').hidden;
  $('voice-log-panel').hidden = !state.voiceLogVisible;
  $('stage-rail').hidden = !plaqueOpen && !state.voiceLogVisible;
  $('btn-toggle-log').setAttribute('aria-pressed', String(state.voiceLogVisible));
  requestAnimationFrame(() => {
    if (state.currentPyramid && !$('view-stage').hidden) {
      layoutArtworkFrame(state.currentPyramid.aspectRatio);
      if (!state.resolved) renderCurrentStep(false);
    }
  });
}

function clearVoiceLog() {
  state.voiceLogCount = 0;
  $('voice-log-count').textContent = '0';
  $('voice-log-interim').hidden = true;
  $('voice-log-interim-text').textContent = '';
  $('voice-log-list').innerHTML = '<li class="voice-log-empty">—</li>';
}

function setVoiceLogInterim(text) {
  const clean = String(text || '').trim();
  const box = $('voice-log-interim');
  if (!clean) {
    box.hidden = true;
    $('voice-log-interim-text').textContent = '';
  } else {
    box.hidden = false;
    $('voice-log-interim-text').textContent = clean;
  }
}

function addVoiceLogSeparator(label) {
  const list = $('voice-log-list');
  const empty = list.querySelector('.voice-log-empty');
  if (empty) empty.remove();
  const li = document.createElement('li');
  li.className = 'voice-log-sep';
  li.textContent = label;
  list.prepend(li);
}

function appendVoiceLogEntry({ text, alternatives = [], hit = false }) {
  const list = $('voice-log-list');
  const empty = list.querySelector('.voice-log-empty');
  if (empty) empty.remove();

  const step = state.steps[state.stepIdx];
  const scaleLabel = step === 'original' ? '原图' : step ? `${step}×${step}` : '—';
  const otherAlts = alternatives
    .map((s) => s.trim())
    .filter((s) => s && s !== text)
    .slice(0, 3);

  const li = document.createElement('li');
  li.className = `voice-log-entry${hit ? ' is-hit' : ''}`;
  li.innerHTML = `
    <div class="voice-log-entry-row">
      <span class="voice-log-entry-text">${escapeHtml(text)}</span>
      <span class="voice-log-entry-meta">${hit ? `✓ ${scaleLabel}` : scaleLabel}</span>
    </div>
    ${otherAlts.length > 0 ? `<div class="voice-log-entry-alts">${escapeHtml(otherAlts.join(' / '))}</div>` : ''}
  `;

  list.prepend(li);
  state.voiceLogCount++;
  $('voice-log-count').textContent = String(state.voiceLogCount);

  while (list.children.length > 60) {
    list.lastElementChild?.remove();
  }
}

function handleVoiceLevel(level) {
  const bars = $('eq-bars').children;
  const multipliers = [0.65, 1.0, 0.85, 1.0, 0.55];
  for (let i = 0; i < bars.length; i++) {
    const h = Math.max(3, Math.round(3 + level * 10 * multipliers[i]));
    bars[i].style.height = `${h}px`;
  }
}

function setTranscriptDisplay(text, cls) {
  const el = $('transcript-text');
  el.textContent = text;
  el.className = `transcript-text ${cls}`.trim();
}

// ---------- Text Guess (IME-safe) ----------
function submitTextGuess() {
  const input = $('guess-input');
  const val = input.value.trim();
  if (!val || state.resolved || !state.currentTarget) return;

  const res = matchSinglePhrase(val, state.currentTarget);
  appendVoiceLogEntry({ text: val, hit: res.matched });
  if (res.matched) {
    input.value = '';
    resolveRound({ hit: true, source: 'text', spoken: val });
  } else {
    input.select();
  }
}

// ---------- Custom Pack ----------
function stripFileNameToTitle(filename) {
  return filename.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
}

function addCustomFiles(fileList) {
  const files = Array.from(fileList || []).filter((f) => f.type.startsWith('image/'));
  for (const file of files) {
    const url = URL.createObjectURL(file);
    const title = stripFileNameToTitle(file.name) || '未命名';
    state.pendingCustomItems.push({
      id: `custom-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      title,
      aliasesText: '',
      image: url,
    });
  }
  renderCustomItemsList();
}

function renderCustomItemsList() {
  const list = $('custom-items-list');
  list.innerHTML = '';

  state.pendingCustomItems.forEach((it, idx) => {
    const row = document.createElement('div');
    row.className = 'custom-item-row';
    row.innerHTML = `
      <img src="${it.image}" alt="" />
      <input type="text" class="ci-title" value="${escapeHtml(it.title)}" placeholder="答案" aria-label="答案" />
      <input type="text" class="ci-aliases" value="${escapeHtml(it.aliasesText)}" placeholder="别名（逗号分隔）" aria-label="别名" />
      <button type="button" class="btn btn-icon ci-del" aria-label="移除">✕</button>
    `;
    row.querySelector('.ci-title').addEventListener('input', (e) => { it.title = e.target.value; });
    row.querySelector('.ci-aliases').addEventListener('input', (e) => { it.aliasesText = e.target.value; });
    row.querySelector('.ci-del').addEventListener('click', () => {
      URL.revokeObjectURL(it.image);
      state.pendingCustomItems.splice(idx, 1);
      renderCustomItemsList();
    });
    list.appendChild(row);
  });

  const count = state.pendingCustomItems.length;
  $('custom-count-hint').textContent = `${count} 张`;
  $('btn-save-custom').disabled = count === 0;
}

function commitCustomPack() {
  if (state.pendingCustomItems.length === 0) return;
  state.customPacksCount++;
  const packId = `custom-${state.customPacksCount}`;
  const packName = $('custom-pack-name').value.trim() || `自定义 ${state.customPacksCount}`;

  state.categories.push({ id: packId, name: packName, nameEn: 'Custom', icon: '📁' });
  for (const it of state.pendingCustomItems) {
    const title = it.title.trim() || '未命名';
    const extraAliases = it.aliasesText.split(/[,，、;；]/).map((s) => s.trim()).filter(Boolean);
    state.items.push({
      id: it.id,
      category: packId,
      title,
      titleEn: '',
      subtitle: packName,
      aliases: [title, ...extraAliases],
      image: it.image,
    });
  }

  state.pendingCustomItems = [];
  renderCustomItemsList();
  state.selectedCategory = packId;
  renderCategoryGrid();
  updateLobbyState();
  $('dialog-custom').close();
}

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

// ---------- Events ----------
function bindEvents() {
  $('btn-start-voice').addEventListener('click', () => startSession({ withVoice: true }));

  const confirmDialog = $('dialog-answers-confirm');
  $('btn-open-answers').addEventListener('click', () => {
    const cat = state.categories.find((c) => c.id === state.selectedCategory);
    const count = getItemsForCategory(state.selectedCategory).length;
    $('answers-confirm-title').textContent = `查看「${cat ? cat.name : ''}」答案？`;
    $('answers-confirm-desc').textContent = `将展示该类别全部 ${count} 张原图与标签，可能提前剧透题目。`;
    confirmDialog.returnValue = '';
    confirmDialog.showModal();
  });
  confirmDialog.addEventListener('close', () => {
    const val = confirmDialog.returnValue;
    confirmDialog.returnValue = '';
    if (val === 'confirm') {
      showAnswersView();
    }
  });
  $('btn-answers-back').addEventListener('click', () => showView('lobby'));

  $('btn-back-lobby').addEventListener('click', () => {
    cancelRoundLoop();
    voice.stop();
    showView('lobby');
  });

  $('btn-mic-toggle').addEventListener('click', () => {
    if (voice.active) voice.stop();
    else voice.start();
  });

  $('btn-pause').addEventListener('click', togglePause);
  $('btn-step-prev').addEventListener('click', () => manualStep(-1));
  $('btn-step-next').addEventListener('click', () => manualStep(1));
  $('btn-manual-hit').addEventListener('click', () => resolveRound({ hit: true, source: 'manual' }));
  $('btn-reveal').addEventListener('click', () => resolveRound({ hit: false, source: 'reveal' }));
  $('btn-next-round').addEventListener('click', advanceRound);

  $('btn-toggle-log').addEventListener('click', () => {
    state.voiceLogVisible = !state.voiceLogVisible;
    syncRightRail();
  });

  $('btn-clear-log').addEventListener('click', clearVoiceLog);

  $('btn-toggle-sound').addEventListener('click', () => {
    sound.enabled = !sound.enabled;
    const btn = $('btn-toggle-sound');
    btn.setAttribute('aria-pressed', String(sound.enabled));
    btn.style.opacity = sound.enabled ? '1' : '0.4';
  });

  $('btn-toggle-fullscreen').addEventListener('click', () => {
    if (!document.fullscreenElement) document.documentElement.requestFullscreen?.().catch(() => {});
    else document.exitFullscreen?.().catch(() => {});
  });

  const guessForm = $('guess-form');
  const guessInput = $('guess-input');
  guessForm.addEventListener('submit', (e) => {
    e.preventDefault();
    submitTextGuess();
  });
  guessInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      if (e.isComposing || e.keyCode === 229) return;
      guessForm.requestSubmit();
    }
  });

  $('btn-summary-lobby').addEventListener('click', () => showView('lobby'));
  $('btn-summary-replay').addEventListener('click', () =>
    startSession({ withVoice: isSpeechSupported() }),
  );

  window.addEventListener('keydown', (e) => {
    if ($('view-stage').hidden) return;
    if (document.querySelector('dialog[open]')) return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

    if (e.code === 'Space') {
      e.preventDefault();
      togglePause();
    } else if (e.key === 'ArrowLeft') {
      e.preventDefault();
      manualStep(-1);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      manualStep(1);
    } else if (e.key === 'r' || e.key === 'R') {
      e.preventDefault();
      resolveRound({ hit: false, source: 'reveal' });
    } else if (e.key === 'h' || e.key === 'H') {
      e.preventDefault();
      resolveRound({ hit: true, source: 'manual' });
    } else if ((e.key === 'Enter' || e.key === 'n' || e.key === 'N') && state.resolved) {
      e.preventDefault();
      advanceRound();
    } else if (e.key === 'f' || e.key === 'F') {
      e.preventDefault();
      $('btn-toggle-fullscreen').click();
    }
  });

  let resizeRaf = null;
  window.addEventListener('resize', () => {
    if ($('view-stage').hidden || !state.currentPyramid) return;
    if (resizeRaf) cancelAnimationFrame(resizeRaf);
    resizeRaf = requestAnimationFrame(() => {
      layoutArtworkFrame(state.currentPyramid.aspectRatio);
      if (!state.resolved) renderCurrentStep(false);
    });
  });

  if (!isSpeechSupported()) {
    const note = $('lobby-mic-note');
    note.textContent = '当前浏览器不支持语音识别，建议使用 Chrome / Edge';
    note.hidden = false;
  }
}

setupDialogFallbacks();
bindEvents();
initCatalog().catch((err) => {
  const note = $('lobby-mic-note');
  note.textContent = err.message;
  note.hidden = false;
});
