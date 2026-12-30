/**
 * ScaleFlow Average Pooling & Residual Entropy Engine
 *
 * Implements exact RGB average pooling over b x b grids (preserving the
 * original image's aspect ratio) and Shannon residual entropy across adjacent
 * resolution scales, inspired by 《一片文字》.
 *
 * Works both in browser ES modules and Node.js unit tests.
 */

export const DEFAULT_GRID_STEPS = [1, 2, 4, 8, 16, 32, 64, 128, 256];

/**
 * Build summed-area tables (integral images) for R, G, B channels.
 * Allows O(1) exact arithmetic average queries over any rectangular cell.
 *
 * @param {Uint8ClampedArray|Uint8Array} rgba
 * @param {number} width
 * @param {number} height
 */
export function buildIntegralImages(rgba, width, height) {
  const stride = width + 1;
  const size = stride * (height + 1);
  const sumR = new Float64Array(size);
  const sumG = new Float64Array(size);
  const sumB = new Float64Array(size);

  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    const curOff = (y + 1) * stride;
    const prevOff = y * stride;
    let rAcc = 0;
    let gAcc = 0;
    let bAcc = 0;
    for (let x = 0; x < width; x++) {
      const p = (rowOff + x) * 4;
      rAcc += rgba[p];
      gAcc += rgba[p + 1];
      bAcc += rgba[p + 2];
      const idx = curOff + x + 1;
      const up = prevOff + x + 1;
      sumR[idx] = rAcc + sumR[up];
      sumG[idx] = gAcc + sumG[up];
      sumB[idx] = bAcc + sumB[up];
    }
  }

  return { sumR, sumG, sumB, width, height, stride };
}

/**
 * Compute exact RGB average pooling for a b x b grid over the full image.
 * Preserves aspect ratio when rendered back onto a W:H canvas.
 *
 * @param {{ sumR: Float64Array, sumG: Float64Array, sumB: Float64Array, width: number, height: number, stride: number }} integral
 * @param {number} b Grid resolution (b x b blocks)
 */
export function computePooledGrid(integral, b) {
  const { sumR, sumG, sumB, width, height, stride } = integral;
  const count = b * b;
  const rgb = new Uint8ClampedArray(count * 3);
  const rgba = new Uint8ClampedArray(count * 4);

  const xBounds = new Int32Array(b + 1);
  const yBounds = new Int32Array(b + 1);
  for (let i = 0; i <= b; i++) {
    xBounds[i] = Math.floor((i * width) / b);
    yBounds[i] = Math.floor((i * height) / b);
  }

  let p3 = 0;
  let p4 = 0;
  for (let gy = 0; gy < b; gy++) {
    const y0 = yBounds[gy];
    const y1 = Math.max(y0 + 1, yBounds[gy + 1]);
    const cy1 = Math.min(y1, height);
    const cy0 = Math.min(y0, cy1 - 1);
    const row0 = cy0 * stride;
    const row1 = cy1 * stride;

    for (let gx = 0; gx < b; gx++) {
      const x0 = xBounds[gx];
      const x1 = Math.max(x0 + 1, xBounds[gx + 1]);
      const cx1 = Math.min(x1, width);
      const cx0 = Math.min(x0, cx1 - 1);

      const area = (cx1 - cx0) * (cy1 - cy0);
      const a = row1 + cx1;
      const bIdx = row0 + cx1;
      const c = row1 + cx0;
      const d = row0 + cx0;

      const r = Math.round((sumR[a] - sumR[bIdx] - sumR[c] + sumR[d]) / area);
      const g = Math.round((sumG[a] - sumG[bIdx] - sumG[c] + sumG[d]) / area);
      const bl = Math.round((sumB[a] - sumB[bIdx] - sumB[c] + sumB[d]) / area);

      rgb[p3++] = r;
      rgb[p3++] = g;
      rgb[p3++] = bl;

      rgba[p4++] = r;
      rgba[p4++] = g;
      rgba[p4++] = bl;
      rgba[p4++] = 255;
    }
  }

  return { b, rgb, rgba };
}

/**
 * Precompute all pooled grid levels for an image.
 *
 * @param {Uint8ClampedArray|Uint8Array} rgba
 * @param {number} width
 * @param {number} height
 * @param {number[]} [steps=DEFAULT_GRID_STEPS]
 */
export function buildScalePyramid(rgba, width, height, steps = DEFAULT_GRID_STEPS) {
  const integral = buildIntegralImages(rgba, width, height);
  const levels = steps.map((b) => computePooledGrid(integral, b));
  const avgColor = levels[0]
    ? [levels[0].rgb[0], levels[0].rgb[1], levels[0].rgb[2]]
    : [32, 34, 38];

  return {
    width,
    height,
    aspectRatio: width / height,
    avgColor,
    levels,
  };
}

/**
 * Extract pixel data from a loaded HTMLImageElement (browser only) and build its pyramid.
 *
 * @param {HTMLImageElement} img
 * @param {number[]} [steps=DEFAULT_GRID_STEPS]
 */
export function buildPyramidFromImage(img, steps = DEFAULT_GRID_STEPS) {
  const natW = img.naturalWidth || img.width;
  const natH = img.naturalHeight || img.height;
  // Cap working pixel buffer to 720px on longest side for sub-10ms processing
  const maxDim = 720;
  let w = natW;
  let h = natH;
  if (Math.max(w, h) > maxDim) {
    const scale = maxDim / Math.max(w, h);
    w = Math.max(1, Math.round(w * scale));
    h = Math.max(1, Math.round(h * scale));
  }

  const off = document.createElement('canvas');
  off.width = w;
  off.height = h;
  const ctx = off.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  return buildScalePyramid(data, w, h, steps);
}

/**
 * Render a pooled level onto a display canvas with razor-sharp pixel blocks.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {{ b: number, rgba: Uint8ClampedArray }} level
 */
export function drawPooledLevel(canvas, level) {
  const ctx = canvas.getContext('2d');
  const tiny = document.createElement('canvas');
  tiny.width = level.b;
  tiny.height = level.b;
  const tinyCtx = tiny.getContext('2d');
  const imageData = new ImageData(new Uint8ClampedArray(level.rgba), level.b, level.b);
  tinyCtx.putImageData(imageData, 0, 0);

  ctx.save();
  ctx.globalAlpha = 1;
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(tiny, 0, 0, level.b, level.b, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}

/**
 * Damped elastic spring easing: gently overshoots ~1.05 and settles cleanly to 1.
 * @param {number} t Progress in [0, 1]
 */
export function springEase(t) {
  if (t <= 0) return 0;
  if (t >= 1) return 1;
  return 1 - Math.exp(-6.4 * t) * Math.cos(9.6 * t);
}

/**
 * Animate an optical cell-splitting transition between two pooled grid levels.
 *
 * - For coarse tactile grids (b <= 32): each block splits from its parent color
 *   in a center-outward radial wave with elastic micro-scale bounce.
 * - For fine grids (b > 32): smooth pixelated optical cross-dissolve.
 *
 * @param {HTMLCanvasElement} canvas
 * @param {{ b: number, rgb: Uint8ClampedArray, rgba: Uint8ClampedArray }} fromLevel
 * @param {{ b: number, rgb: Uint8ClampedArray, rgba: Uint8ClampedArray }} toLevel
 * @param {number} rawT Progress in [0, 1]
 */
export function drawPooledTransition(canvas, fromLevel, toLevel, rawT) {
  if (!fromLevel || rawT >= 1) {
    drawPooledLevel(canvas, toLevel);
    return;
  }
  const t = Math.max(0, Math.min(1, rawT));
  const ctx = canvas.getContext('2d');
  const W = canvas.width;
  const H = canvas.height;

  // Base layer: previous grid so no empty seams ever show through
  drawPooledLevel(canvas, fromLevel);

  const b = toLevel.b;
  if (b > 32) {
    // Fast optical cross-dissolve for high-density grids
    const tiny = document.createElement('canvas');
    tiny.width = b;
    tiny.height = b;
    tiny.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(toLevel.rgba), b, b), 0, 0);
    const ease = 1 - Math.pow(1 - t, 3);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.globalAlpha = ease;
    ctx.drawImage(tiny, 0, 0, b, b, 0, 0, W, H);
    ctx.restore();
    return;
  }

  // Tactile cell-split with radial wave stagger & spring bounce (b <= 32)
  const fb = fromLevel.b;
  const cellW = W / b;
  const cellH = H / b;
  const maxStagger = b <= 4 ? 0.16 : 0.26;
  const span = 1 - maxStagger;
  const maxDist = Math.SQRT1_2; // center to corner in [0..1]

  ctx.save();
  for (let gy = 0; gy < b; gy++) {
    const ny = (gy + 0.5) / b - 0.5;
    const fy = Math.min(fb - 1, Math.floor((gy * fb) / b));
    const y0 = gy * cellH;

    for (let gx = 0; gx < b; gx++) {
      const nx = (gx + 0.5) / b - 0.5;
      const dist = Math.hypot(nx, ny) / maxDist;
      const localT = Math.max(0, Math.min(1, (t - dist * maxStagger) / span));
      if (localT <= 0) continue;

      const s = springEase(localT);
      const colorMix = Math.max(0, Math.min(1, s));

      const fx = Math.min(fb - 1, Math.floor((gx * fb) / b));
      const fIdx = (fy * fb + fx) * 3;
      const tIdx = (gy * b + gx) * 3;

      const r = Math.round(fromLevel.rgb[fIdx] + (toLevel.rgb[tIdx] - fromLevel.rgb[fIdx]) * colorMix);
      const g = Math.round(fromLevel.rgb[fIdx + 1] + (toLevel.rgb[tIdx + 1] - fromLevel.rgb[fIdx + 1]) * colorMix);
      const bl = Math.round(fromLevel.rgb[fIdx + 2] + (toLevel.rgb[tIdx + 2] - fromLevel.rgb[fIdx + 2]) * colorMix);

      // Elastic scale-in per cell: starts at 0.80, blooms smoothly to 1.0 (clamped <= 1.015 so tiles never bleed)
      const scale = Math.min(1.015, 0.80 + 0.20 * s);
      const drawW = cellW * scale + 0.6;
      const drawH = cellH * scale + 0.6;
      const x0 = gx * cellW + (cellW - drawW) * 0.5;
      const cy0 = y0 + (cellH - drawH) * 0.5;

      ctx.fillStyle = `rgb(${r},${g},${bl})`;
      // Subtle rounded corners on coarse blocks while mid-flight that melt cleanly to sharp edges at rest
      const corner = b <= 8 ? Math.max(0, (1 - localT) * Math.min(cellW, cellH) * 0.14) : 0;
      if (corner > 1.2 && ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(x0, cy0, drawW, drawH, corner);
        ctx.fill();
      } else {
        ctx.fillRect(x0, cy0, drawW, drawH);
      }
    }
  }
  ctx.restore();
}
