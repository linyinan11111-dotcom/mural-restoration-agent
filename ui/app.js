const $ = (id) => document.getElementById(id);

const state = {
  bridge: null,
  data: null,
  mode: 'original',
  images: {},
  brush: { key: 'dense_pits', color: '#14b496', size: 18, eraser: false },
  paintDirty: false,
  eraseDirty: false,
  awaitingPaintMerge: false,
  painting: false,
  display: { x: 0, y: 0, w: 0, h: 0, scale: 1 },
  natural: { w: 0, h: 0 },
  compare: 50,
};

function toast(message) {
  $('status-text').textContent = message || '';
}

function setProgress(message, pct) {
  $('progress-fill').style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (message) toast(message);
}

function loadImage(url) {
  return new Promise((resolve, reject) => {
    if (!url) return resolve(null);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = url + (url.includes('?') ? '&' : '?') + 't=' + Date.now();
  });
}

async function hydrateImages(files) {
  const keys = ['original', 'current', 'damage_color', 'damage_overlay', 'restored', 'enhanced', 'diff_restored', 'diff_enhanced', 'diff_vs_previous'];
  const next = { ...state.images };
  await Promise.all(keys.map(async (key) => {
    if (files && files[key]) next[key] = await loadImage(files[key]);
  }));
  state.images = next;
  const base = next.original;
  if (base) {
    state.natural = { w: base.naturalWidth, h: base.naturalHeight };
    $('empty').hidden = true;
    ensurePaintCanvas();
  }
}

function resultImage() {
  return state.images.current || state.images.enhanced || state.images.restored || null;
}

function visibleImage() {
  const imgs = state.images;
  switch (state.mode) {
    case 'damage': return imgs.damage_color || imgs.original;
    case 'overlay': return imgs.damage_overlay || imgs.original;
    case 'result': return resultImage() || imgs.original;
    case 'diff': return imgs.diff_vs_previous || imgs.diff_enhanced || imgs.diff_restored || imgs.original;
    default: return imgs.original;
  }
}

function fitRect(nw, nh, vw, vh) {
  const scale = Math.min(vw / nw, vh / nh);
  const w = Math.max(1, Math.round(nw * scale));
  const h = Math.max(1, Math.round(nh * scale));
  const x = Math.round((vw - w) / 2);
  const y = Math.round((vh - h) / 2);
  return { x, y, w, h, scale };
}

function layoutCanvases() {
  const viewport = $('viewport');
  const wrap = $('canvas-wrap');
  const view = $('view');
  const paint = $('paint');
  const nw = state.natural.w || 1;
  const nh = state.natural.h || 1;
  const rect = viewport.getBoundingClientRect();
  const pad = 16;
  const fitted = fitRect(nw, nh, Math.max(40, rect.width - pad), Math.max(40, rect.height - pad));
  state.display = fitted;
  if (view.width !== fitted.w || view.height !== fitted.h) {
    view.width = fitted.w;
    view.height = fitted.h;
  }
  if (paint.width !== fitted.w || paint.height !== fitted.h) {
    paint.width = fitted.w;
    paint.height = fitted.h;
  }
  view.style.width = paint.style.width = fitted.w + 'px';
  view.style.height = paint.style.height = fitted.h + 'px';
  wrap.style.width = '100%';
  wrap.style.height = '100%';
}

function redrawPaintOverlay() {
  const paint = $('paint');
  if (!paint) return;
  const ctx = paint.getContext('2d');
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, paint.width, paint.height);
  const canPaint = ['damage', 'overlay', 'original', 'result'].includes(state.mode);
  if (!canPaint) return;
  if (state.paintFull && state.paintFull.width) {
    ctx.drawImage(state.paintFull, 0, 0, paint.width, paint.height);
  }
  if (state.paintErase && state.paintErase.width) {
    const tmp = document.createElement('canvas');
    tmp.width = paint.width;
    tmp.height = paint.height;
    const tctx = tmp.getContext('2d');
    tctx.drawImage(state.paintErase, 0, 0, tmp.width, tmp.height);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = 'rgba(0, 0, 0, 0.72)';
    tctx.fillRect(0, 0, tmp.width, tmp.height);
    ctx.drawImage(tmp, 0, 0);
  }
}

function draw() {
  const original = state.images.original;
  if (!original) return;
  layoutCanvases();
  const view = $('view');
  const ctx = view.getContext('2d');
  ctx.clearRect(0, 0, view.width, view.height);
  if (state.mode === 'compare' && resultImage()) {
    const result = resultImage();
    const ratio = state.compare / 100;
    const cut = Math.round(view.width * ratio);
    ctx.drawImage(original, 0, 0, original.naturalWidth, original.naturalHeight, 0, 0, view.width, view.height);
    ctx.save();
    ctx.beginPath();
    ctx.rect(cut, 0, view.width - cut, view.height);
    ctx.clip();
    ctx.drawImage(result, 0, 0, result.naturalWidth, result.naturalHeight, 0, 0, view.width, view.height);
    ctx.restore();
    const swipe = $('swipe');
    swipe.hidden = false;
    const wrap = $('canvas-wrap').getBoundingClientRect();
    const canvasBox = view.getBoundingClientRect();
    swipe.style.left = (canvasBox.left - wrap.left + cut) + 'px';
    swipe.style.top = (canvasBox.top - wrap.top) + 'px';
    swipe.style.height = view.height + 'px';
  } else {
    $('swipe').hidden = true;
    const img = visibleImage();
    if (img) ctx.drawImage(img, 0, 0, img.naturalWidth, img.naturalHeight, 0, 0, view.width, view.height);
  }
  const canPaint = ['damage', 'overlay', 'original', 'result'].includes(state.mode);
  $('paint').classList.toggle('drawing', canPaint);
  redrawPaintOverlay();
}

function ensureLayer(name) {
  if (!state[name]) state[name] = document.createElement('canvas');
  if (state.natural.w && (state[name].width !== state.natural.w || state[name].height !== state.natural.h)) {
    state[name].width = state.natural.w;
    state[name].height = state.natural.h;
  }
  return state[name];
}

function ensurePaintCanvas() {
  ensureLayer('paintFull');
  ensureLayer('paintErase');
}

function imageCoords(event) {
  const box = $('view').getBoundingClientRect();
  const x = (event.clientX - box.left) / box.width * state.natural.w;
  const y = (event.clientY - box.top) / box.height * state.natural.h;
  return { x, y };
}

function stampCircle(ctx, x, y, radius, color, op) {
  ctx.save();
  ctx.globalCompositeOperation = op;
  ctx.beginPath();
  ctx.fillStyle = color;
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function stampBrush(x, y) {
  ensurePaintCanvas();
  const r = state.brush.size / 2;
  if (state.brush.eraser) {
    stampCircle(state.paintFull.getContext('2d'), x, y, r, '#000', 'destination-out');
    stampCircle(state.paintErase.getContext('2d'), x, y, r, '#fff', 'source-over');
    state.eraseDirty = true;
  } else {
    stampCircle(state.paintFull.getContext('2d'), x, y, r, state.brush.color, 'source-over');
    stampCircle(state.paintErase.getContext('2d'), x, y, r, '#000', 'destination-out');
    state.paintDirty = true;
  }
  redrawPaintOverlay();
}

function bindPaint() {
  const paint = $('paint');
  paint.addEventListener('pointerdown', (event) => {
    if (!$('paint').classList.contains('drawing')) return;
    state.painting = true;
    paint.setPointerCapture(event.pointerId);
    const pt = imageCoords(event);
    stampBrush(pt.x, pt.y);
    state.last = pt;
  });
  paint.addEventListener('pointermove', (event) => {
    if (!state.painting) return;
    const pt = imageCoords(event);
    const steps = Math.max(1, Math.hypot(pt.x - state.last.x, pt.y - state.last.y) / 4);
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      stampBrush(state.last.x + (pt.x - state.last.x) * t, state.last.y + (pt.y - state.last.y) * t);
    }
    state.last = pt;
  });
  const stop = () => { state.painting = false; };
  paint.addEventListener('pointerup', stop);
  paint.addEventListener('pointercancel', stop);
}

function renderLegend(items) {
  const root = $('legend');
  const types = $('brush-types');
  root.innerHTML = '';
  types.innerHTML = '';
  (items || []).forEach((item) => {
    const span = document.createElement('span');
    span.innerHTML = `<i style="background:${item.color}"></i>${item.name}`;
    root.appendChild(span);
    if (item.key === 'none') return;
    const btn = document.createElement('button');
    btn.innerHTML = `<span class="swatch" style="background:${item.color}"></span>${item.name}`;
    if (item.key === state.brush.key && !state.brush.eraser) btn.classList.add('active');
    btn.addEventListener('click', () => {
      state.brush.key = item.key;
      state.brush.color = item.color;
      state.brush.eraser = false;
      renderLegend(items);
    });
    types.appendChild(btn);
  });
}

function renderAdvice(data) {
  const plan = data.plan || {};
  const advice = data.color_advice || {};
  const lines = [];
  if (plan.evaluation) lines.push(plan.evaluation);
  if (plan.steps_text && plan.steps_text.length) lines.push(plan.steps_text.join('\n'));
  else if (advice.note) lines.push(advice.note);
  if (plan.color && plan.color.note) lines.push(plan.color.note);
  if (plan.warnings && plan.warnings.length) lines.push(plan.warnings.join('\n'));
  if (data.detect_meta && data.detect_meta.vision_error) lines.push(data.detect_meta.vision_error);
  if (data.restore_meta && data.restore_meta.api_fallback) lines.push(data.restore_meta.api_fallback);
  if (!lines.length) {
    const stats = data.stats || {};
    const parts = Object.values(stats).map((s) => `${s.name} ${(s.fraction * 100).toFixed(2)}%`);
    $('advice').textContent = parts.length ? ('已识别：' + parts.join('，') + '。可生成修复建议。') : '识别缺损后，这里会给出分类修复流程和色彩增强建议。';
    return;
  }
  $('advice').textContent = lines.join('\n\n');
  if (advice.strength != null) {
    $('color-strength').value = Math.round(advice.strength * 100);
    $('color-strength-val').textContent = Number(advice.strength).toFixed(2);
  }
  if (plan.color && plan.color.strength != null) {
    $('color-strength').value = Math.round(plan.color.strength * 100);
    $('color-strength-val').textContent = Number(plan.color.strength).toFixed(2);
  }
  $('color-hint').textContent = (advice.note || plan.color?.note || '对照片做数字色彩增强，不是历史色彩还原。');
}

function setMode(mode) {
  state.mode = mode;
  document.querySelectorAll('#modes button').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.mode === mode);
  });
  $('compare-tools').hidden = mode !== 'compare';
  draw();
}

async function applyState(raw) {
  const data = typeof raw === 'string' ? JSON.parse(raw) : raw;
  state.data = data;
  await hydrateImages(data.files || {});
  renderLegend(data.legend || []);
  renderAdvice(data);
  const status = data.settings || {};
  $('api-status').textContent = status.deepseek_ready
    ? `DeepSeek 已配置。视觉模型 ${status.deepseek_vision_model}（只出文本，不能生图）。`
    : '尚未配置 DeepSeek key。本地检测、分类修复、色彩增强和拖动对比仍可使用。';
  const cycle = Number(data.cycle || 0);
  const src = cycle === 0 ? '最初原图' : `第 ${cycle} 轮修复后的当前图`;
  const undo = data.can_undo ? '可以「撤销上一步」回到上一轮。' : '';
  const next = data.labels_applied
    ? `再点「识别当前图」或「一键修复」，会在当前结果上开始第 ${cycle + 1} 轮。`
    : (data.has_labels ? '当前缺损图尚未用于修复，可先看建议再修复。' : '可先识别当前图上的缺损。');
  $('round-status').textContent = `已完成 ${cycle} 轮修复。下一次识别对象：${src}。拖动对比始终对照最初原图。${next}${undo}`;
  updateAutoStatus(data);
  if (!data.has_image) {
    $('empty').hidden = false;
  }
  if (state.awaitingPaintMerge) {
    state.awaitingPaintMerge = false;
    clearPaint();
    if (!['damage', 'overlay'].includes(state.mode)) {
      state.mode = 'damage';
      document.querySelectorAll('#modes button').forEach((btn) => {
        btn.classList.toggle('active', btn.dataset.mode === 'damage');
      });
      if ($('compare-tools')) $('compare-tools').hidden = true;
    }
  }
  draw();
}

const AUTO_ROUNDS_MIN = 1;
const AUTO_ROUNDS_MAX = 20;
const AUTO_ROUNDS_DEFAULT = 10;

function autoIterateLabel(n) {
  return `AI 自动修复 ${n} 次`;
}

function syncAutoIterateCopy(n) {
  const rounds = n || AUTO_ROUNDS_DEFAULT;
  const hint = $('auto-iterate-hint');
  if (hint) {
    hint.textContent = `一键连续跑 ${rounds} 轮「API 视觉识别 + 本机模型修复」，中间不用手画，也不用每轮确认。DeepSeek 只负责看图和建议，不能生成修补像素；每轮像素修补仍走本机路由（壁画纹理网 / LaMa / NS 等）。某轮 API 失败会提示并回退本地识别，然后继续。色彩增强默认只在所选轮次的最后一轮（第 ${rounds} 轮）做。可随时停止，也可撤销或恢复最初原图。`;
  }
  const btn = $('btn-auto-10');
  if (btn) btn.textContent = autoIterateLabel(rounds);
}

function chosenOrDefaultRounds() {
  const input = $('auto-rounds');
  const raw = input ? String(input.value).trim() : '';
  if (raw === '') return AUTO_ROUNDS_DEFAULT;
  const n = parseInt(raw, 10);
  if (!Number.isFinite(n) || n < AUTO_ROUNDS_MIN) return AUTO_ROUNDS_DEFAULT;
  return Math.min(AUTO_ROUNDS_MAX, n);
}

/** Read and normalize the round-count control. Returns a valid N, or null if rejected (< 1). */
function readAutoRounds({ notifyInvalid = false } = {}) {
  const input = $('auto-rounds');
  const raw = input ? String(input.value).trim() : '';
  if (raw === '') {
    if (input) input.value = String(AUTO_ROUNDS_DEFAULT);
    syncAutoIterateCopy(AUTO_ROUNDS_DEFAULT);
    if (notifyInvalid) toast('未填写轮次，将按默认 10 次开始。');
    return AUTO_ROUNDS_DEFAULT;
  }
  if (!/^-?\d+$/.test(raw)) {
    if (input) input.value = String(AUTO_ROUNDS_DEFAULT);
    syncAutoIterateCopy(AUTO_ROUNDS_DEFAULT);
    if (notifyInvalid) toast('请输入 1 到 20 的整数轮次，已改回默认 10。');
    return AUTO_ROUNDS_DEFAULT;
  }
  const n = parseInt(raw, 10);
  if (n < AUTO_ROUNDS_MIN) {
    if (notifyInvalid) toast('轮次至少为 1，请重新填写后再开始。');
    return null;
  }
  if (n > AUTO_ROUNDS_MAX) {
    if (input) input.value = String(AUTO_ROUNDS_MAX);
    syncAutoIterateCopy(AUTO_ROUNDS_MAX);
    if (notifyInvalid) toast('轮次最多 20，已改为 20，以免一次跑太久。');
    return AUTO_ROUNDS_MAX;
  }
  if (input) input.value = String(n);
  syncAutoIterateCopy(n);
  return n;
}

function updateAutoStatus(data) {
  const box = $('auto-status');
  if (!box) return;
  const auto = data.auto_iterate || {};
  const running = !!auto.active;
  setAutoRunning(running);
  const n = auto.total || chosenOrDefaultRounds();
  if (running) {
    const i = auto.round || 0;
    box.textContent = auto.status || `AI 自动修复进行中：${i}/${n}。`;
    return;
  }
  if (auto.cancelled) {
    box.textContent = auto.status || '自动修复已停止。';
    return;
  }
  if (auto.status) {
    box.textContent = auto.status;
    return;
  }
  if (!data.has_image) {
    box.textContent = `请先打开一张图像，再开始 AI 自动修复 ${n} 次。`;
    return;
  }
  box.textContent = `尚未开始自动修复。点按钮后将连续跑 ${n} 轮 API 识别 + 本机修复；色彩增强默认只在所选轮次的最后一轮（第 ${n} 轮）。`;
}

function setAutoRunning(running) {
  const start = $('btn-auto-10');
  const stop = $('btn-auto-stop');
  const rounds = $('auto-rounds');
  if (start) start.disabled = !!running;
  if (stop) stop.disabled = !running;
  if (rounds) rounds.disabled = !!running;
}

function startAutoIterate() {
  if (!state.bridge) return;
  const hasImage = !!(state.data && state.data.has_image) || !!state.images.original;
  const preview = chosenOrDefaultRounds();
  if (!hasImage) {
    toast(`请先打开一张图像，再开始「AI 自动修复 ${preview} 次」。`);
    const box = $('auto-status');
    if (box) box.textContent = '还没有打开图像。请先点「打开图像」或「示例坐佛图」。';
    return;
  }
  const n = readAutoRounds({ notifyInvalid: true });
  if (n == null) return;
  if (!mergePaintIfDirty()) return;
  setAutoRunning(true);
  if ($('auto-status')) $('auto-status').textContent = `准备开始：第 1/${n} 轮…`;
  setMode('result');
  state.bridge.autoIterate(n);
}

function layerToDataUrl(canvas, { invertWhite = false } = {}) {
  const out = document.createElement('canvas');
  out.width = state.natural.w || canvas.width;
  out.height = state.natural.h || canvas.height;
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, out.width, out.height);
  if (!canvas) return out.toDataURL('image/png');
  if (invertWhite) {
    const tmp = document.createElement('canvas');
    tmp.width = out.width;
    tmp.height = out.height;
    const tctx = tmp.getContext('2d');
    tctx.drawImage(canvas, 0, 0);
    tctx.globalCompositeOperation = 'source-in';
    tctx.fillStyle = '#fff';
    tctx.fillRect(0, 0, tmp.width, tmp.height);
    ctx.drawImage(tmp, 0, 0);
  } else {
    ctx.drawImage(canvas, 0, 0);
  }
  return out.toDataURL('image/png');
}

function exportStrokeMap() {
  ensurePaintCanvas();
  // Only the new class strokes, composited on black. Do not send the existing damage map.
  return layerToDataUrl(state.paintFull);
}

function exportEraseMask() {
  ensurePaintCanvas();
  return layerToDataUrl(state.paintErase, { invertWhite: true });
}

function clearPaint() {
  ensurePaintCanvas();
  if (state.paintFull) {
    state.paintFull.getContext('2d').clearRect(0, 0, state.paintFull.width, state.paintFull.height);
  }
  if (state.paintErase) {
    state.paintErase.getContext('2d').clearRect(0, 0, state.paintErase.width, state.paintErase.height);
  }
  state.paintDirty = false;
  state.eraseDirty = false;
  const paint = $('paint');
  if (paint) paint.getContext('2d').clearRect(0, 0, paint.width, paint.height);
}

function mergePaintIfDirty() {
  if (!state.bridge) return true;
  const hasImage = !!(state.data && state.data.has_image) || !!state.images.original;
  if (!hasImage) return true;
  ensurePaintCanvas();
  if (!state.paintDirty && !state.eraseDirty) return true;
  const paintUrl = state.paintDirty ? exportStrokeMap() : '';
  const eraseUrl = state.eraseDirty ? exportEraseMask() : '';
  state.awaitingPaintMerge = true;
  const ok = state.bridge.applyPaintedMask(paintUrl, 'merge', eraseUrl);
  if (ok === false) return false;
  toast('已先把笔迹合并进缺损图，再继续。');
  return true;
}

function applyPaintToDamageMap() {
  if (!state.bridge) {
    toast('请通过 start.ps1 启动桌面应用（需要 Qt WebChannel）。');
    return;
  }
  const hasImage = !!(state.data && state.data.has_image) || !!state.images.original;
  if (!hasImage) {
    toast('请先打开一张图像，再手绘并合并到缺损图。');
    return;
  }
  ensurePaintCanvas();
  if (!state.paintDirty && !state.eraseDirty) {
    toast('还没有新的笔迹可合并。请先选择缺损类型在图上涂抹，或用橡皮涂掉要清除的区域。');
    return;
  }
  const paintUrl = state.paintDirty ? exportStrokeMap() : '';
  const eraseUrl = state.eraseDirty ? exportEraseMask() : '';
  state.awaitingPaintMerge = true;
  state.bridge.applyPaintedMask(paintUrl, 'merge', eraseUrl);
}

function bindUi() {
  $('btn-open').onclick = () => state.bridge.openImage();
  $('btn-sample').onclick = () => state.bridge.loadSample();
  $('btn-export').onclick = () => state.bridge.exportImage();
  $('btn-settings').onclick = () => { $('modal').hidden = false; };
  $('btn-close-api').onclick = () => { $('modal').hidden = true; };
  $('btn-save-api').onclick = () => {
    state.bridge.saveApiSettings(
      $('set-provider').value,
      $('set-key').value,
      $('set-base').value,
      $('set-model').value,
    );
    $('set-key').value = '';
    $('modal').hidden = true;
  };
  $('btn-detect').onclick = () => {
    if (!mergePaintIfDirty()) return;
    state.bridge.detect($('use-api').checked, Number($('detect-strength').value) / 100);
  };
  $('btn-propose').onclick = () => {
    if (!mergePaintIfDirty()) return;
    state.bridge.propose($('use-api').checked);
  };
  $('btn-oneclick').onclick = () => {
    if (!mergePaintIfDirty()) return;
    state.bridge.oneClick($('use-api').checked, $('do-color').checked, Number($('detect-strength').value) / 100);
  };
  $('btn-local').onclick = () => {
    if (!mergePaintIfDirty()) return;
    state.bridge.restore('local');
  };
  $('btn-api').onclick = () => {
    if (!mergePaintIfDirty()) return;
    state.bridge.restore('api');
  };
  $('btn-enhance').onclick = () => state.bridge.enhance(Number($('color-strength').value) / 100);
  $('btn-undo-color').onclick = () => state.bridge.undo();
  if ($('btn-undo')) $('btn-undo').onclick = () => state.bridge.undo();
  if ($('btn-auto-10')) $('btn-auto-10').onclick = startAutoIterate;
  if ($('auto-rounds')) {
    $('auto-rounds').addEventListener('input', () => {
      const n = chosenOrDefaultRounds();
      syncAutoIterateCopy(n);
      const box = $('auto-status');
      const auto = (state.data && state.data.auto_iterate) || {};
      if (box && !auto.active && !auto.status && !auto.cancelled) {
        const hasImage = !!(state.data && state.data.has_image) || !!state.images.original;
        if (!hasImage) {
          box.textContent = `请先打开一张图像，再开始 AI 自动修复 ${n} 次。`;
        } else {
          box.textContent = `尚未开始自动修复。点按钮后将连续跑 ${n} 轮 API 识别 + 本机修复；色彩增强默认只在所选轮次的最后一轮（第 ${n} 轮）。`;
        }
      }
    });
    $('auto-rounds').addEventListener('change', () => {
      const n = readAutoRounds({ notifyInvalid: false });
      if (n != null) syncAutoIterateCopy(n);
    });
    syncAutoIterateCopy(chosenOrDefaultRounds());
  }
  if ($('btn-auto-stop')) $('btn-auto-stop').onclick = () => {
    if (!state.bridge) return;
    state.bridge.cancelAutoIterate();
    if ($('auto-status')) $('auto-status').textContent = '已请求停止，将在当前识别或修复步骤结束后停下。';
  };
  if ($('btn-revert-original')) $('btn-revert-original').onclick = () => {
    if (!state.bridge) return;
    state.bridge.revertToOriginal();
    setMode('original');
  };
  $('btn-apply-paint').onclick = applyPaintToDamageMap;
  $('btn-clear-paint').onclick = clearPaint;
  $('btn-eraser').onclick = () => {
    state.brush.eraser = true;
    document.querySelectorAll('#brush-types button').forEach((b) => b.classList.remove('active'));
    $('btn-eraser').classList.add('active');
  };
  $('detect-strength').oninput = () => { $('detect-strength-val').textContent = (Number($('detect-strength').value) / 100).toFixed(2); };
  $('brush-size').oninput = () => {
    state.brush.size = Number($('brush-size').value);
    $('brush-size-val').textContent = String(state.brush.size);
  };
  $('color-strength').oninput = () => { $('color-strength-val').textContent = (Number($('color-strength').value) / 100).toFixed(2); };
  $('compare-range').oninput = () => {
    state.compare = Number($('compare-range').value);
    draw();
  };
  document.querySelectorAll('#modes button').forEach((btn) => {
    btn.onclick = () => setMode(btn.dataset.mode);
  });
  $('viewport').addEventListener('pointerdown', (event) => {
    if (state.mode !== 'compare' || !resultImage()) return;
    const move = (ev) => {
      const box = $('view').getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (ev.clientX - box.left) / box.width));
      state.compare = Math.round(ratio * 100);
      $('compare-range').value = String(state.compare);
      draw();
    };
    move(event);
    const up = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
  });
  window.addEventListener('resize', draw);
  bindPaint();
}

function connectBridge() {
  if (typeof QWebChannel === 'undefined' || typeof qt === 'undefined') {
    toast('请通过 start.ps1 启动桌面应用（需要 Qt WebChannel）。');
    return;
  }
  new QWebChannel(qt.webChannelTransport, (channel) => {
    const bridge = channel.objects.bridge;
    state.bridge = bridge;
    bridge.notify.connect(toast);
    bridge.progress.connect(setProgress);
    bridge.failed.connect((message) => {
      state.awaitingPaintMerge = false;
      const running = !!(state.data && state.data.auto_iterate && state.data.auto_iterate.active);
      if (!running) setProgress('', 0);
      toast(message);
    });
    bridge.stateChanged.connect((payload) => {
      const data = typeof payload === 'string' ? JSON.parse(payload) : payload;
      if (!(data.auto_iterate && data.auto_iterate.active)) setProgress('', 0);
      applyState(payload);
    });
    applyState(bridge.getState());
    toast('就绪。所有结果都是对照片做的数字修补或增强，不是历史原貌或文物定稿。');
  });
}

bindUi();
connectBridge();
