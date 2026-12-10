// Sensitivity Checker: runs the image CNN, OCR, the text model and the pattern
// checks on a picture, entirely in the browser.
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const abs = (p) => new URL(p, document.baseURI).href;

  const THRESHOLD = 0.5;
  const TEXT_LEN = 60;          // words the text model reads
  const VOCAB = 3000;           // the text model's vocabulary size
  const MIN_WORDS = 4;          // real words needed before the text model is run
  const MIN_CONF = 60;          // OCR confidence needed to keep a word
  const MAX_SIDE = 1600;        // pictures are scaled down to this for OCR and display
  const MAX_BATCH = 10;         // pictures checked in one go, as in the paper

  const el = {
    drop: $('drop'), file: $('file'), choose: $('choose'), working: $('working'), workingImg: $('working-img'),
    steps: $('steps'), result: $('result'), view: $('view'), verdict: $('verdict'), why: $('verdict-why'),
    signals: $('signals'), findings: $('findings'), ocrBox: $('ocr-box'), ocrText: $('ocr-text'),
    download: $('download'), again: $('again'), error: $('error'), samples: $('samples'),
    count: $('working-count'), batch: $('batch'), batchRow: $('batch-row'), batchSum: $('batch-sum')
  };

  let imageModel = null, textModel = null, wordIndex = null, ocrWorker = null, loading = null;
  let ocrProgress = () => {};
  let current = null;   // the result being shown
  let results = [];     // all results from the last batch
  let busy = false;

  // ---------- Loading ----------
  function loadModels(onProgress) {
    if (loading) return loading;
    const parts = { image: 0, text: 0 };
    const report = () => onProgress(Math.round(parts.image * 0.85 * 100 + parts.text * 0.15 * 100));
    loading = (async () => {
      await tf.ready();
      const [im, tm, wi] = await Promise.all([
        tf.loadLayersModel(abs('models/image_model/model.json'), { onProgress: (f) => { parts.image = f; report(); } }),
        tf.loadLayersModel(abs('models/text_model/model.json'), { onProgress: (f) => { parts.text = f; report(); } }),
        fetch(abs('models/text_model/word_index.json')).then((r) => { if (!r.ok) throw new Error('word index'); return r.json(); })
      ]);
      imageModel = im; textModel = tm; wordIndex = wi;
      tf.tidy(() => { imageModel.predict(tf.zeros([1, 150, 150, 3])); });   // warm up
    })();
    loading.catch(() => { loading = null; });
    return loading;
  }

  async function getOcr() {
    if (ocrWorker) return ocrWorker;
    ocrWorker = await Tesseract.createWorker('eng', 1, {
      workerPath: abs('vendor/tesseract/worker.min.js'),
      corePath: abs('vendor/tesseract/core'),
      langPath: abs('vendor/tesseract/lang'),
      cacheMethod: 'none',
      logger: (m) => { if (m.status === 'recognizing text') ocrProgress(m.progress); }
    });
    return ocrWorker;
  }

  // ---------- Steps UI ----------
  function setStep(name, state, pct) {
    const li = el.steps.querySelector(`[data-step="${name}"]`);
    li.classList.toggle('active', state === 'active');
    li.classList.toggle('done', state === 'done');
    const p = li.querySelector('.pct');
    if (p) p.textContent = pct == null ? '' : pct + '%';
  }
  function resetSteps() { el.steps.querySelectorAll('li').forEach((li) => { li.className = ''; const p = li.querySelector('.pct'); if (p) p.textContent = ''; }); }

  function show(which) {
    el.drop.hidden = which !== 'empty';
    el.working.hidden = which !== 'working';
    el.result.hidden = which !== 'result';
    if (which !== 'error') el.error.hidden = true;
  }
  function fail(msg) {
    busy = false;
    show('empty');
    el.error.textContent = msg;
    el.error.hidden = false;
  }

  // ---------- Image helpers ----------
  function decode(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('decode'));
      img.src = src;
    });
  }
  function toCanvas(img) {
    const s = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
    const c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(img.naturalWidth * s));
    c.height = Math.max(1, Math.round(img.naturalHeight * s));
    const ctx = c.getContext('2d');
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height);   // flatten transparency like the training images
    ctx.drawImage(img, 0, 0, c.width, c.height);
    return c;
  }

  // ---------- Models ----------
  function imageInput(canvas) {
    return tf.tidy(() => tf.browser.fromPixels(canvas).resizeBilinear([150, 150]).toFloat().div(255).expandDims(0));
  }

  // Grad-CAM on the last convolution layer, using the score before the sigmoid
  // so that confident predictions still have a gradient.
  function scoreWithCam(canvas) {
    const layers = imageModel.layers.filter((l) => l.getClassName() !== 'InputLayer');
    const last = layers[layers.length - 1];
    const ci = layers.findIndex((l) => l.name === 'conv2d_3');
    const [kernel, bias] = last.getWeights();
    const x = imageInput(canvas);
    const out = tf.tidy(() => {
      let h = x;
      for (let i = 0; i <= ci; i++) h = layers[i].apply(h);
      const conv = h;
      const head = (c) => {
        let z = c;
        for (let i = ci + 1; i < layers.length - 1; i++) z = layers[i].apply(z);
        return tf.matMul(z, kernel).add(bias).sum();
      };
      const grads = tf.grad(head)(conv);
      const weights = grads.mean([0, 1, 2]);
      let cam = conv.squeeze([0]).mul(weights).sum(-1).relu();
      cam = cam.div(cam.max().add(1e-8));
      return [cam, tf.sigmoid(head(conv))];
    });
    x.dispose();
    const cam = out[0].arraySync();
    const score = out[1].dataSync()[0];
    out.forEach((t) => t.dispose());
    return { score, cam };
  }

  // Same preparation as the Keras tokenizer used in training: lower case,
  // punctuation removed, unknown or rare words mapped to 1, padded to 60.
  function textScore(text) {
    const words = text.toLowerCase().replace(/[!"#$%&()*+,\-./:;<=>?@[\\\]^_`{|}~\t\n']/g, ' ').split(/\s+/).filter(Boolean);
    const seq = new Array(TEXT_LEN).fill(0);
    words.slice(0, TEXT_LEN).forEach((w, i) => {
      const id = wordIndex[w];
      seq[i] = id === undefined || id >= VOCAB ? 1 : id;
    });
    return tf.tidy(() => textModel.predict(tf.tensor2d([seq])).dataSync()[0]);
  }

  // ---------- Main flow ----------
  // Checks one picture and returns its result, or throws an Error whose
  // message is shown to the user.
  async function analyse(src) {
    let img;
    try { img = await decode(src); } catch (e) { throw new Error('That file could not be opened as a picture. Try a JPG or PNG.'); }
    const canvas = toCanvas(img);

    setStep('load', 'active', loading ? null : 0);
    try {
      await loadModels((p) => setStep('load', 'active', p));
    } catch (e) {
      console.error(e);
      throw new Error(location.protocol === 'file:'
        ? 'The models could not load because this page was opened as a file. Serve the folder instead, for example with "python -m http.server", and open it from http://localhost.'
        : 'The models could not load. Check your connection and reload the page.');
    }
    setStep('load', 'done');

    setStep('image', 'active');
    await new Promise((r) => setTimeout(r, 30));
    let imgScore, cam;
    try {
      ({ score: imgScore, cam } = scoreWithCam(canvas));
    } catch (e) {
      console.error(e);
      throw new Error('The image model could not run in this browser. Try another browser, such as a recent Chrome, Edge, Firefox or Safari.');
    }
    setStep('image', 'done');

    setStep('ocr', 'active', 0);
    let words = [], text = '';
    try {
      ocrProgress = (p) => setStep('ocr', 'active', Math.round(p * 100));
      const worker = await getOcr();
      // Small pictures are enlarged first: OCR reads text best when letters are 20+ pixels tall
      const big = Math.max(canvas.width, canvas.height);
      const k = big < 1100 ? Math.min(3, 1400 / big) : 1;
      let ocrCanvas = canvas;
      if (k > 1) {
        ocrCanvas = document.createElement('canvas');
        ocrCanvas.width = Math.round(canvas.width * k); ocrCanvas.height = Math.round(canvas.height * k);
        const octx = ocrCanvas.getContext('2d');
        octx.imageSmoothingQuality = 'high';
        octx.drawImage(canvas, 0, 0, ocrCanvas.width, ocrCanvas.height);
      }
      const { data } = await worker.recognize(ocrCanvas);
      words = (data.words || []).filter((w) => w.confidence >= MIN_CONF && /[A-Za-z0-9<]/.test(w.text))
        .map((w) => ({ text: w.text, bbox: { x0: w.bbox.x0 / k, y0: w.bbox.y0 / k, x1: w.bbox.x1 / k, y1: w.bbox.y1 / k } }));
      text = words.map((w) => w.text).join(' ');
    } catch (e) {
      console.error(e);
      text = null;
    }
    setStep('ocr', 'done');

    setStep('text', 'active');
    // OCR finds "words" in grass, fur and textures. Only score text that is
    // mostly real words, so photos are not flagged on noise.
    const real = words.filter((w) => { const t = w.text.toLowerCase().replace(/[^a-z]/g, ''); return t.length >= 3 && wordIndex[t] !== undefined; });
    const readable = real.length >= MIN_WORDS && real.length >= 0.4 * words.length;
    const txtScore = readable ? textScore(text) : null;
    const findings = SDPatterns.find(words);
    setStep('text', 'done');

    const strong = findings.filter((f) => f.strong);
    const sensitive = imgScore > THRESHOLD || (txtScore != null && txtScore > THRESHOLD) || strong.length > 0;
    return { canvas, cam, words, findings, imgScore, txtScore, text, sensitive, hideAll: false };
  }

  // items: [{ src, thumb, name }]
  async function run(items) {
    if (busy || !items.length) return;
    busy = true;
    let skipped = 0;
    if (items.length > MAX_BATCH) { skipped = items.length - MAX_BATCH; items = items.slice(0, MAX_BATCH); }
    results = [];
    show('working');
    el.result.setAttribute('aria-busy', 'true');
    let lastError = null;
    for (let i = 0; i < items.length; i++) {
      resetSteps();
      el.workingImg.src = items[i].thumb || items[i].src;
      el.count.textContent = items.length > 1 ? `Picture ${i + 1} of ${items.length}` : '';
      try {
        const r = await analyse(items[i].src);
        r.name = items[i].name; r.thumb = items[i].thumb || items[i].src;
        results.push(r);
      } catch (e) {
        lastError = e.message;
        if (/models could not load|could not run/.test(e.message)) break;   // no point trying the rest
      }
    }
    busy = false;
    if (!results.length) return fail(lastError || 'The picture could not be checked.');
    renderBatch(skipped, items.length - results.length);
    render(results[0]);
  }

  function renderBatch(skipped, failed) {
    el.batchRow.innerHTML = '';
    if (results.length < 2) { el.batch.hidden = true; return; }
    const n = results.filter((r) => r.sensitive).length;
    let sum = `${n} of ${results.length} pictures look sensitive.`;
    if (skipped) sum += ` Only the first ${MAX_BATCH} were checked.`;
    if (failed) sum += ` ${failed} could not be opened.`;
    el.batchSum.textContent = sum;
    results.forEach((r, i) => {
      const li = document.createElement('li');
      const b = document.createElement('button');
      b.type = 'button';
      b.className = r.sensitive ? 'is-sensitive' : 'is-safe';
      b.setAttribute('aria-label', `${r.name || 'Picture ' + (i + 1)}: ${r.sensitive ? 'Sensitive' : 'Not sensitive'}`);
      b.innerHTML = `<img src="${r.thumb}" alt=""><span>${r.sensitive ? 'Sensitive' : 'Not sensitive'}</span>`;
      b.addEventListener('click', () => render(results[i]));
      li.append(b); el.batchRow.append(li);
    });
    el.batch.hidden = false;
  }

  // ---------- Result ----------
  function pct(v) { return (v * 100).toFixed(v > 0.995 || v < 0.005 ? 0 : 1).replace(/\.0$/, '') + '%'; }

  function signalItem(name, value, note) {
    const li = document.createElement('li');
    if (value == null) {
      li.innerHTML = `<div class="signal-head"><strong>${name}</strong><span class="signal-val">Not run</span></div><p class="meter-note">${note}</p>`;
      return li;
    }
    const fired = value > THRESHOLD;
    li.innerHTML = `<div class="signal-head"><strong>${name}</strong><span class="signal-val${fired ? ' fired' : ''}">${value.toFixed(2)}</span></div>
      <div class="meter" role="img" aria-label="${name} score ${value.toFixed(2)} of 1, threshold 0.5"><i class="${fired ? 'fired' : ''}" style="width:${Math.max(1.5, value * 100)}%"></i><b></b></div>
      <p class="meter-note">${note}</p>`;
    return li;
  }

  function render(r) {
    current = r;
    const { imgScore, txtScore, findings, text, sensitive } = r;
    const strong = findings.filter((f) => f.strong);
    const imgFired = imgScore > THRESHOLD;
    const txtFired = txtScore != null && txtScore > THRESHOLD;
    el.batchRow.querySelectorAll('button').forEach((b, i) => b.setAttribute('aria-current', String(results[i] === r)));

    el.verdict.className = 'verdict ' + (sensitive ? 'is-sensitive' : 'is-safe');
    el.verdict.textContent = sensitive ? 'Sensitive' : 'Not sensitive';
    const reasons = [];
    if (imgFired) reasons.push('the image looks like a personal document or card');
    if (txtFired) reasons.push('the text reads like personal details');
    if (strong.length) reasons.push(strong.length === 1 ? `it contains ${strong[0].phrase}` : `it contains ${strong.length} identifying numbers or codes`);
    el.why.textContent = sensitive
      ? 'Think twice before sharing: ' + (reasons.length > 1 ? reasons.slice(0, -1).join(', ') + ' and ' + reasons[reasons.length - 1] : reasons[0]) + '.'
      : findings.length
        ? 'No check fired, but some details below may still be personal.'
        : 'None of the three checks found a document, card or personal details.';

    el.signals.innerHTML = '';
    el.signals.append(
      signalItem('Image model', imgScore, `Confidence that this is a document or card. ${pct(imgScore)}; above 0.5 counts as sensitive.`),
      signalItem('Text model', txtScore, txtScore == null
        ? (text === null ? 'Text could not be read from this picture.' : 'Not enough readable text, so the text model was skipped.')
        : 'Scores the first 60 words that OCR read.')
    );

    el.findings.innerHTML = '';
    const h = document.createElement('h3');
    h.textContent = findings.length ? `Details found in the text (${findings.length})` : 'Details found in the text';
    el.findings.append(h);
    if (findings.length) {
      const ul = document.createElement('ul');
      findings.slice().sort((a, b) => b.strong - a.strong).forEach((f) => {
        const li = document.createElement('li');
        if (!f.strong) li.className = 'weak';
        const label = document.createElement('span');
        label.textContent = f.label + (f.note ? ` (${f.note})` : '');
        const code = document.createElement('code');
        code.textContent = f.display;
        li.append(label, code);
        ul.append(li);
      });
      el.findings.append(ul);
    } else {
      const p = document.createElement('p');
      p.className = 'meter-note';
      p.textContent = 'No card numbers, ID numbers, passport lines, emails, phone numbers or dates were found.';
      el.findings.append(p);
    }

    el.ocrText.textContent = text ? text : (text === null ? 'Text could not be read.' : 'No text found.');
    el.ocrBox.open = false;

    const hasWords = current.words.length > 0;
    document.querySelector('[data-view="blurred"]').disabled = !hasWords;
    el.download.disabled = !hasWords;
    el.download.title = hasWords ? '' : 'No text was found to hide';

    setView('original');
    show('result');
    el.result.removeAttribute('aria-busy');
    el.verdict.setAttribute('tabindex', '-1');
    el.verdict.focus({ preventScroll: true });
    const top = el.result.getBoundingClientRect().top;
    if (top < 0 || top > window.innerHeight * 0.6) document.getElementById('checker').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  // ---------- Views ----------
  function hiddenWordIdx() {
    if (current.hideAll) return current.words.map((_, i) => i);
    const set = new Set();
    current.findings.forEach((f) => { if (f.type !== 'keyword') f.words.forEach((i) => set.add(i)); });
    // If nothing specific was found, hide all text so the copy is still safe
    if (set.size === 0) return current.words.map((_, i) => i);
    return [...set];
  }

  function drawHidden(ctx) {
    ctx.fillStyle = '#14324a';
    hiddenWordIdx().forEach((i) => {
      const b = current.words[i].bbox;
      const pad = Math.max(2, (b.y1 - b.y0) * 0.18);
      ctx.fillRect(b.x0 - pad, b.y0 - pad, b.x1 - b.x0 + pad * 2, b.y1 - b.y0 + pad * 2);
    });
  }

  function drawHeat(ctx, w, h) {
    const cam = current.cam, n = cam.length, m = cam[0].length;
    const small = document.createElement('canvas');
    small.width = m; small.height = n;
    const sctx = small.getContext('2d');
    const data = sctx.createImageData(m, n);
    for (let y = 0; y < n; y++) for (let x = 0; x < m; x++) {
      const v = cam[y][x], k = (y * m + x) * 4;
      data.data[k] = 179; data.data[k + 1] = 38; data.data[k + 2] = 30;
      data.data[k + 3] = Math.round(Math.pow(v, 1.3) * 200);
    }
    sctx.putImageData(data, 0, 0);
    ctx.fillStyle = 'rgba(238,242,238,0.35)';
    ctx.fillRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(small, 0, 0, w, h);
  }

  function setView(name) {
    document.querySelectorAll('[data-view]').forEach((b) => b.setAttribute('aria-checked', String(b.dataset.view === name)));
    const src = current.canvas, c = el.view, ctx = c.getContext('2d');
    c.width = src.width; c.height = src.height;
    ctx.drawImage(src, 0, 0);
    if (name === 'heatmap') drawHeat(ctx, c.width, c.height);
    if (name === 'blurred') drawHidden(ctx);
    c.setAttribute('aria-label', { original: 'Your picture', heatmap: 'Your picture with the regions that raised the image score shaded red', blurred: 'Your picture with detected details covered' }[name]);
  }

  function download() {
    const c = document.createElement('canvas');
    c.width = current.canvas.width; c.height = current.canvas.height;
    const ctx = c.getContext('2d');
    ctx.drawImage(current.canvas, 0, 0);
    drawHidden(ctx);
    c.toBlob((blob) => {
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = (current.name ? current.name.replace(/\.[^.]+$/, '').replace(/[^\w\- ]+/g, '') + '-' : '') + 'details-hidden.png';
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 2000);
    }, 'image/png');
  }

  // ---------- Inputs ----------
  function handleFiles(list) {
    const files = [...(list || [])];
    if (!files.length) return;
    const pics = files.filter((f) => /^image\//.test(f.type) || /\.(jpe?g|png|gif|webp|bmp)$/i.test(f.name));
    if (!pics.length) return fail('That file is not a picture. Choose a JPG, PNG, WebP or GIF.');
    run(pics.map((f) => { const u = URL.createObjectURL(f); return { src: u, thumb: u, name: f.name }; }));
  }

  el.choose.addEventListener('click', (e) => { e.stopPropagation(); el.file.click(); });
  el.drop.addEventListener('click', () => el.file.click());
  el.file.addEventListener('change', () => { handleFiles(el.file.files); el.file.value = ''; });
  ['dragenter', 'dragover'].forEach((t) => el.drop.addEventListener(t, (e) => { e.preventDefault(); el.drop.classList.add('over'); }));
  ['dragleave', 'drop'].forEach((t) => el.drop.addEventListener(t, () => el.drop.classList.remove('over')));
  // Accept drops anywhere on the checker card, including over a result
  const card = document.querySelector('.checker-card');
  card.addEventListener('dragover', (e) => e.preventDefault());
  card.addEventListener('drop', (e) => { e.preventDefault(); el.drop.classList.remove('over'); handleFiles(e.dataTransfer.files); });
  window.addEventListener('paste', (e) => {
    const files = [...(e.clipboardData?.items || [])].filter((i) => i.type.startsWith('image/')).map((i) => i.getAsFile());
    if (files.length) handleFiles(files);
  });
  el.samples.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-src]');
    if (!b) return;
    const src = abs(b.dataset.src);
    run([{ src, thumb: src, name: b.dataset.src.split('/').pop() }]);
    document.getElementById('checker').scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  document.getElementById('try-all').addEventListener('click', () => {
    const items = [...el.samples.querySelectorAll('button[data-src]')].map((b) => { const src = abs(b.dataset.src); return { src, thumb: src, name: b.dataset.src.split('/').pop() }; });
    run(items);
    document.getElementById('checker').scrollIntoView({ behavior: 'smooth', block: 'center' });
  });
  document.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => { if (!b.disabled) setView(b.dataset.view); }));
  el.download.addEventListener('click', download);
  el.again.addEventListener('click', () => { show('empty'); el.choose.focus(); });

  // Start fetching the models once the page is idle, so the first check is quick
  const warm = () => loadModels(() => {}).catch(() => {});
  if ('requestIdleCallback' in window) requestIdleCallback(() => setTimeout(warm, 1500));
  else setTimeout(warm, 2500);

  // ---------- Guilloche frame ----------
  // A security-print border: interlaced sine waves running round the card,
  // like the frame on a banknote or passport page.
  function drawGuilloche() {
    const svg = document.querySelector('.guilloche');
    const box = svg.parentElement.getBoundingClientRect();
    const W = Math.round(box.width), H = Math.round(box.height);
    if (!W || !H) return;
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    const pad = parseFloat(getComputedStyle(svg.parentElement).paddingTop) || 24;
    const m = pad / 2, r = 22;                         // centre line of the band and its corner radius
    const x0 = m, y0 = m, x1 = W - m, y1 = H - m;
    // Perimeter of a rounded rectangle, sampled evenly, with outward normals
    const seg = [];
    const straight = (ax, ay, bx, by, nx, ny) => seg.push({ len: Math.hypot(bx - ax, by - ay), at: (u) => [ax + (bx - ax) * u, ay + (by - ay) * u, nx, ny] });
    const arc = (cx, cy, a0) => seg.push({ len: r * Math.PI / 2, at: (u) => { const a = a0 + u * Math.PI / 2; return [cx + r * Math.cos(a), cy + r * Math.sin(a), Math.cos(a), Math.sin(a)]; } });
    straight(x0 + r, y0, x1 - r, y0, 0, -1); arc(x1 - r, y0 + r, -Math.PI / 2);
    straight(x1, y0 + r, x1, y1 - r, 1, 0); arc(x1 - r, y1 - r, 0);
    straight(x1 - r, y1, x0 + r, y1, 0, 1); arc(x0 + r, y1 - r, Math.PI / 2);
    straight(x0, y1 - r, x0, y0 + r, -1, 0); arc(x0 + r, y0 + r, Math.PI);
    const L = seg.reduce((a, s2) => a + s2.len, 0);
    const pointAt = (d) => { for (const s2 of seg) { if (d <= s2.len) return s2.at(d / s2.len); d -= s2.len; } return seg[0].at(0); };
    const amp = pad * 0.42;
    const waves = Math.round(L / 26);                  // whole number of waves so the band closes
    const paths = [];
    const band = (freq, phase, a) => {
      let d = '';
      const steps = Math.round(L / 1.5);
      for (let i = 0; i <= steps; i++) {
        const t = (i / steps) * L;
        const [px, py, nx, ny] = pointAt(t);
        const o = a * Math.sin((t / L) * Math.PI * 2 * freq + phase);
        d += (i ? 'L' : 'M') + (px + nx * o).toFixed(1) + ' ' + (py + ny * o).toFixed(1);
      }
      paths.push(d + 'Z');
    };
    for (let k = 0; k < 6; k++) band(waves, (k / 6) * Math.PI, amp);
    for (let k = 0; k < 3; k++) band(waves * 2, (k / 3) * Math.PI * 2, amp * 0.45);
    svg.innerHTML = paths.map((d) => `<path d="${d}"/>`).join('');
  }
  drawGuilloche();
  let gt;
  new ResizeObserver(() => { clearTimeout(gt); gt = setTimeout(drawGuilloche, 120); }).observe(document.querySelector('.checker'));
})();
