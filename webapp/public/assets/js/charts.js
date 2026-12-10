// Results charts and diagrams. Data comes from the notebook:
// models/history.json (per-epoch training log) and figures/metrics.json.
(function () {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';
  const tip = document.getElementById('tip');
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const S1 = css('--s1'), S2 = css('--s2'), INK = css('--ink');

  function svgEl(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.append(n);
    return n;
  }
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    let left = x + 14, top = y - r.height - 10;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
    if (top < 8) top = y + 14;
    tip.style.left = left + 'px'; tip.style.top = top + 'px';
  }
  const hideTip = () => { tip.hidden = true; };
  const fmt = (v, d = 3) => Number(v).toFixed(d);

  // ---------- Line chart (shared by the training curve and ROC) ----------
  function lineChart(host, { series, x, xLabel, yLabel, yMin, yMax, xMin, xMax, width, height, yTicks, xTicks, tipFor, endLabels, diagonal, step }) {
    host.innerHTML = '';
    const m = { t: 12, r: endLabels ? 92 : 14, b: 40, l: 48 };
    const W = width, H = height, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' }, host);
    const sx = (v) => m.l + ((v - xMin) / (xMax - xMin)) * iw;
    const sy = (v) => m.t + ih - ((v - yMin) / (yMax - yMin)) * ih;
    const g = svgEl('g', { class: 'grid' }, svg);
    yTicks.forEach((t) => {
      svgEl('line', { x1: m.l, x2: m.l + iw, y1: sy(t), y2: sy(t) }, g);
      svgEl('text', { x: m.l - 8, y: sy(t) + 4, 'text-anchor': 'end' }, svg).textContent = t.label ?? t;
    });
    xTicks.forEach((t) => { svgEl('text', { x: sx(t), y: m.t + ih + 18, 'text-anchor': 'middle' }, svg).textContent = t; });
    svgEl('line', { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, stroke: css('--ink-3') }, svg);
    svgEl('text', { x: m.l + iw / 2, y: H - 4, 'text-anchor': 'middle' }, svg).textContent = xLabel;
    const yl = svgEl('text', { x: 0, y: 0, 'text-anchor': 'middle', transform: `translate(12 ${m.t + ih / 2}) rotate(-90)` }, svg);
    yl.textContent = yLabel;
    if (diagonal) svgEl('line', { x1: sx(0), y1: sy(0), x2: sx(1), y2: sy(1), stroke: css('--ink-3'), 'stroke-dasharray': '3 4' }, svg);

    series.forEach((s) => {
      let d = '';
      s.values.forEach((v, i) => {
        const X = sx(x[i] ?? s.x[i]), Y = sy(v);
        if (!i) d = `M${X} ${Y}`;
        else if (step) d += `H${X}V${Y}`;
        else d += `L${X} ${Y}`;
      });
      svgEl('path', { d, fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-dasharray': s.dash || 'none' }, svg);
    });

    if (endLabels) {
      const ends = series.map((s) => ({ s, y: sy(s.values[s.values.length - 1]) })).sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 16) ends[i].y = ends[i - 1].y + 16;
      ends.forEach(({ s, y }) => {
        const last = s.values[s.values.length - 1];
        svgEl('text', { x: m.l + iw + 8, y: y + 4, class: 'lbl' }, svg).textContent = `${s.name} ${s.fmt ? s.fmt(last) : last}`;
      });
    }

    if (tipFor) {
      const cross = svgEl('line', { y1: m.t, y2: m.t + ih, stroke: INK, 'stroke-width': 1, opacity: 0 }, svg);
      const dots = series.map((s) => svgEl('circle', { r: 4.5, fill: s.color, stroke: css('--surface'), 'stroke-width': 2, opacity: 0 }, svg));
      const hit = svgEl('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' }, svg);
      const move = (e) => {
        const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
        const p = pt.matrixTransform(svg.getScreenCTM().inverse());
        const xs = x || series[0].x;
        let best = 0, bd = Infinity;
        xs.forEach((v, i) => { const dd = Math.abs(sx(v) - p.x); if (dd < bd) { bd = dd; best = i; } });
        cross.setAttribute('x1', sx(xs[best])); cross.setAttribute('x2', sx(xs[best])); cross.setAttribute('opacity', 0.35);
        dots.forEach((dot, k) => { dot.setAttribute('cx', sx(xs[best])); dot.setAttribute('cy', sy(series[k].values[best])); dot.setAttribute('opacity', 1); });
        showTip(tipFor(best), e.clientX, e.clientY);
      };
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerdown', move);
      hit.addEventListener('pointerleave', () => { hideTip(); cross.setAttribute('opacity', 0); dots.forEach((d) => d.setAttribute('opacity', 0)); });
    }
    return svg;
  }

  // ---------- Model architecture ----------
  function arch() {
    const host = document.getElementById('arch');
    const layers = [
      ['Input', 150, 3, 'in'], ['Conv 3×3', 148, 32, 'stack'], ['Pool 2×2', 74, 32, 'pool'],
      ['Conv 3×3', 72, 64, 'stack'], ['Pool 2×2', 36, 64, 'pool'], ['Conv 3×3', 34, 128, 'stack'], ['Pool 2×2', 17, 128, 'pool'],
      ['Conv 3×3', 15, 256, 'stack'], ['Pool 2×2', 7, 256, 'pool'], ['Flatten', null, '12,544', 'flat'], ['Dense', null, '512', 'dense'], ['Sigmoid', null, '1', 'out']
    ];
    layers.forEach(([name, size, depth, kind]) => {
      const b = document.createElement('div'); b.className = 'arch-block';
      const s = document.createElement('div'); s.className = 'arch-shape ' + (kind === 'in' ? '' : kind);
      if (size) { const px = Math.max(14, Math.round(18 + size * 0.62)); s.style.width = px + 'px'; s.style.height = px + 'px'; }
      else if (kind === 'flat') { s.style.width = '10px'; s.style.height = '96px'; }
      else if (kind === 'dense') { s.style.width = '14px'; s.style.height = '64px'; }
      else { s.style.width = '20px'; s.style.height = '20px'; }
      const n = document.createElement('div'); n.className = 'arch-name'; n.textContent = name;
      const d = document.createElement('div'); d.className = 'arch-dim';
      d.textContent = size ? `${size}×${size} · ${depth}` : `${depth} ${depth === '1' ? 'value' : 'values'}`;
      b.append(s, n, d); host.append(b);
    });
    // Brackets naming the two halves of the network
    const groups = document.getElementById('arch-groups');
    const blocks = host.children;
    const place = () => {
      groups.innerHTML = '';
      groups.style.width = host.scrollWidth + 'px';
      [['Feature extraction: 4 convolution blocks', 1, 8], ['Classification', 9, 11]].forEach(([label, a, z]) => {
        const g = document.createElement('div'); g.className = 'arch-group'; g.textContent = label;
        const left = blocks[a].offsetLeft - host.offsetLeft, right = blocks[z].offsetLeft - host.offsetLeft + blocks[z].offsetWidth;
        g.style.left = left + 'px'; g.style.width = (right - left) + 'px';
        groups.append(g);
      });
    };
    place();
    document.fonts && document.fonts.ready.then(place);
  }

  // ---------- Dataset categories ----------
  function cats() {
    const data = [['Aadhaar cards', 64], ['Credit cards', 59], ['Driving licences', 44], ['Bank passbooks', 30], ['ID cards', 28],
      ['Number plates', 23], ['PAN cards', 14], ['SSN cards', 12], ['Computer screens', 10], ['Documents', 9], ['Passports and visas', 6], ['Barcode', 1]];
    const host = document.getElementById('cats');
    const max = data[0][1];
    data.forEach(([k, v]) => {
      const row = document.createElement('div'); row.className = 'cat';
      row.innerHTML = `<span>${k}</span><div><div class="cat-bar" style="width:${(v / max) * 100}%"></div></div><span class="cat-n">${v}</span>`;
      host.append(row);
    });
    const note = document.createElement('p'); note.className = 'caveat';
    note.textContent = 'All 300 sensitive training images by type. The 300 non-sensitive images are everyday photos from the COCO 2014 dataset.';
    host.append(note);
  }

  // ---------- Training curve ----------
  function curve(hist) {
    const host = document.getElementById('curve');
    const title = document.getElementById('curve-title');
    const legend = document.getElementById('curve-legend');
    legend.innerHTML = `<span><i style="background:${S1}"></i>Training</span><span><i class="dash" style="background:${S2}"></i>Validation</span>`;
    const epochs = hist.acc.map((_, i) => i + 1);
    let metric = 'acc';
    const draw = () => {
      const W = Math.max(320, Math.min(1080, host.clientWidth || 900));
      const H = W < 560 ? 260 : 320;
      const isAcc = metric === 'acc';
      title.textContent = isAcc ? 'Accuracy per training epoch' : 'Loss per training epoch';
      const f = isAcc ? (v) => Math.round(v * 1000) / 10 + '%' : (v) => fmt(v, 3);
      const tr = isAcc ? hist.acc : hist.loss, va = isAcc ? hist.val_acc : hist.val_loss;
      const yMax = isAcc ? 1 : Math.ceil(Math.max(...tr, ...va) * 10) / 10;
      lineChart(host, {
        width: W, height: H, x: epochs, xMin: 1, xMax: epochs.length, yMin: isAcc ? 0.5 : 0, yMax,
        xLabel: 'Epoch', yLabel: isAcc ? 'Accuracy' : 'Loss', endLabels: W >= 560,
        xTicks: [1, 25, 50, 75, 100, 126],
        yTicks: isAcc ? [0.5, 0.6, 0.7, 0.8, 0.9, 1].map((v) => ({ valueOf: () => v, label: v * 100 + '%' })) : [0, 0.2, 0.4, 0.6, 0.8].filter((v) => v <= yMax),
        series: [
          { name: 'Training', values: tr, color: S1, fmt: f },
          { name: 'Validation', values: va, color: S2, dash: '6 3', fmt: f }
        ],
        tipFor: (i) => `Epoch ${i + 1}<br><span class="k" style="background:${S1}"></span>Training ${f(tr[i])}<br><span class="k" style="background:${S2}"></span>Validation ${f(va[i])}`
      });
    };
    document.querySelectorAll('[data-metric]').forEach((b) => b.addEventListener('click', () => {
      metric = b.dataset.metric;
      document.querySelectorAll('[data-metric]').forEach((o) => o.setAttribute('aria-checked', String(o === b)));
      draw();
    }));
    draw();
    let t; new ResizeObserver(() => { clearTimeout(t); t = setTimeout(draw, 100); }).observe(host);
  }

  // ---------- ROC ----------
  function roc(m) {
    const host = document.getElementById('roc');
    const auc = m.models['CNN (this model)'].auc;
    const draw = () => {
      const W = Math.max(260, Math.min(420, host.clientWidth || 320));
      lineChart(host, {
        width: W, height: Math.round(W * 0.86), x: m.roc.fpr, xMin: 0, xMax: 1, yMin: 0, yMax: 1, step: true, diagonal: true,
        xLabel: 'False positive rate', yLabel: 'True positive rate',
        xTicks: [0, 0.5, 1], yTicks: [0, 0.5, 1],
        series: [{ name: 'CNN', values: m.roc.tpr, color: S1 }],
        tipFor: (i) => `False positive rate ${fmt(m.roc.fpr[i], 2)}<br>True positive rate ${fmt(m.roc.tpr[i], 2)}`
      });
      const svg = host.querySelector('svg');
      svgEl('text', { x: W - 18, y: Math.round(W * 0.86) - 56, 'text-anchor': 'end', class: 'lbl' }, svg).textContent = `AUC ${fmt(auc, 3)}`;
    };
    draw();
    let t; new ResizeObserver(() => { clearTimeout(t); t = setTimeout(draw, 100); }).observe(host);
  }

  // ---------- Confusion matrix ----------
  function cm(m) {
    const c = m.confusion_matrix, host = document.getElementById('cm');
    const max = Math.max(c.tn, c.fp, c.fn, c.tp);
    const cell = (v, label) => {
      const a = 0.08 + 0.92 * (v / max);
      const dark = a > 0.55;
      return `<div class="c" style="background:rgba(30,100,168,${a.toFixed(2)});color:${dark ? '#fff' : INK}"><strong>${v}</strong><span>${label}</span></div>`;
    };
    host.innerHTML = `<div></div><div class="cm-axis">Predicted</div>
      <div></div><div class="h">Not sensitive</div><div class="h">Sensitive</div>
      <div class="h rh">Actually<br>not sensitive</div>${cell(c.tn, 'correct')}${cell(c.fp, 'false alarm')}
      <div class="h rh">Actually<br>sensitive</div>${cell(c.fn, 'missed')}${cell(c.tp, 'correct')}`;
  }

  // ---------- Scores and comparison ----------
  function scores(m) {
    const s = m.models['CNN (this model)'];
    const rows = [
      ['Accuracy', s.accuracy, 'correct out of all 100'],
      ['Precision', s.precision, 'flagged pictures that really were sensitive'],
      ['Recall', s.recall, 'sensitive pictures that were caught'],
      ['F1 score', s.f1, 'balance of precision and recall']
    ];
    document.getElementById('scores').innerHTML = rows.map(([k, v, n]) =>
      `<div><dt>${k}<small>${n}</small></dt><dd>${(v * 100).toFixed(1).replace(/\.0$/, '')}%</dd></div>`).join('');

    const tb = document.querySelector('#compare tbody');
    const pctf = (v) => (v * 100).toFixed(1) + '%';
    const deep = ['CNN (this model)', 'CNN + LSTM'];
    const label = { 'CNN (this model)': 'CNN (used on this site)' };
    const row = (name) => {
      const r = m.models[name];
      return `<tr class="${deep.includes(name) ? 'best' : ''}"><td>${label[name] || name}</td>
      <td><span class="acc-cell"><i style="width:${Math.round(r.accuracy * 90)}px"></i>${pctf(r.accuracy)}</span></td>
      <td>${pctf(r.precision)}</td><td>${pctf(r.recall)}</td><td>${pctf(r.f1)}</td><td>${fmt(r.auc, 3)}</td></tr>`;
    };
    const names = Object.keys(m.models);
    tb.innerHTML = '<tr class="group"><th colspan="6" scope="rowgroup">Deep learning</th></tr>' + names.filter((n) => deep.includes(n)).map(row).join('') +
      '<tr class="group"><th colspan="6" scope="rowgroup">Classical</th></tr>' + names.filter((n) => !deep.includes(n)).map(row).join('');
  }

  arch();
  cats();

  // Tap or press a heatmap picture to see it without the shading
  document.querySelectorAll('.peek').forEach((b) => b.addEventListener('click', () => {
    const on = b.getAttribute('aria-pressed') !== 'true';
    b.setAttribute('aria-pressed', String(on));
    b.setAttribute('aria-label', b.getAttribute('aria-label').replace(/show (without|with) heatmap$/, on ? 'show with heatmap' : 'show without heatmap'));
  }));

  // Copy the citation
  const copy = document.getElementById('copy-cite');
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById('cite-text').textContent.trim());
      copy.textContent = 'Citation copied';
    } catch (e) {
      const r = document.createRange(); r.selectNodeContents(document.getElementById('cite-text'));
      const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r);
      copy.textContent = 'Press Ctrl+C or Cmd+C to copy';
    }
    setTimeout(() => { copy.textContent = 'Copy citation'; }, 2500);
  });

  // Underline the section in view in the header
  const links = [...document.querySelectorAll('.top nav a[href^="#"]')];
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      links.forEach((a) => a.classList.toggle('current', a.getAttribute('href') === '#' + e.target.id));
    });
  }, { rootMargin: '-45% 0px -50% 0px' });
  links.forEach((a) => { const t = document.querySelector(a.getAttribute('href')); if (t) io.observe(t); });
  Promise.all([
    fetch('assets/data/history.json').then((r) => r.json()),
    fetch('assets/data/metrics.json').then((r) => r.json())
  ]).then(([hist, metrics]) => {
    curve(hist); roc(metrics); cm(metrics); scores(metrics);

  }).catch((e) => {
    console.error(e);
    document.getElementById('curve').innerHTML = '<p class="caveat">The results data could not load. Serve this folder over http to see the charts.</p>';
  });
})();
