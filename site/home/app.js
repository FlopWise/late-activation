(() => {
  'use strict';
  const F = window.FACTS;
  if (!F) return; // facts.js missing: the static text still reads correctly

  // every [data-v] element takes its value from FACTS
  for (const e of document.querySelectorAll('[data-v]')) {
    const v = F[e.dataset.v];
    if (v !== undefined) e.textContent = v;
  }

  // BibTeX block, generated from README.md
  const bib = document.querySelector('#bibtex code');
  if (bib) bib.textContent = F.bibtex;

  // copy buttons
  for (const b of document.querySelectorAll('[data-copy]')) {
    b.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(document.getElementById(b.dataset.copy).innerText);
        const old = b.textContent; b.textContent = 'copied';
        setTimeout(() => { b.textContent = old; }, 1200);
      } catch (_) { /* clipboard unavailable: the text is selectable */ }
    });
  }

  // matched-reward scatter: x = CLIP diversity, y = change in PickScore
  const rows = F.matched.map((r) => ({ label: r.label, passes: Number(r.passes),
    x: Number(r.clip), y: Number(r.dpick) }));
  const chart = document.querySelector('[data-chart="matched"]');
  if (chart && rows.length) {
    const W = 720, H = 380, m = { l: 64, r: 24, t: 20, b: 52 };
    const xs = rows.map((r) => r.x), ys = rows.map((r) => r.y);
    const x0 = Math.min(...xs) - 0.01, x1 = Math.max(...xs) + 0.01;
    const y0 = 0, y1 = Math.ceil(Math.max(...ys) + 0.2);
    const X = (v) => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r);
    const Y = (v) => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
    const esc = (s) => s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));
    const dots = rows.map((r) => {
      const hi = r.label.startsWith('Ours, τ = 0.96');
      const fill = hi ? '#3346d3' : r.passes > 1 ? '#ffffff' : '#5b616e';
      const stroke = hi ? '#2738b8' : '#5b616e';
      return `<circle cx="${X(r.x)}" cy="${Y(r.y)}" r="${hi ? 8 : 6}" fill="${fill}" stroke="${stroke}" stroke-width="2"><title>${esc(r.label)}: ${r.y.toFixed(2)} reward gain, ${r.x.toFixed(3)} CLIP diversity, ${r.passes} pass${r.passes > 1 ? 'es' : ''}</title></circle>`;
    }).join('');
    const ticks = Array.from({ length: y1 + 1 }, (_, k) => k).map((v) => {
      return `<text x="${m.l - 10}" y="${Y(v) + 4}" text-anchor="end" font-size="13" fill="#5b616e">${v.toFixed(1)}</text>`;
    }).join('');
    const legend = `<g font-size="13" fill="#2b2f38">
      <circle cx="${m.l}" cy="${H - 14}" r="6" fill="#ffffff" stroke="#5b616e" stroke-width="2"/><text x="${m.l + 12}" y="${H - 10}">two passes</text>
      <circle cx="${m.l + 120}" cy="${H - 14}" r="6" fill="#5b616e" stroke="#5b616e" stroke-width="2"/><text x="${m.l + 132}" y="${H - 10}">one pass</text>
      <circle cx="${m.l + 240}" cy="${H - 14}" r="8" fill="#3346d3" stroke="#2738b8" stroke-width="2"/><text x="${m.l + 254}" y="${H - 10}">late activation, τ = 0.96</text></g>`;
    chart.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Reward gain against CLIP diversity for the schedules in Table 2">
      <line x1="${m.l}" y1="${H - m.b}" x2="${W - m.r}" y2="${H - m.b}" stroke="#c9cdd6"/>
      <line x1="${m.l}" y1="${m.t}" x2="${m.l}" y2="${H - m.b}" stroke="#c9cdd6"/>
      ${ticks}
      <text x="${(m.l + W - m.r) / 2}" y="${H - 34}" text-anchor="middle" font-size="13" fill="#5b616e">CLIP diversity (higher is more diverse)</text>
      <text transform="translate(16 ${(m.t + H - m.b) / 2}) rotate(-90)" text-anchor="middle" font-size="13" fill="#5b616e">reward gain, PickScore</text>
      ${dots}${legend}</svg>`;
  }

  // the full matched table, from the same rows
  const host = document.querySelector('[data-table="matched"]');
  if (host && F.matched.length) {
    const cols = [['label', 'Sampling'], ['passes', 'Passes'], ['dpick', 'ΔPick'], ['lat', 'Lat.'],
      ['clip', 'CLIP'], ['dino', 'DINO'], ['vendiClip', 'Vendi CLIP'], ['vendiDino', 'Vendi DINO']];
    const t = document.createElement('table');
    t.innerHTML = `<thead><tr>${cols.map(([, h]) => `<th scope="col">${h}</th>`).join('')}</tr></thead>` +
      `<tbody>${F.matched.map((r) => `<tr>${cols.map(([k]) => `<td>${r[k]}</td>`).join('')}</tr>`).join('')}</tbody>`;
    host.append(t);
  }
})();
