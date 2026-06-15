/**
 * PhishGuard v3 — script.js
 *
 * Honest, clean JS:
 *  - Loads real model info from /model-stats → header + footer
 *  - Loads example emails from /examples → pill buttons
 *  - Renders 3-section results: Verdict → Why → Action
 *  - SVG gauge ring animation
 *  - LR feature weight bars (real ML transparency)
 *  - Near-boundary uncertainty flag
 *  - Collapsible advanced details
 */

'use strict';

/* ═══════════════════════════════════════════
   PARTICLES (subtle, not distracting)
═══════════════════════════════════════════ */
(function () {
  const canvas = document.getElementById('particle-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let W, H, pts = [], rid;
  const N = 40;
  const C = ['#60a5fa', '#a78bfa', '#f87171'];

  const resize = () => { W = canvas.width = innerWidth; H = canvas.height = innerHeight; };
  const mkpt   = () => ({
    x: Math.random()*W, y: Math.random()*H,
    r: Math.random()*1.2+0.3,
    vx:(Math.random()-.5)*.28, vy:(Math.random()-.5)*.28,
    a: Math.random()*.4+.08,
    c: C[~~(Math.random()*C.length)]
  });

  function draw() {
    ctx.clearRect(0, 0, W, H);
    pts.forEach(p => {
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
      ctx.fillStyle = p.c; ctx.globalAlpha = p.a; ctx.fill();
      p.x += p.vx; p.y += p.vy;
      if (p.x < -5) p.x = W+5; if (p.x > W+5) p.x = -5;
      if (p.y < -5) p.y = H+5; if (p.y > H+5) p.y = -5;
    });
    // Connecting lines (sparse)
    ctx.globalAlpha = 1;
    for (let i = 0; i < pts.length; i++) {
      for (let j = i+1; j < pts.length; j++) {
        const dx = pts[i].x-pts[j].x, dy = pts[i].y-pts[j].y;
        const d = Math.hypot(dx, dy);
        if (d < 100) {
          ctx.beginPath();
          ctx.moveTo(pts[i].x, pts[i].y); ctx.lineTo(pts[j].x, pts[j].y);
          ctx.strokeStyle = '#60a5fa';
          ctx.globalAlpha = (1-d/100)*0.06;
          ctx.lineWidth = 0.5; ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;
    rid = requestAnimationFrame(draw);
  }

  window.addEventListener('resize', () => { cancelAnimationFrame(rid); resize(); draw(); });
  resize();
  pts = Array.from({length: N}, mkpt);
  draw();
})();


/* ═══════════════════════════════════════════
   ELEMENT REFS
═══════════════════════════════════════════ */
const emailInput   = document.getElementById('email-input');
const charCount    = document.getElementById('char-count');
const clearBtn     = document.getElementById('clear-btn');
const analyzeBtn   = document.getElementById('analyze-btn');
const results      = document.getElementById('results');
const againBtn     = document.getElementById('again-btn');

// Verdict
const verdictEl    = document.getElementById('verdict');
const vIcon        = document.getElementById('v-icon');
const vLabel       = document.getElementById('v-label');
const vConfidence  = document.getElementById('v-confidence');
const gaugeArc     = document.getElementById('gauge-arc');
const gaugePct     = document.getElementById('gauge-pct');
const boundaryWarn = document.getElementById('boundary-warn');

// Why
const modelBadge   = document.getElementById('model-type-badge');
const weightBlock  = document.getElementById('weight-block');
const weightBars   = document.getElementById('weight-bars');
const reasonsList  = document.getElementById('reasons-list');

// Why flagged
const whyFlaggedBlock = document.getElementById('why-flagged-block');
const wfCount         = document.getElementById('wf-count');
const wfUrlBadge      = document.getElementById('wf-url-badge');
const wfUrlList       = document.getElementById('wf-url-list');
const wfUrlEmpty      = document.getElementById('wf-url-empty');
const wfUrgentBadge   = document.getElementById('wf-urgent-badge');
const wfUrgentTags    = document.getElementById('wf-urgent-tags');
const wfUrgentEmpty   = document.getElementById('wf-urgent-empty');
const wfKwBadge       = document.getElementById('wf-kw-badge');
const wfKwTags        = document.getElementById('wf-kw-tags');
const wfKwEmpty       = document.getElementById('wf-kw-empty');

// Action
const actionBlock  = document.getElementById('action-block');
const actionsList  = document.getElementById('actions-list');

// Advanced
const annotated    = document.getElementById('annotated-email');
const sigTbody     = document.getElementById('signals-tbody');

// Meta
const headerMeta   = document.getElementById('header-meta');
const footerModel  = document.getElementById('footer-model');


/* ═══════════════════════════════════════════
   ON LOAD: model stats
═══════════════════════════════════════════ */
async function loadMeta() {
  try {
    const sr = await fetch('/model-stats');
    if (sr.ok) {
      const s = await sr.json();
      headerMeta.innerHTML = `
        <span class="header-dot"></span>
        ${s.model_type || 'Model'} · CV F1 ${s.cv_f1}%
      `;
      footerModel.innerHTML = `
        <span>Model: ${s.model_type}</span>
        <span>Vectorizer: ${s.vectorizer}</span>
        <span>Dataset: ${s.dataset_size} emails</span>
        <span>CV F1: ${s.cv_f1}% · ROC-AUC: ${s.roc_auc}%</span>
      `;
      footerModel.title = s.note || '';
      window._modelType = s.model_type || '';
    }
  } catch (_) {
    headerMeta.innerHTML = '<span class="header-dot"></span>Model active';
  }
}
loadMeta();



/* ═══════════════════════════════════════════
   CHAR COUNT
═══════════════════════════════════════════ */
function updateCharCount() {
  const n = emailInput.value.length;
  charCount.textContent = `${n.toLocaleString()} char${n !== 1 ? 's' : ''}`;
}
emailInput.addEventListener('input', updateCharCount);

clearBtn.addEventListener('click', () => {
  emailInput.value = '';
  updateCharCount();
  hideResults();
  emailInput.focus();
});


/* ═══════════════════════════════════════════
   HELPERS
═══════════════════════════════════════════ */
const hideResults = () => {
  results.classList.add('hidden');
  if (whyFlaggedBlock) whyFlaggedBlock.classList.add('hidden');
};
const showResults = () => {
  results.classList.remove('hidden');
  setTimeout(() => results.scrollIntoView({ behavior: 'smooth', block: 'start' }), 60);
};

const setLoading = on => {
  analyzeBtn.disabled = on;
  analyzeBtn.classList.toggle('loading', on);
};

function escapeHtml(str) {
  if (!str) return '';
  return str.toString()
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}

function animNum(el, target, dur=900) {
  const t0 = performance.now();
  const step = now => {
    const p = Math.min((now-t0)/dur, 1);
    const e = 1 - Math.pow(1-p, 3);
    el.textContent = Math.round(target * e);
    if (p < 1) requestAnimationFrame(step);
    else el.textContent = target;
  };
  requestAnimationFrame(step);
}

function getRiskColor(level) {
  return {Low:'#34d399', Medium:'#fbbf24', High:'#f87171'}[level] || '#60a5fa';
}

function toast(msg) {
  const t = document.createElement('div');
  t.textContent = msg;
  Object.assign(t.style, {
    position:'fixed', bottom:'22px', left:'50%', transform:'translateX(-50%)',
    background:'rgba(248,113,113,0.9)', color:'#fff',
    padding:'10px 20px', borderRadius:'100px',
    fontSize:'0.83rem', fontFamily:'Inter,sans-serif', fontWeight:'600',
    zIndex:'9999', boxShadow:'0 4px 20px rgba(0,0,0,0.5)',
    backdropFilter:'blur(10px)', transition:'opacity 0.4s',
  });
  document.body.appendChild(t);
  setTimeout(() => t.style.opacity='0', 2800);
  setTimeout(() => t.remove(), 3300);
}

function shakeInput() {
  emailInput.style.borderColor = '#f87171';
  emailInput.style.boxShadow = '0 0 0 3px rgba(248,113,113,0.18)';
  setTimeout(() => { emailInput.style.borderColor=''; emailInput.style.boxShadow=''; }, 1000);
}


/* ═══════════════════════════════════════════
   RENDER RESULTS
═══════════════════════════════════════════ */
function render(data) {
  const isPhishing = data.is_phishing;
  const prob       = data.probability;     // 0-100, capped at 97
  const risk       = data.risk_score;      // 0-100 weighted
  const riskLevel  = data.risk_level;
  const riskColor  = getRiskColor(riskLevel);

  /* ── ① Verdict ── */
  verdictEl.className = `verdict-block ${isPhishing ? 'phishing' : 'safe'}`;
  vIcon.textContent   = isPhishing ? '🚨' : '✅';
  vLabel.textContent  = isPhishing ? 'Phishing detected' : 'Looks safe';

  // Honest confidence label — never "100% confident"
  vConfidence.textContent = `${data.confidence_label} · ${prob}% phishing probability`;

  // Gauge ring (circumference = 2π×32 ≈ 201)
  const CIRC = 201;
  const offset = CIRC - (risk / 100) * CIRC;
  gaugeArc.style.stroke = riskColor;
  gaugeArc.style.strokeDashoffset = CIRC; // reset
  gaugePct.style.color = riskColor;
  requestAnimationFrame(() => {
    setTimeout(() => { gaugeArc.style.strokeDashoffset = offset; }, 50);
  });
  animNum(gaugePct, Math.round(risk));

  // Boundary warning
  data.near_boundary
    ? boundaryWarn.classList.remove('hidden')
    : boundaryWarn.classList.add('hidden');

  /* ── ② Why Flagged Block ── */
  if (whyFlaggedBlock) {
    const fi = data.flagged_items || { urls: [], urgent_words: [], phishing_keywords: [] };
    const numUrls = (fi.urls || []).length;
    const numUrgent = (fi.urgent_words || []).length;
    const numKws = (fi.phishing_keywords || []).length;
    const totalFlagged = numUrls + numUrgent + numKws;

    wfCount.textContent = `${totalFlagged} threat signal${totalFlagged !== 1 ? 's' : ''}`;

    // URLs
    wfUrlBadge.textContent = numUrls;
    wfUrlList.innerHTML = '';
    if (numUrls === 0) {
      wfUrlEmpty.classList.remove('hidden');
    } else {
      wfUrlEmpty.classList.add('hidden');
      fi.urls.forEach(url => {
        const li = document.createElement('li');
        li.className = 'wf-item';
        li.textContent = url;
        wfUrlList.appendChild(li);
      });
    }

    // Urgent Language
    wfUrgentBadge.textContent = numUrgent;
    wfUrgentTags.innerHTML = '';
    if (numUrgent === 0) {
      wfUrgentEmpty.classList.remove('hidden');
    } else {
      wfUrgentEmpty.classList.add('hidden');
      fi.urgent_words.forEach(w => {
        const span = document.createElement('span');
        span.className = 'wf-tag urgent';
        span.textContent = w;
        wfUrgentTags.appendChild(span);
      });
    }

    // Phishing Keywords
    wfKwBadge.textContent = numKws;
    wfKwTags.innerHTML = '';
    if (numKws === 0) {
      wfKwEmpty.classList.remove('hidden');
    } else {
      wfKwEmpty.classList.add('hidden');
      fi.phishing_keywords.forEach(w => {
        const span = document.createElement('span');
        span.className = 'wf-tag keyword';
        span.textContent = w;
        wfKwTags.appendChild(span);
      });
    }

    whyFlaggedBlock.classList.remove('hidden');
  }

  /* ── ② Why ── */
  modelBadge.textContent = window._modelType || 'ML Model';

  // Real feature weight bars
  const fw = data.feature_weights || [];
  if (fw.length) {
    weightBlock.classList.remove('hidden');
    weightBars.innerHTML = '';
    const maxW = Math.max(...fw.map(f => f.weight), 0.001);
    fw.forEach((f, i) => {
      const pct = (f.weight / maxW * 100).toFixed(1);
      const row = document.createElement('div');
      row.className = 'wbar-row';
      row.style.animationDelay = `${i * 60}ms`;
      row.innerHTML = `
        <span class="wbar-word" title="${f.word}">${f.word}</span>
        <div class="wbar-track">
          <div class="wbar-fill ${f.direction}" style="width:0%"
               data-pct="${pct}"></div>
        </div>
        <span class="wbar-val">${f.weight.toFixed(3)}</span>
      `;
      weightBars.appendChild(row);
    });
    // Animate bars after DOM paint
    requestAnimationFrame(() => {
      setTimeout(() => {
        weightBars.querySelectorAll('.wbar-fill').forEach(bar => {
          bar.style.width = bar.dataset.pct + '%';
        });
      }, 80);
    });
  } else {
    weightBlock.classList.add('hidden');
  }

  // Top reasons (3-5 only, no fluff)
  reasonsList.innerHTML = '';
  (data.reasons || []).forEach((r, i) => {
    const li = document.createElement('li');
    li.className = 'reason-item';
    li.style.animationDelay = `${i * 70}ms`;
    li.innerHTML = `
      <span class="reason-icon" aria-hidden="true">${r.icon || '•'}</span>
      <span class="reason-text">${r.text}</span>
    `;
    reasonsList.appendChild(li);
  });

  /* ── ③ Action ── */
  actionBlock.className = `section-block action-block ${isPhishing ? 'danger-action' : 'safe-action'}`;
  actionsList.innerHTML = '';
  (data.actions || []).forEach(a => {
    const li = document.createElement('li');
    li.className = 'action-item';
    li.textContent = a;
    actionsList.appendChild(li);
  });

  /* ── Advanced: Annotated email ── */
  annotated.innerHTML = data.highlighted || '';

  /* ── Advanced: Signals table ── */
  const excl    = data.exclamation_count || 0;
  const urlCnt  = (data.urls || []).length;
  const kwCnt   = (data.found_keywords || []).length;
  const ipUrl   = data.has_ip_url;
  const eLen    = data.email_length;

  sigTbody.innerHTML = `
    <tr><td>URLs detected</td><td class="${urlCnt > 0 ? 'sig-warning' : 'sig-ok'}">${urlCnt}</td></tr>
    <tr><td>IP-based URL</td><td class="${ipUrl ? 'sig-danger' : 'sig-ok'}">${ipUrl ? 'Yes' : 'No'}</td></tr>
    <tr><td>Phishing keywords</td><td class="${kwCnt > 3 ? 'sig-danger' : kwCnt > 0 ? 'sig-warning' : 'sig-ok'}">${kwCnt}</td></tr>
    <tr><td>Exclamation marks</td><td class="${excl > 3 ? 'sig-warning' : 'sig-ok'}">${excl}</td></tr>
    <tr><td>Email length</td><td class="sig-ok">${eLen} chars</td></tr>
    <tr><td>ML probability (phishing)</td><td class="${prob > 70 ? 'sig-danger' : prob > 40 ? 'sig-warning' : 'sig-ok'}">${prob}%</td></tr>
  `;

  showResults();
}


/* ═══════════════════════════════════════════
   ANALYZE
═══════════════════════════════════════════ */
analyzeBtn.addEventListener('click', async () => {
  const text = emailInput.value.trim();
  if (!text) { shakeInput(); emailInput.focus(); return; }

  setLoading(true);
  hideResults();

  try {
    const res = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email_text: text }),
    });
    if (!res.ok) {
      const e = await res.json().catch(() => ({}));
      throw new Error(e.error || `HTTP ${res.status}`);
    }
    render(await res.json());
  } catch (err) {
    toast('Error: ' + err.message);
    console.error(err);
  } finally {
    setLoading(false);
  }
});

againBtn.addEventListener('click', () => {
  hideResults();
  emailInput.value = '';
  updateCharCount();
  emailInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
  emailInput.focus();
});

// Ctrl+Enter shortcut
emailInput.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') analyzeBtn.click();
});
