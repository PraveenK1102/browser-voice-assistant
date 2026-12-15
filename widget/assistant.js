// Voice assistant widget: speech-to-text + small LLM, 100% in the visitor's browser.
//
// Embed on any site:
//   <script type="module" src="https://YOUR-USER.github.io/YOUR-REPO/widget/assistant.js"
//           data-site-name="My Shop" data-language="auto"></script>
//
// Or mount by hand:
//   import { mountAssistant } from '.../widget/assistant.js';
//   mountAssistant({ siteName: 'My Shop' });

import { STT_MODELS, LLM_MODELS, MT_MODEL, dtypeFor, detectDevice, defaultModels } from './models.js';

const LANGS = {
  auto: { label: 'Auto (English / தமிழ்)', whisper: 'auto' },
  english: { label: 'English', whisper: 'english' },
  tamil: { label: 'தமிழ் Tamil', whisper: 'tamil' },
};

// ---------- worker plumbing ----------

function createWorker() {
  // A tiny blob wrapper lets the worker run even when this script is embedded
  // on another domain (workers must otherwise be same-origin).
  const url = new URL('./worker.js', import.meta.url).href;
  const blob = new Blob([`import ${JSON.stringify(url)};`], { type: 'text/javascript' });
  return new Worker(URL.createObjectURL(blob), { type: 'module' });
}

// One worker per model kind. Each worker gets its own ONNX Runtime WASM heap
// (max 4 GB); with all three models in one worker the heap ran out of memory.
const KIND_OF = { transcribe: 'stt', generate: 'llm', translate: 'mt' };

class Engine {
  constructor(onEvent) {
    this.onEvent = onEvent;
    this.workers = {};
    this.pending = new Map();
    this.nextId = 1;
    this.readyKinds = new Map(); // kind -> { promise, resolve, reject }
  }

  _worker(kind) {
    if (this.workers[kind]) return this.workers[kind];
    const worker = createWorker();
    const booted = new Promise((resolve) => {
      worker.onmessage = (e) => (e.data.type === 'boot' ? resolve() : this._handle(e.data));
    });
    worker.onerror = (e) => this.onEvent({ type: 'error', kind, message: e.message || 'Worker failed to start' });
    return (this.workers[kind] = { worker, booted });
  }

  _handle(msg) {
    if (msg.type === 'ready' || (msg.type === 'error' && msg.kind && !msg.id)) {
      const w = this.readyKinds.get(msg.kind);
      if (w) msg.type === 'ready' ? w.resolve(msg) : w.reject(new Error(msg.message));
    }
    if (msg.id && this.pending.has(msg.id)) {
      const p = this.pending.get(msg.id);
      if (msg.type === 'token') p.onToken?.(msg.text);
      if (msg.type === 'result') { this.pending.delete(msg.id); p.resolve(msg); }
      if (msg.type === 'error') { this.pending.delete(msg.id); p.reject(new Error(msg.message)); }
    }
    this.onEvent(msg);
  }

  load(kind, model, device, dtype) {
    if (this.readyKinds.has(kind)) return this.readyKinds.get(kind).promise;
    let resolve, reject;
    const promise = new Promise((a, b) => { resolve = a; reject = b; });
    this.readyKinds.set(kind, { promise, resolve, reject });
    promise.catch(() => this.readyKinds.delete(kind));
    const { worker, booted } = this._worker(kind);
    booted.then(() => worker.postMessage({ type: 'load', kind, model, device, dtype }));
    return promise;
  }

  call(type, payload, onToken) {
    const id = this.nextId++;
    const { worker } = this._worker(KIND_OF[type]);
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onToken });
      worker.postMessage({ type, id, ...payload });
    });
  }
}

// ---------- audio ----------

class Recorder {
  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    this.chunks = [];
    this.rec = new MediaRecorder(this.stream);
    this.rec.ondataavailable = (e) => e.data.size && this.chunks.push(e.data);
    this.rec.start();
  }

  async stop() {
    const done = new Promise((r) => (this.rec.onstop = r));
    this.rec.stop();
    await done;
    this.stream.getTracks().forEach((t) => t.stop());
    const blob = new Blob(this.chunks, { type: this.rec.mimeType });
    const ctx = new AudioContext({ sampleRate: 16000 }); // Whisper expects 16 kHz mono
    try {
      const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
      return buf.getChannelData(0).slice();
    } finally {
      ctx.close();
    }
  }
}

// ---------- page understanding ----------

function readPage(maxChars = 2500) {
  const root = document.querySelector('main') || document.body;
  const clone = root.cloneNode(true);
  clone.querySelectorAll('script,style,noscript,svg,nav,footer,[data-assistant-root]').forEach((n) => n.remove());
  const text = (clone.innerText || clone.textContent || '').replace(/\s+/g, ' ').trim().slice(0, maxChars);
  const desc = document.querySelector('meta[name="description"]')?.content || '';
  const seen = new Set();
  const links = [];
  for (const a of document.querySelectorAll('a[href]')) {
    if (a.closest('[data-assistant-root]')) continue;
    const label = (a.innerText || a.getAttribute('aria-label') || '').replace(/\s+/g, ' ').trim();
    const href = a.href;
    if (!label || label.length > 60 || seen.has(href) || href.startsWith('javascript:')) continue;
    seen.add(href);
    links.push({ label, href });
    if (links.length >= 30) break;
  }
  return { title: document.title, desc, text, links };
}

function buildSystemPrompt(siteName, page) {
  const linkList = page.links.map((l) => `- ${l.label}`).join('\n') || '(none)';
  return [
    `You are the voice assistant of the website "${siteName}". Answer the visitor's question using only the website information below. If it is not there, say you are not sure. Answer in the visitor's language (English or Tamil), in one or two short sentences.`,
    `Begin every reply with a tag: [ANSWER], or [GO: link name] to open one of the links below, or [CONTACT] if they want a human.`,
    ``,
    `# Website information`,
    `Title: ${page.title}`,
    page.desc ? `Description: ${page.desc}` : '',
    `Content: ${page.text}`,
    ``,
    `# Links`,
    linkList,
  ].filter((l) => l !== '').join('\n');
}

// Small models follow examples far better than instructions, so show two worked turns.
function fewShot(siteName, page) {
  const shots = [];
  if (page.links[0]) {
    shots.push(
      { role: 'user', content: `Take me to the ${page.links[0].label} page` },
      { role: 'assistant', content: `[GO: ${page.links[0].label}] Opening ${page.links[0].label}.` },
    );
  }
  shots.push(
    { role: 'user', content: 'What is this website about?' },
    { role: 'assistant', content: `[ANSWER] This is the website of ${siteName}.` },
  );
  return shots;
}

// Match the model's link name (or number) to a real link on the page.
function findLink(name, links) {
  const n = name.trim().toLowerCase();
  if (!n) return null;
  if (/^\d+$/.test(n)) return links[Number(n) - 1] || null;
  return links.find((l) => l.label.toLowerCase() === n)
    || links.find((l) => l.label.toLowerCase().includes(n) || n.includes(l.label.toLowerCase()))
    || null;
}

function parseReply(raw, links) {
  let text = raw.replace(/<think>[\s\S]*?<\/think>/g, '').trim();
  let intent = 'answer';
  let link = null;
  const m = text.match(/^\s*\[(ANSWER|GO:?\s*([^\]]*)|CONTACT)\]\s*/i);
  if (m) {
    text = text.slice(m[0].length);
    if (m[2] !== undefined) { intent = 'navigate'; link = findLink(m[2], links); }
    else if (/contact/i.test(m[1])) intent = 'contact';
  }
  return { intent, link, text: text.trim() };
}

// ---------- UI ----------

const CSS = `
:host { all: initial; }
* { box-sizing: border-box; font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans Tamil", sans-serif; }
.fab { position: fixed; right: 20px; bottom: 20px; width: 60px; height: 60px; border-radius: 50%;
  border: 0; background: var(--accent); color: #fff; cursor: pointer; box-shadow: 0 6px 20px rgba(0,0,0,.25);
  display: grid; place-items: center; z-index: 2147483000; }
.fab svg { width: 28px; height: 28px; }
.panel { position: fixed; right: 20px; bottom: 92px; width: min(380px, calc(100vw - 40px));
  max-height: min(600px, calc(100vh - 120px)); background: #fff; color: #1b1b1f; border-radius: 16px;
  box-shadow: 0 12px 40px rgba(0,0,0,.25); display: none; flex-direction: column; overflow: hidden;
  z-index: 2147483000; font-size: 14px; }
.panel.open { display: flex; }
header { padding: 12px 14px; background: var(--accent); color: #fff; display: flex; align-items: center; gap: 8px; }
header b { flex: 1; font-size: 15px; }
header button { background: rgba(255,255,255,.2); color: #fff; border: 0; border-radius: 8px; padding: 4px 8px; cursor: pointer; }
.bar { padding: 8px 14px; border-bottom: 1px solid #eee; display: flex; gap: 8px; align-items: center; }
select { flex: 1; padding: 6px; border-radius: 8px; border: 1px solid #ccc; font-size: 13px; background: #fff; color: inherit; }
.status { padding: 6px 14px; font-size: 12px; color: #555; min-height: 18px; }
.progress { height: 4px; background: #eee; margin: 0 14px; border-radius: 2px; overflow: hidden; display: none; }
.progress.on { display: block; }
.progress i { display: block; height: 100%; width: 0; background: var(--accent); transition: width .2s; }
.log { flex: 1; overflow-y: auto; padding: 10px 14px; display: flex; flex-direction: column; gap: 8px; min-height: 140px; }
.msg { padding: 8px 11px; border-radius: 12px; max-width: 88%; line-height: 1.45; white-space: pre-wrap; word-wrap: break-word; }
.me { align-self: flex-end; background: var(--accent); color: #fff; border-bottom-right-radius: 4px; }
.bot { align-self: flex-start; background: #f1f1f4; border-bottom-left-radius: 4px; }
.meta { font-size: 11px; color: #888; margin-top: 2px; }
.msg a.go { display: table; clear: both; margin-top: 6px; padding: 4px 10px; border-radius: 8px; background: #fff; color: var(--accent); text-decoration: none; border: 1px solid var(--accent); }
.hint { color: #777; font-size: 13px; text-align: center; margin: auto 0; }
form { display: flex; gap: 6px; padding: 10px; border-top: 1px solid #eee; }
input { flex: 1; padding: 9px 11px; border-radius: 10px; border: 1px solid #ccc; font-size: 14px; color: inherit; background: #fff; }
.mic { width: 40px; border-radius: 10px; border: 0; background: var(--accent); color: #fff; cursor: pointer; display: grid; place-items: center; }
.mic.rec { background: #d22; animation: pulse 1s infinite; }
.mic:disabled { opacity: .5; cursor: wait; }
.mic svg { width: 20px; height: 20px; }
@keyframes pulse { 50% { opacity: .6; } }
.settings { display: none; padding: 10px 14px; border-bottom: 1px solid #eee; font-size: 12px; gap: 6px; flex-direction: column; background: #fafafa; }
.settings.open { display: flex; }
.settings label { display: flex; flex-direction: column; gap: 3px; }
.settings .row { display: flex; gap: 6px; align-items: center; justify-content: space-between; }
.settings button { padding: 5px 9px; border-radius: 8px; border: 1px solid #ccc; background: #fff; cursor: pointer; }
`;

const MIC_SVG = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.92V21h2v-3.08A7 7 0 0 0 19 11h-2z"/></svg>';

function fmtMB(bytes) { return `${Math.round(bytes / 1048576)} MB`; }

export async function mountAssistant(opts = {}) {
  const cfg = {
    siteName: opts.siteName || document.title || location.hostname,
    language: opts.language || 'auto',
    accent: opts.accent || '#5b3df5',
    open: !!opts.open,
    greeting: opts.greeting || 'Hi! Tap the mic and ask me anything about this website, in English or Tamil.',
  };

  const host = document.createElement('div');
  host.setAttribute('data-assistant-root', '');
  const shadow = host.attachShadow({ mode: 'open' });
  shadow.innerHTML = `
    <style>${CSS}</style>
    <button class="fab" aria-label="Open voice assistant">${MIC_SVG}</button>
    <section class="panel" role="dialog" aria-label="Voice assistant">
      <header><b></b><button class="gear" title="Settings">⚙</button><button class="close" title="Close">✕</button></header>
      <div class="settings">
        <div class="row"><span class="dev"></span></div>
        <label>Speech model <select class="stt"></select></label>
        <label>Language model <select class="llm"></select></label>
        <div class="row"><span class="usage"></span><button class="clear">Delete downloaded models</button></div>
      </div>
      <div class="bar"><select class="lang"></select></div>
      <div class="status"></div>
      <div class="progress"><i></i></div>
      <div class="log"><div class="hint"></div></div>
      <form><input placeholder="Type or tap the mic…" aria-label="Message"><button class="mic" type="button" aria-label="Record">${MIC_SVG}</button></form>
    </section>`;
  document.body.appendChild(host);
  host.style.setProperty('--accent', cfg.accent);

  const $ = (s) => shadow.querySelector(s);
  const panel = $('.panel'), log = $('.log'), status = $('.status'), bar = $('.progress'), barFill = $('.progress i');
  const micBtn = $('.mic'), input = $('input'), langSel = $('.lang'), sttSel = $('.stt'), llmSel = $('.llm');
  $('header b').textContent = cfg.siteName;
  $('.hint').textContent = cfg.greeting;

  for (const [k, v] of Object.entries(LANGS)) langSel.add(new Option(v.label, k, false, k === cfg.language));

  const info = await detectDevice();
  const stored = JSON.parse(localStorage.getItem('va-models') || 'null');
  let chosen = stored && STT_MODELS[stored.stt] && LLM_MODELS[stored.llm] ? stored : defaultModels(info, cfg.language);
  const fill = (sel, table, cur) => {
    for (const [k, v] of Object.entries(table)) sel.add(new Option(`${v.label} · ~${v.approxMB[info.device]} MB`, k, false, k === cur));
  };
  fill(sttSel, STT_MODELS, chosen.stt);
  fill(llmSel, LLM_MODELS, chosen.llm);
  $('.dev').textContent = `This device: ${info.webgpu ? 'WebGPU (graphics card)' : 'CPU only (WASM, slower)'} · tier ${info.tier}`;

  const setStatus = (t) => (status.textContent = t);
  const showProgress = (pct) => {
    bar.classList.toggle('on', pct != null && pct < 100);
    if (pct != null) barFill.style.width = `${pct.toFixed(1)}%`;
  };

  async function refreshUsage() {
    try {
      const keys = await caches.keys();
      const has = keys.includes('transformers-cache');
      const est = await navigator.storage.estimate();
      $('.usage').textContent = `Stored on this device for this site: ${fmtMB(est.usage || 0)}${has ? '' : ' (no models yet)'}`;
    } catch { $('.usage').textContent = ''; }
  }

  // Progress per kind: aggregate file progress events into one bar.
  const files = { stt: {}, llm: {}, mt: {} };
  let loadingKind = null;
  const engine = new Engine((m) => {
    if (m.type === 'progress' && m.kind) {
      const kindName = { stt: 'speech model', llm: 'language model', mt: 'Tamil translator' }[m.kind];
      // progress_total can over-estimate the size, so sum the per-file progress instead.
      if (m.status === 'progress' && m.file) {
        files[m.kind][m.file] = { loaded: m.loaded, total: m.total };
        const all = Object.values(files[m.kind]);
        const loaded = all.reduce((a, f) => a + (f.loaded || 0), 0);
        const total = all.reduce((a, f) => a + (f.total || 0), 0);
        if (total) {
          showProgress((loaded / total) * 100);
          setStatus(`Downloading ${kindName}: ${fmtMB(loaded)} / ${fmtMB(total)} (only the first time)`);
        }
      }
    } else if (m.type === 'ready') {
      showProgress(null);
      setStatus(`${{ stt: 'Speech model', llm: 'Language model', mt: 'Tamil translator' }[m.kind]} ready (${m.device}).`);
      refreshUsage();
    } else if (m.type === 'fallback') {
      setStatus('Graphics card could not run the model, switching to CPU (slower)…');
    } else if (m.type === 'error' && !m.id) {
      showProgress(null);
      setStatus(`Error: ${m.message}`);
    }
  });

  function ensure(kind) {
    if (kind === 'mt') {
      setStatus('Preparing Tamil translator…');
      return engine.load('mt', MT_MODEL.id, MT_MODEL.device, MT_MODEL.dtype);
    }
    const key = kind === 'stt' ? chosen.stt : chosen.llm;
    const table = kind === 'stt' ? STT_MODELS : LLM_MODELS;
    loadingKind = kind;
    setStatus(`Preparing ${kind === 'stt' ? 'speech' : 'language'} model…`);
    return engine.load(kind, table[key].id, info.device, dtypeFor(kind, info.device, info.shaderF16));
  }

  function addMsg(cls, text) {
    $('.hint')?.remove();
    const d = document.createElement('div');
    d.className = `msg ${cls}`;
    d.textContent = text;
    log.appendChild(d);
    log.scrollTop = log.scrollHeight;
    return d;
  }
  function addMeta(el, text) {
    const m = document.createElement('div');
    m.className = 'meta';
    m.textContent = text;
    el.appendChild(m);
  }

  let busy = false;
  const history = [];

  const TAMIL_RE = /[\u0B80-\u0BFF]/;
  const translate = async (text, from, to) => {
    await ensure('mt'); // lazy: only downloaded the first time someone uses Tamil
    setStatus(from === 'tamil' ? 'Translating your question…' : 'Translating the answer to Tamil…');
    const res = await engine.call('translate', { text, src: MT_MODEL.codes[from], tgt: MT_MODEL.codes[to] });
    return res.text;
  };

  // question: English text for the LLM. original/lang: what the visitor actually said.
  async function ask(question, { original = null, lang = null } = {}) {
    if (!question && !original) return;
    busy = true; micBtn.disabled = true;
    if (!lang) lang = TAMIL_RE.test(question) ? 'tamil' : 'english';
    if (lang === 'tamil' && !original) original = question;
    const meBubble = addMsg('me', original || question);
    const bubble = addMsg('bot', '…');
    try {
      if (lang === 'tamil' && (!question || TAMIL_RE.test(question))) question = await translate(original, 'tamil', 'english');
      if (lang === 'tamil') addMeta(meBubble, `English: ${question}`);
      await ensure('llm'); // lazy: the LLM downloads only when first needed
      setStatus('Thinking…');
      const page = readPage();
      const messages = [
        { role: 'system', content: buildSystemPrompt(cfg.siteName, page) },
        ...fewShot(cfg.siteName, page),
        ...history.slice(-4),
        { role: 'user', content: question },
      ];
      let raw = '';
      const res = await engine.call('generate', {
        messages,
        chatKwargs: LLM_MODELS[chosen.llm].chatKwargs,
        maxNewTokens: 200,
      }, (t) => {
        raw += t;
        bubble.textContent = parseReply(raw, page.links).text || '…';
        log.scrollTop = log.scrollHeight;
      });
      const reply = parseReply(res.text || raw, page.links);
      let ms = res.ms;
      bubble.textContent = reply.text || '(no answer)';
      if (lang === 'tamil' && reply.text) {
        const t0 = performance.now();
        const tamil = await translate(reply.text, 'english', 'tamil');
        ms += performance.now() - t0;
        bubble.textContent = tamil;
        addMeta(bubble, `English: ${reply.text}`);
      }
      if (reply.intent === 'navigate' && reply.link) {
        const a = document.createElement('a');
        a.className = 'go'; a.href = reply.link.href; a.textContent = `Open “${reply.link.label}” →`;
        bubble.appendChild(a);
      }
      addMeta(bubble, `intent: ${reply.intent} · ${(ms / 1000).toFixed(1)}s on your device`);
      history.push({ role: 'user', content: question }, { role: 'assistant', content: reply.text });
      setStatus('');
    } catch (err) {
      bubble.textContent = `Sorry, something went wrong: ${err.message}`;
      setStatus('');
    } finally {
      busy = false; micBtn.disabled = false;
    }
  }

  const recorder = new Recorder();
  let recording = false;
  micBtn.addEventListener('click', async () => {
    if (busy) return;
    if (!recording) {
      try {
        const sttReady = ensure('stt'); // start downloading while the visitor talks
        await recorder.start();
        recording = true; micBtn.classList.add('rec');
        setStatus('Listening… tap the mic again to stop.');
        sttReady.then(() => recording && setStatus('Listening… tap again to stop.')).catch(() => {});
        // Warm the LLM in the background once speech is ready, so the answer comes faster.
        sttReady.then(() => ensure('llm')).catch(() => {});
      } catch (err) {
        setStatus(`Microphone unavailable: ${err.message}`);
      }
      return;
    }
    recording = false; micBtn.classList.remove('rec');
    busy = true; micBtn.disabled = true;
    try {
      const audio = await recorder.stop();
      setStatus('Waiting for speech model…');
      await ensure('stt');
      setStatus('Transcribing…');
      const res = await engine.call('transcribe', { audio, language: LANGS[langSel.value].whisper });
      busy = false; micBtn.disabled = false;
      if (!res.text && !res.original) { setStatus('I did not catch that. Try again?'); return; }
      setStatus(`Heard you (${res.lang}) in ${(res.ms / 1000).toFixed(1)}s.`);
      await ask(res.text, { original: res.lang === 'tamil' ? res.original : null, lang: res.lang });
    } catch (err) {
      setStatus(`Error: ${err.message}`);
    } finally {
      busy = false; micBtn.disabled = false;
    }
  });

  $('form').addEventListener('submit', (e) => {
    e.preventDefault();
    if (busy) return;
    const q = input.value.trim();
    input.value = '';
    ask(q);
  });

  const toggle = (open) => {
    panel.classList.toggle('open', open);
    if (open) { refreshUsage(); input.focus(); }
  };
  $('.fab').addEventListener('click', () => toggle(!panel.classList.contains('open')));
  $('.close').addEventListener('click', () => toggle(false));
  $('.gear').addEventListener('click', () => $('.settings').classList.toggle('open'));
  const saveModels = () => {
    chosen = { stt: sttSel.value, llm: llmSel.value };
    localStorage.setItem('va-models', JSON.stringify(chosen));
    setStatus('Model choice saved. Reload the page to use it.');
  };
  sttSel.addEventListener('change', saveModels);
  llmSel.addEventListener('change', saveModels);
  $('.clear').addEventListener('click', async () => {
    await caches.delete('transformers-cache');
    localStorage.removeItem('va-models');
    setStatus('Downloaded models deleted from this device. Reload the page.');
    refreshUsage();
  });

  // Ask the browser not to evict the models when space runs low.
  navigator.storage?.persist?.().catch(() => {});

  if (cfg.open) toggle(true);
  // Transcribe raw 16 kHz mono audio (Float32Array) without the mic, e.g. for testing.
  async function transcribe(audio, language = langSel.value) {
    await ensure('stt');
    return engine.call('transcribe', { audio, language: LANGS[language]?.whisper ?? language });
  }

  return { ask, transcribe, open: () => toggle(true), close: () => toggle(false), info };
}

// Auto-mount when included with a <script data-site-name=...> tag.
const tag = [...document.querySelectorAll('script[type="module"][src]')].find(
  (s) => new URL(s.src, location.href).href === import.meta.url,
);
if (tag && !tag.hasAttribute('data-manual')) {
  const go = async () => (window.voiceAssistant = await mountAssistant({
    siteName: tag.dataset.siteName,
    language: tag.dataset.language,
    accent: tag.dataset.accent,
    greeting: tag.dataset.greeting,
    open: tag.hasAttribute('data-open'),
  }));
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', go) : go();
}
