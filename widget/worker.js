// Runs speech-to-text and the LLM off the main thread so the page stays smooth.
// Messages in:  {type:'load', kind:'stt'|'llm', model, device, dtype}
//               {type:'transcribe', id, audio:Float32Array, language}
//               {type:'generate', id, messages, chatKwargs, maxNewTokens}
// Messages out: {type:'progress', kind, ...}, {type:'ready', kind},
//               {type:'token', id, text}, {type:'result', id, ...}, {type:'error', ...}

import { TJS_URL } from './models.js';

const { pipeline, TextStreamer, Tensor, env } = await import(TJS_URL);

env.allowLocalModels = false;
env.useBrowserCache = true; // models are kept in Cache API ("transformers-cache")

const pipes = { stt: null, llm: null, mt: null };
const loading = { stt: null, llm: null, mt: null };
const TASKS = { stt: 'automatic-speech-recognition', llm: 'text-generation', mt: 'translation' };

async function load(kind, model, device, dtype) {
  if (pipes[kind]) return pipes[kind];
  if (loading[kind]) return loading[kind];
  const task = TASKS[kind];
  const tryLoad = (dev) =>
    pipeline(task, model, {
      device: dev,
      dtype,
      progress_callback: (p) => self.postMessage({ type: 'progress', kind, device: dev, ...p }),
    });
  loading[kind] = (async () => {
    let usedDevice = device;
    let p;
    try {
      p = await tryLoad(device);
    } catch (err) {
      if (device !== 'webgpu') throw err;
      // WebGPU failed (driver, memory...). Fall back to WASM on the CPU.
      self.postMessage({ type: 'fallback', kind, reason: String(err?.message ?? err) });
      usedDevice = 'wasm';
      dtype = kind === 'stt' ? { encoder_model: 'q8', decoder_model_merged: 'q8' } : 'q8'; // llm and mt
      p = await tryLoad('wasm');
    }
    pipes[kind] = p;
    self.postMessage({ type: 'ready', kind, device: usedDevice });
    return p;
  })();
  try {
    return await loading[kind];
  } finally {
    loading[kind] = null;
  }
}

// Whisper picks a language from its first decoder step. Transformers.js does not
// expose this, so read the logits for <|en|> and <|ta|> ourselves.
async function detectLanguage(audio) {
  const asr = pipes.stt;
  const gc = asr.model.generation_config;
  const { input_features } = await asr.processor(audio.subarray(0, 16000 * 30));
  const sot = new Tensor('int64', BigInt64Array.from([BigInt(gc.decoder_start_token_id)]), [1, 1]);
  const { logits } = await asr.model({ input_features, decoder_input_ids: sot });
  const V = logits.dims.at(-1);
  const off = logits.data.length - V;
  const score = (tok) => Number(logits.data[off + gc.lang_to_id[tok]]);
  return score('<|ta|>') > score('<|en|>') ? 'tamil' : 'english';
}

async function transcribe({ id, audio, language }) {
  const asr = pipes.stt;
  const t0 = performance.now();
  const lang = language && language !== 'auto' ? language : await detectLanguage(audio);
  const base = { chunk_length_s: 30, stride_length_s: 5, language: lang };
  const original = ((await asr(audio, { ...base, task: 'transcribe' })).text ?? '').trim();
  let english = original;
  if (lang !== 'english') {
    // Whisper's own speech translation gives the English version for the LLM.
    english = ((await asr(audio, { ...base, task: 'translate' })).text ?? '').trim();
  }
  self.postMessage({ type: 'result', id, lang, original, text: english, ms: Math.round(performance.now() - t0) });
}

async function translate({ id, text, src, tgt }) {
  const t0 = performance.now();
  const out = await pipes.mt(text, { src_lang: src, tgt_lang: tgt, max_new_tokens: 256 });
  self.postMessage({ type: 'result', id, text: out[0].translation_text, ms: Math.round(performance.now() - t0) });
}

async function generate({ id, messages, chatKwargs, maxNewTokens }) {
  const llm = pipes.llm;
  let streamed = '';
  const streamer = new TextStreamer(llm.tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (t) => {
      streamed += t;
      self.postMessage({ type: 'token', id, text: t });
    },
  });
  const t0 = performance.now();
  const out = await llm(messages, {
    max_new_tokens: maxNewTokens ?? 256,
    do_sample: false,
    repetition_penalty: 1.1,
    streamer,
    tokenizer_encode_kwargs: chatKwargs ?? {},
  });
  const last = out?.[0]?.generated_text?.at?.(-1)?.content ?? streamed;
  self.postMessage({ type: 'result', id, text: last, ms: Math.round(performance.now() - t0) });
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') await load(msg.kind, msg.model, msg.device, msg.dtype);
    else if (msg.type === 'transcribe') await transcribe(msg);
    else if (msg.type === 'generate') await generate(msg);
    else if (msg.type === 'translate') await translate(msg);
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, kind: msg.kind, message: String(err?.message ?? err) });
  }
};

self.postMessage({ type: 'boot' });
