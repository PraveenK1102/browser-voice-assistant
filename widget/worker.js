// Runs speech-to-text and the LLM off the main thread so the page stays smooth.
// Messages in:  {type:'load', kind:'stt'|'llm', model, device, dtype}
//               {type:'transcribe', id, audio:Float32Array, language}
//               {type:'generate', id, messages, chatKwargs, maxNewTokens}
// Messages out: {type:'progress', kind, ...}, {type:'ready', kind},
//               {type:'token', id, text}, {type:'result', id, ...}, {type:'error', ...}

import { TJS_URL } from './models.js';

const { pipeline, TextStreamer, env } = await import(TJS_URL);

env.allowLocalModels = false;
env.useBrowserCache = true; // models are kept in Cache API ("transformers-cache")

const pipes = { stt: null, llm: null };
const loading = { stt: null, llm: null };

async function load(kind, model, device, dtype) {
  if (pipes[kind]) return pipes[kind];
  if (loading[kind]) return loading[kind];
  const task = kind === 'stt' ? 'automatic-speech-recognition' : 'text-generation';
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
      dtype = kind === 'stt' ? { encoder_model: 'q8', decoder_model_merged: 'q8' } : 'q8';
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

async function transcribe({ id, audio, language }) {
  const asr = pipes.stt;
  const opts = { task: 'transcribe', chunk_length_s: 30, stride_length_s: 5 };
  if (language && language !== 'auto') opts.language = language;
  const t0 = performance.now();
  const out = await asr(audio, opts);
  self.postMessage({ type: 'result', id, text: (out.text ?? '').trim(), ms: Math.round(performance.now() - t0) });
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
  } catch (err) {
    self.postMessage({ type: 'error', id: msg.id, kind: msg.kind, message: String(err?.message ?? err) });
  }
};

self.postMessage({ type: 'boot' });
