// Model catalogue and device-tier selection.
// Everything here runs in the visitor's browser; models are fetched once from
// Hugging Face and then served from the browser cache (Cache API).

export const TJS_VERSION = '4.3.2';
export const TJS_URL = `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${TJS_VERSION}`;

// Speech-to-text models. Tamil needs whisper-small or larger to be usable.
export const STT_MODELS = {
  'whisper-base': {
    id: 'onnx-community/whisper-base',
    label: 'Whisper Base (fast, English-focused)',
    approxMB: { webgpu: 140, wasm: 75 },
  },
  'whisper-small': {
    id: 'onnx-community/whisper-small',
    label: 'Whisper Small (English + Tamil)',
    approxMB: { webgpu: 390, wasm: 240 },
  },
};

// Small LLMs for understanding the request and answering.
export const LLM_MODELS = {
  'qwen3-0.6b': {
    id: 'onnx-community/Qwen3-0.6B-ONNX',
    label: 'Qwen3 0.6B (light)',
    approxMB: { webgpu: 545, wasm: 590 },
    chatKwargs: { enable_thinking: false },
  },
  // Larger models (Qwen3 1.7B, Gemma 3 1B) failed with an out-of-memory error in
  // Transformers.js 4.3.2 on WebGPU during testing, so they are not offered yet.
};

// Translation for Tamil questions/answers (the small LLM can't write Tamil well).
// Loaded only when a visitor actually uses Tamil.
export const MT_MODEL = {
  id: 'Xenova/nllb-200-distilled-600M',
  label: 'NLLB-200 600M translator (Tamil ⇄ English)',
  approxMB: 850,
  device: 'wasm',
  dtype: 'q8',
  codes: { english: 'eng_Latn', tamil: 'tam_Taml' },
};

export function dtypeFor(kind, device, shaderF16 = false) {
  if (kind === 'stt') {
    return device === 'webgpu'
      ? { encoder_model: shaderF16 ? 'fp16' : 'fp32', decoder_model_merged: 'q4' }
      : { encoder_model: 'q8', decoder_model_merged: 'q8' };
  }
  // q4f16 is the smallest LLM build but needs fp16 on the GPU; q8 is smaller than q4 for Qwen3 on CPU.
  if (device === 'webgpu') return shaderF16 ? 'q4f16' : 'q4';
  return 'q8';
}

// Look at the visitor's device and pick the backend and models.
export async function detectDevice() {
  const info = {
    webgpu: false,
    shaderF16: false,
    memoryGB: navigator.deviceMemory ?? null, // Chromium only, capped at 8
    cores: navigator.hardwareConcurrency ?? null,
    mobile: /Android|iPhone|iPad|Mobile/i.test(navigator.userAgent),
  };
  try {
    if (navigator.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        info.webgpu = true;
        info.shaderF16 = adapter.features.has('shader-f16');
      }
    }
  } catch { /* no WebGPU */ }

  let tier;
  if (info.webgpu && info.shaderF16 && !info.mobile && (info.memoryGB ?? 8) >= 8) tier = 'high';
  else if (info.webgpu) tier = 'mid';
  else tier = 'low';
  info.tier = tier;
  info.device = info.webgpu ? 'webgpu' : 'wasm';
  return info;
}

export function defaultModels(info, language) {
  // Tamil (or auto-detect) always needs whisper-small.
  const stt = language === 'english' && info.tier === 'low' ? 'whisper-base' : 'whisper-small';
  const llm = 'qwen3-0.6b';
  return { stt, llm };
}
