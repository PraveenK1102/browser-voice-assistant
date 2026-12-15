# Browser voice assistant (no server)

A website voice assistant that runs **entirely in the visitor's browser**:

1. **Speech to text**: Whisper (`onnx-community/whisper-small`, English + Tamil; `whisper-base` for English on weak devices).
2. **Tamil**: the widget detects Tamil speech (or Tamil typed text), shows the original Tamil question, sends an English version to the LLM, and translates the answer back to Tamil with `Xenova/nllb-200-distilled-600M`. Both languages are shown.
3. **Understanding + answer**: a small LLM (`onnx-community/Qwen3-0.6B-ONNX`) reads the current page and answers, and tags the intent (answer / open a link / contact).

Both run with [Transformers.js](https://github.com/huggingface/transformers.js) on **WebGPU**, falling back to **WASM (CPU)**. There is no backend and the voice never leaves the device. Web Speech API is deliberately not used because Chrome sends the audio to Google.

## Download size for visitors

| Device | Speech model | Language model | First visit total |
|---|---|---|---|
| GPU with fp16 (most Macs, recent Windows laptops) | ~390 MB | ~545 MB | **~0.9 GB** |
| No WebGPU (CPU only) | ~240 MB | ~590 MB | **~0.8 GB** |
| English only, CPU | ~75 MB | ~590 MB | ~0.67 GB |
| + Tamil translator (only if the visitor uses Tamil) | | +~850 MB | ~1.8 GB |

* Speech model downloads only when the visitor first taps the mic; the LLM only when they first ask something.
* Files go into the browser's Cache API (`transformers-cache`), so later visits load in seconds and work offline.
* **Cache is per website.** Browsers isolate storage by the site in the address bar, so a visitor who uses the assistant on site A and then site B downloads the models again on site B. This is a browser privacy rule and cannot be worked around with iframes.

## Tested (Dec 2026, Apple Silicon Mac, Chromium, WebGPU)

* Whisper small: first load ~47 s (download), 11 s English clip transcribed in 2.6 s.
* Qwen3 0.6B: first load ~60 s, answers in about 1 s, intent tags correct for English.
* Tamil: Qwen3 0.6B can't read or write Tamil well, so Tamil goes through NLLB translation (~1.5-3.5 s per sentence on CPU, good quality). Qwen3 1.7B and Gemma 3 1B failed to load (out of memory in ONNX Runtime Web). Next step for Tamil: try WebLLM (MLC) with a 1.5B model.

## Embed on any website

```html
<script type="module"
  src="https://praveenk1102.github.io/browser-voice-assistant/widget/assistant.js"
  data-site-name="Your Site" data-language="auto"></script>
```

Attributes: `data-site-name`, `data-language` (`auto`, `english`, `tamil`), `data-accent` (CSS color), `data-greeting`, `data-open`, `data-manual` (don't auto-mount).

The auto-mounted widget is available as `window.voiceAssistant` (`ask(text)`, `transcribe(float32Audio16k)`, `open()`, `close()`).

Manual use:

```js
import { mountAssistant } from 'https://praveenk1102.github.io/browser-voice-assistant/widget/assistant.js';
const va = await mountAssistant({ siteName: 'My Shop', language: 'tamil' });
va.ask('What are your opening hours?');
```

The host site must allow these in its Content-Security-Policy, if it has one: `script-src` this host and `cdn.jsdelivr.net`, `worker-src blob:`, `connect-src huggingface.co *.hf.co cdn.jsdelivr.net`.

## Files

* `index.html`: demo page (a made-up sweet shop) with the widget.
* `widget/assistant.js`: the widget UI, mic recording, page reading, prompt and intent parsing.
* `widget/worker.js`: Web Worker that loads and runs the models.
* `widget/models.js`: model list, sizes, device detection and tier choice.

## Deploy on GitHub Pages

No build step. In the repository: **Settings → Pages → Source: Deploy from a branch → `main` / root**. The site appears at `https://<user>.github.io/<repo>/`.

Run locally: `python3 -m http.server 8000` and open http://localhost:8000 (mic access needs localhost or https).
