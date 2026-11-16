/* eslint-env worker */
/* eslint-disable no-restricted-globals */

let acknowledge;
let running = false;

self.onmessage = ({ data }) => {
  if (data.type === 'displayed') { acknowledge?.(); return; }
  if (data.type !== 'start' || running) return;
  running = true;
  run(data).catch((error) => self.postMessage({ type: 'error', message: error.message }));
};

async function run({ url, canvas }) {
  const context = canvas?.getContext('2d', { alpha: false });
  let after = 0;
  let frames = 0;
  let lastStats = 0;
  while (true) {
    const started = performance.now();
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 4000);
    let blob;
    try {
      const response = await fetch(`${url}&after=${after}`, {
        signal: controller.signal, cache: 'no-store',
      });
      if (!response.ok) throw new Error(`Camera preview HTTP ${response.status}`);
      after = Number(response.headers.get('X-Frame-Id')) || 0;
      blob = await response.blob();
    } finally {
      clearTimeout(timeout);
    }
    const bitmap = await createImageBitmap(blob);
    const { width, height } = bitmap;
    if (context) {
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
      }
      context.drawImage(bitmap, 0, 0);
      bitmap.close();
    } else {
      // Never queue bitmaps while the browser's main thread is busy.
      const displayed = new Promise((resolve) => { acknowledge = resolve; });
      self.postMessage({ type: 'frame', bitmap }, [bitmap]);
      await displayed;
    }
    frames += 1;
    if (frames === 1) self.postMessage({ type: 'ready', width, height });
    if (performance.now() - lastStats >= 1000) {
      self.postMessage({ type: 'stats', frames });
      lastStats = performance.now();
    }
    // Original pixels and dimensions; receive/decode/draw never wait for UI JS.
    await new Promise((resolve) => setTimeout(resolve, Math.max(0, 1000 / 15 - (performance.now() - started))));
  }
}
