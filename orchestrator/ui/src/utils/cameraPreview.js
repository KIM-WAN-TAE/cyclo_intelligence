import { createCameraPreviewWorker } from '../workers/cameraPreviewProxy';

export const buildCameraPreviewUrl = ({ host, port, topic }) => {
  const protocol = window.location.protocol === 'https:' ? 'https:' : 'http:';
  return `${protocol}//${host}:${port}/api/camera/preview?topic=${encodeURIComponent(topic)}`;
};

export const startCameraPreview = (canvas, { host, port, topic, onLoad, onError }) => {
  const worker = createCameraPreviewWorker();
  let stopped = false;
  const stop = () => {
    stopped = true;
    worker.onmessage = null;
    worker.onerror = null;
    worker.terminate();
  };
  const fail = () => {
    if (stopped) return;
    stop();
    onError();
  };
  worker.onerror = fail;
  worker.onmessage = ({ data }) => {
    if (stopped) { data.bitmap?.close(); return; }
    if (data.type === 'error') { fail(); return; }
    if (data.bitmap) {
      // Compatibility path for browsers without transferable canvases.
      canvas.width = data.bitmap.width;
      canvas.height = data.bitmap.height;
      canvas.getContext('2d').drawImage(data.bitmap, 0, 0);
      data.bitmap.close();
      worker.postMessage({ type: 'displayed' });
    }
    if (data.type === 'ready') {
      canvas.dataset.frameWidth = data.width;
      canvas.dataset.frameHeight = data.height;
      onLoad();
    } else if (data.type === 'stats') {
      canvas.dataset.frames = data.frames;
    }
  };
  try {
    const offscreen = canvas.transferControlToOffscreen?.();
    worker.postMessage({
      type: 'start', url: buildCameraPreviewUrl({ host, port, topic }), canvas: offscreen,
    }, offscreen ? [offscreen] : []);
  } catch (error) {
    stop();
    throw error;
  }
  return stop;
};
