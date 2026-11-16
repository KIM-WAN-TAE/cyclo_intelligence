export const createCameraPreviewWorker = () => new Worker(
  new URL('./cameraPreview.worker.js', import.meta.url)
);
