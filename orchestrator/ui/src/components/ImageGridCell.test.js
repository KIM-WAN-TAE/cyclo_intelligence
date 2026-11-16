import React from 'react';
import { act, fireEvent, render } from '@testing-library/react';
import ImageGridCell from './ImageGridCell';
import { createCameraPreviewWorker } from '../workers/cameraPreviewProxy';

jest.mock('../workers/cameraPreviewProxy', () => ({ createCameraPreviewWorker: jest.fn() }));
jest.mock('react-redux', () => ({
  useSelector: (select) => select({ ros: { rosHost: '192.168.6.2' } }),
}));
const props = { topic: '/head/image/compressed', aspect: '16/9', idx: 0 };
let workers;
beforeEach(() => {
  workers = [];
  createCameraPreviewWorker.mockImplementation(() => {
    const worker = { postMessage: jest.fn(), terminate: jest.fn() };
    workers.push(worker);
    return worker;
  });
  HTMLCanvasElement.prototype.transferControlToOffscreen = jest.fn(() => ({}));
});
afterEach(() => { jest.useRealTimers(); delete HTMLCanvasElement.prototype.transferControlToOffscreen; });

test('transfers rendering to a worker without changing source pixels or dimensions', () => {
  const { container } = render(<ImageGridCell {...props} />);
  const [message, transfers] = workers[0].postMessage.mock.calls[0];
  const url = new URL(message.url);
  expect(url.pathname).toBe('/api/camera/preview');
  expect(url.searchParams.get('topic')).toBe(props.topic);
  expect(url.searchParams.has('quality')).toBe(false);
  expect(url.searchParams.has('width')).toBe(false);
  expect(transfers).toEqual([message.canvas]);
  act(() => workers[0].onmessage({ data: { type: 'ready', width: 1280, height: 720 } }));
  expect(container.querySelector('canvas').dataset.frameWidth).toBe('1280');
  expect(container.querySelector('canvas').dataset.frameHeight).toBe('720');
});

test('failed workers terminate before retry and unmount cancels pending retries', () => {
  jest.useFakeTimers();
  const { container, unmount } = render(<ImageGridCell {...props} />);
  act(() => workers[0].onmessage({ data: { type: 'error' } }));
  expect(workers[0].terminate).toHaveBeenCalled();
  act(() => jest.advanceTimersByTime(1000));
  expect(workers).toHaveLength(2);
  expect(container.querySelectorAll('canvas')).toHaveLength(1);
  unmount();
  expect(workers[1].terminate).toHaveBeenCalled();
  expect(jest.getTimerCount()).toBe(0);
});

test('StrictMode and topic changes terminate all obsolete workers', () => {
  const { rerender, unmount } = render(<React.StrictMode><ImageGridCell {...props} /></React.StrictMode>);
  rerender(<React.StrictMode><ImageGridCell {...props} topic="/wrist/image/compressed" /></React.StrictMode>);
  for (const worker of workers.slice(0, -1)) expect(worker.terminate).toHaveBeenCalled();
  const current = workers[workers.length - 1];
  expect(new URL(current.postMessage.mock.calls[0][0].url).searchParams.get('topic')).toBe('/wrist/image/compressed');
  unmount();
  expect(current.terminate).toHaveBeenCalled();
});

test('hidden and inactive previews terminate workers and resume fresh', () => {
  const hidden = jest.spyOn(document, 'hidden', 'get').mockReturnValue(false);
  try {
    const { container, rerender } = render(<ImageGridCell {...props} />);
    hidden.mockReturnValue(true);
    fireEvent(document, new Event('visibilitychange'));
    expect(container.querySelector('canvas')).toBeNull();
    expect(workers[0].terminate).toHaveBeenCalled();
    hidden.mockReturnValue(false);
    fireEvent(document, new Event('visibilitychange'));
    expect(workers).toHaveLength(2);
    rerender(<ImageGridCell {...props} isActive={false} />);
    expect(container.querySelector('canvas')).toBeNull();
    expect(workers[1].terminate).toHaveBeenCalled();
  } finally { hidden.mockRestore(); }
});
