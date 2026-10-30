import {
  FALLBACK_CATALOG,
  FALLBACK_SCHEMA_VERSION,
} from './btNodeCatalogFallback';

test('fallback SendCommand catalog exposes action_steps', () => {
  expect(FALLBACK_SCHEMA_VERSION).toBe('1.1');
  const sendCommand = FALLBACK_CATALOG.find(({ tag }) => tag === 'SendCommand');
  const model = sendCommand.ports.find(({ name }) => name === 'model');
  const actionSteps = sendCommand.ports.find(({ name }) => name === 'action_steps');

  expect(model).toEqual({
    name: 'model',
    type: 'string',
    default: 'groot:n17',
  });

  expect(actionSteps).toEqual({
    name: 'action_steps',
    type: 'number',
    default: '0',
  });
});
