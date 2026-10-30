import {
  BT_SUPPORTED_ROBOT_TYPES,
  isBtRobotSupported,
} from './btSupport';

test('supports SG2 and F2 for BT Manager', () => {
  expect(BT_SUPPORTED_ROBOT_TYPES).toEqual(['ffw_sg2_rev1', 'f2']);
  expect(isBtRobotSupported('ffw_sg2_rev1')).toBe(true);
  expect(isBtRobotSupported('f2')).toBe(true);
});

test('rejects empty and unknown BT robot types', () => {
  expect(isBtRobotSupported('')).toBe(false);
  expect(isBtRobotSupported('omy_f3m')).toBe(false);
});
