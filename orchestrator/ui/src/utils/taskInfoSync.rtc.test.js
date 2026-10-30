import {
  actionStrategyOrDefault,
  isRtcStrategy,
  normalizeInferenceTaskInfo,
  RTC_GENERATION_PIGDM,
  RTC_GENERATION_SFR,
  rtcGenerationMethodOrDefault,
  rosTaskInfoToUiTaskInfo,
} from './taskInfoSync';

describe('actionStrategyOrDefault', () => {
  test('async is the only legacy alias and maps to legacy_async_l2', () => {
    expect(actionStrategyOrDefault('async')).toBe('legacy_async_l2');
    expect(actionStrategyOrDefault('ASYNC')).toBe('legacy_async_l2');
  });

  test('canonical values pass through', () => {
    expect(actionStrategyOrDefault('sync')).toBe('sync');
    expect(actionStrategyOrDefault('legacy_async_l2')).toBe('legacy_async_l2');
    expect(actionStrategyOrDefault('rtc_absolute')).toBe('rtc_absolute');
  });

  test('empty falls back to the deprecated request mode', () => {
    expect(actionStrategyOrDefault('', 'sync')).toBe('sync');
    expect(actionStrategyOrDefault('', 'async')).toBe('legacy_async_l2');
    expect(actionStrategyOrDefault('', undefined)).toBe('legacy_async_l2');
  });

  test('an unknown value is passed through, not silently defaulted', () => {
    // The policy container must reject it with a clear message; a typo must
    // never quietly select a different scheduling behavior.
    expect(actionStrategyOrDefault('rtc')).toBe('rtc');
    expect(actionStrategyOrDefault('rtc_relative')).toBe('rtc_relative');
  });
});

describe('isRtcStrategy', () => {
  test('matches only the canonical RTC name', () => {
    expect(isRtcStrategy('rtc_absolute')).toBe(true);
    expect(isRtcStrategy('RTC_ABSOLUTE')).toBe(true);
    expect(isRtcStrategy('rtc')).toBe(false);
    expect(isRtcStrategy('sync')).toBe(false);
    expect(isRtcStrategy(undefined)).toBe(false);
  });
});

describe('normalizeInferenceTaskInfo', () => {
  test('carries strategy and s_min separately from action steps', () => {
    const normalized = normalizeInferenceTaskInfo({
      actionStrategy: 'rtc_absolute',
      actionSteps: 8,
      rtcMinExecutionHorizon: 16,
    });
    expect(normalized.actionStrategy).toBe('rtc_absolute');
    expect(normalized.actionSteps).toBe(8);
    expect(normalized.rtcMinExecutionHorizon).toBe(16);
  });

  test('s_min defaults to 0 and is clamped to a non-negative integer', () => {
    expect(normalizeInferenceTaskInfo({}).rtcMinExecutionHorizon).toBe(0);
    expect(
      normalizeInferenceTaskInfo({ rtcMinExecutionHorizon: -4 })
        .rtcMinExecutionHorizon
    ).toBe(0);
    expect(
      normalizeInferenceTaskInfo({ rtcMinExecutionHorizon: 12.9 })
        .rtcMinExecutionHorizon
    ).toBe(12);
  });

  test('carries the RTC implementation identity and PiGDM beta', () => {
    const normalized = normalizeInferenceTaskInfo({
      rtcGenerationMethod: RTC_GENERATION_PIGDM,
      rtcGuidanceWeight: 7.5,
    });
    expect(normalized.rtcGenerationMethod).toBe(RTC_GENERATION_PIGDM);
    expect(normalized.rtcGuidanceWeight).toBe(7.5);
    expect(normalizeInferenceTaskInfo({}).rtcGenerationMethod)
      .toBe(RTC_GENERATION_SFR);
    expect(normalizeInferenceTaskInfo({}).rtcGuidanceWeight).toBe(5);
  });
});

describe('rtcGenerationMethodOrDefault', () => {
  test('defaults only an empty value and normalizes case', () => {
    expect(rtcGenerationMethodOrDefault('')).toBe(RTC_GENERATION_SFR);
    expect(rtcGenerationMethodOrDefault('GROOT_N17_PIGDM_V1'))
      .toBe(RTC_GENERATION_PIGDM);
    // Unknown values remain visible so the backend can reject them clearly.
    expect(rtcGenerationMethodOrDefault('pigdm')).toBe('pigdm');
  });
});

describe('rosTaskInfoToUiTaskInfo', () => {
  test('reads the new strategy and s_min fields', () => {
    const ui = rosTaskInfoToUiTaskInfo({
      action_strategy: 'rtc_absolute',
      rtc_min_execution_horizon: 12,
      action_steps: 40,
    });
    expect(ui.actionStrategy).toBe('rtc_absolute');
    expect(ui.rtcMinExecutionHorizon).toBe(12);
    expect(ui.actionSteps).toBe(40);
  });

  test('reads the RTC method and guidance weight fields', () => {
    const ui = rosTaskInfoToUiTaskInfo({
      rtc_generation_method: RTC_GENERATION_PIGDM,
      rtc_guidance_weight: 8,
    });
    expect(ui.rtcGenerationMethod).toBe(RTC_GENERATION_PIGDM);
    expect(ui.rtcGuidanceWeight).toBe(8);
  });

  test('a released client sending only action_request_mode still migrates', () => {
    const ui = rosTaskInfoToUiTaskInfo({ action_request_mode: 'async' });
    expect(ui.actionStrategy).toBe('legacy_async_l2');
    expect(ui.rtcMinExecutionHorizon).toBe(0);
  });
});
