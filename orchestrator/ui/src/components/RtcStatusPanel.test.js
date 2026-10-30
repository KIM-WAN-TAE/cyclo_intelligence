import {
  forecastSummary,
  gradeTone,
  methodSummary,
  rtcStateLabel,
  rtcStateTone,
  slackTone,
} from './RtcStatusPanel';

describe('rtcStateLabel', () => {
  test('maps every RtcStatus.msg constant', () => {
    expect(rtcStateLabel(0)).toBe('Unconfigured');
    expect(rtcStateLabel(1)).toBe('Cold warmup');
    expect(rtcStateLabel(2)).toBe('Running');
    expect(rtcStateLabel(3)).toBe('Paused');
    expect(rtcStateLabel(4)).toBe('Stopped');
    expect(rtcStateLabel(5)).toBe('Fault latched');
    expect(rtcStateLabel(6)).toBe('Infeasible');
  });

  test('an unknown code is reported, not hidden', () => {
    expect(rtcStateLabel(99)).toBe('Unknown (99)');
  });
});

describe('rtcStateTone', () => {
  test('a latched fault is visually distinct from a healthy run', () => {
    expect(rtcStateTone(5)).not.toBe(rtcStateTone(2));
    expect(rtcStateTone(5)).toContain('red');
  });

  test('infeasible is a warning, not an error', () => {
    expect(rtcStateTone(6)).toContain('amber');
  });
});

describe('methodSummary', () => {
  test('reports scheduler and generation methods separately', () => {
    const summary = methodSummary({
      scheduler_method: 'cyclo_exact_tick_v1',
      generation_method: 'groot_n17_sfr_v1',
      rtc_autograd: false,
    });
    expect(summary).toContain('cyclo_exact_tick_v1');
    expect(summary).toContain('groot_n17_sfr_v1');
    expect(summary).toContain('no-autograd');
  });

  test('never claims autograd when the runtime says false', () => {
    // This path is not the RTC paper's PiGDM guidance and must not read as it.
    expect(methodSummary({ rtc_autograd: false })).toContain('no-autograd');
    expect(methodSummary({ rtc_autograd: true })).toContain('(autograd)');
  });

  test('identifies paper PiGDM independently of the shared scheduler', () => {
    const summary = methodSummary({
      scheduler_method: 'cyclo_exact_tick_v1',
      generation_method: 'groot_n17_pigdm_v1',
      rtc_autograd: true,
    });
    expect(summary).toContain('groot_n17_pigdm_v1');
    expect(summary).toContain('(autograd)');
  });
});

describe('slackTone', () => {
  // Slack is the leading indicator. On the 2026-08-11 hardware session it sat
  // at 1 tick for 57% of merges across a full 46 s before the run latched, so
  // an operator who could see it would have had ample warning.
  test('healthy slack is not highlighted', () => {
    expect(slackTone(3)).toBe('text-gray-800');
  });

  test('one tick of slack is already a warning', () => {
    expect(slackTone(1)).toContain('amber');
  });

  test('exhausted slack is an error', () => {
    expect(slackTone(0)).toContain('red');
    expect(slackTone(-2)).toContain('red');
  });

  test('a missing value is not rendered as a failure', () => {
    expect(slackTone(NaN)).toBe('text-gray-800');
    expect(slackTone(undefined)).toBe('text-gray-800');
  });
});

describe('gradeTone', () => {
  test('a clean merge is not highlighted', () => {
    expect(gradeTone('CLEAN')).toBe('text-gray-800');
    expect(gradeTone('')).toBe('text-gray-800');
  });

  test('the three miss grades escalate visually', () => {
    expect(gradeTone('SOFT')).toContain('amber');
    expect(gradeTone('DEGRADED')).toContain('amber');
    expect(gradeTone('FORCED')).toContain('red');
  });

  test('grade matching is case insensitive', () => {
    expect(gradeTone('forced')).toContain('red');
  });
});

describe('forecastSummary', () => {
  test('separates the three outcomes rather than one miss count', () => {
    const summary = forecastSummary({
      forecast_misses: 7,
      forecast_degrades: 3,
      forecast_forced_merges: 1,
    });
    expect(summary).toBe('7 miss / 3 degraded / 1 forced');
  });

  test('an empty status reads as all-zero, not NaN', () => {
    expect(forecastSummary({})).toBe('0 miss / 0 degraded / 0 forced');
  });
});
