########################################
# GR00T RTC runtime telemetry
########################################
# Published read-only by the policy Main process. This message describes the
# scheduler, not the robot: it never authorizes motion and carries no command.
#
# scheduler_method and generation_method are deliberately separate. The Cyclo
# exact-tick scheduler and NVIDIA's seed/freeze/ramp conditioner version
# independently, and conflating them has previously caused SFR to be described
# as the RTC paper's algorithm. rtc_autograd is false for SFR and true for the
# PiGDM/VJP generator.
#
# Field order must match RTC_STATUS_DEF in
# cyclo_brain/sdk/robot_client/robot_client/messages/__init__.py.

uint8 UNCONFIGURED  = 0
uint8 COLD_WARMUP   = 1
uint8 RUNNING       = 2
uint8 PAUSED        = 3
uint8 STOPPED       = 4
uint8 FAULT_LATCHED = 5
uint8 INFEASIBLE    = 6

# Identity of the algorithm actually running.
string strategy
string scheduler_method
string generation_method
bool rtc_autograd

uint64 session_generation
uint8 rtc_state
# COLD_WARMUP, CALIBRATING, or STEADY. Cold samples never enter the
# steady-state delay estimate.
string timing_phase
# First causal fault, or the infeasibility explanation. Empty when healthy.
string fault

# Exact action clock. One tick is one published action row.
uint64 action_tick
uint16 prediction_horizon
uint16 rtc_min_execution_horizon
uint16 request_chunk_index
uint16 prefix_rows

uint16 predicted_delay_ticks
uint16 actual_delay_ticks
float64 last_inference_duration_s
float64 cold_warmup_duration_s
uint16 steady_samples

uint16 queue_size
bool request_in_flight
# Mirrors the live command-publication gate so an observer can prove whether
# this session could publish at all.
bool publish_to_robot

string checkpoint_identity
string processor_identity
float64 rtc_ramp_rate
float64 rtc_guidance_weight

# Largest per-joint absolute difference between the first row of the newly
# merged chunk and the last committed action.
float64 last_boundary_delta
# SFR: largest absolute physical error on the hard-frozen prefix round trip.
# PiGDM: largest deviation in the corresponding full-weight guided prefix;
# unlike SFR this is soft guidance and is not expected to be exactly zero.
float64 last_frozen_prefix_error
uint32 forecast_misses
# Graded forecast outcomes. A SOFT miss merges and is only counted; a DEGRADED
# one drops the response and replans from the chunk already executing; a FORCED
# one merges late anyway because the installed chunk could not cover a replan.
uint32 forecast_degrades
uint32 forecast_forced_merges
# Grade of the most recent merge: CLEAN, SOFT, DEGRADED, or FORCED.
string forecast_grade
# Forecast decomposition. base is the compute-only estimate; margin is the
# measured round-trip bias, sized adaptively unless the mode says fixed.
uint16 base_delay_ticks
uint16 delay_margin_ticks
string delay_margin_mode
uint16 delay_bias_samples
# Slack the last merge actually had (d_pred - d_actual). This decays toward
# zero for many merges before a miss occurs, so it is the leading indicator.
int16 delay_margin_observed
# Worst-offending joint, as "name=value", for the SFR frozen / PiGDM
# full-weight prefix and for the merge discontinuity. These separate a
# statically-held observer joint from an actively commanded one.
string worst_frozen_joint
string worst_boundary_joint
# Which seed-input path the Engine took: "normalized_cache" reuses the model's
# own normalized rows exactly; "physical_renormalized" re-normalizes decoded
# physical actions and is lossy wherever an action band is narrow. Exact input
# seeding does not imply exact PiGDM output because PiGDM guidance is soft.
string seed_source
