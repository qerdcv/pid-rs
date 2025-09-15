use core::cmp::Ordering;
use num_traits::{Float, FloatConst, FromPrimitive};


pub trait FloatNumber: Float + FloatConst + FromPrimitive {}
impl<T: Float + FloatConst + FromPrimitive> FloatNumber for T {}

/// Tuning rule family to turn (Ku, Pu) into {Kp, Ti, Td}.
#[derive(Clone, Copy, Debug)]
pub enum TuningRule {
    /// Ziegler–Nichols classic PID: Kp=0.6Ku, Ti=Pu/2, Td=Pu/8
    ZieglerNichols,
    /// Tyreus–Luyben PID: Kp=0.31Ku, Ti=2.2Pu, Td=0.168Pu
    TyreusLuyben,
}

/// Final discrete gains compatible with your `Pid` implementation:
/// integral_term += error * ki; d_term = -(Δmeasurement) * kd;
/// i.e. ki = (Kp/Ti)*dt and kd = (Kp*Td)/dt
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gains<T: FloatNumber> {
    pub kp: T,
    pub ki: T, // discrete
    pub kd: T, // discrete
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OscillationStats<T: FloatNumber> {
    /// Half of peak-to-peak (in measurement units)
    pub amplitude: T,
    /// Period in *samples*
    pub period_samples: u32,
    /// Period in *time units* (seconds, etc.) if `dt` was provided
    pub period_time: T,
    /// Frequency in Hz if `dt` was provided
    pub freq_hz: T,
}

/// Detects oscillations (amplitude & period) from a streamed signal (error or measurement).
/// Peak/trough detection with a tiny hysteresis `eps` to avoid noise flapping.
pub struct OscillationDetector<T: FloatNumber, const AVG_N: usize = 3> {
    eps: T,
    dt: T,

    idx: u32,
    last: Option<T>,
    last_slope: i8, // -1 falling, 0 flat, +1 rising

    last_peak_val: Option<T>,
    last_peak_idx: Option<u32>,
    last_trough_val: Option<T>,
    last_trough_idx: Option<u32>,

    // Keep a small rolling average for period & amplitude over last AVG_N cycles.
    period_accum: [u32; AVG_N],
    amp_accum: [T; AVG_N],
    filled: usize,
    write_pos: usize,
}

impl<T: FloatNumber, const AVG_N: usize> OscillationDetector<T, AVG_N> {
    pub fn new(eps: T, dt: T) -> Self {
        Self {
            eps,
            dt,
            idx: 0,
            last: None,
            last_slope: 0,
            last_peak_val: None,
            last_peak_idx: None,
            last_trough_val: None,
            last_trough_idx: None,
            period_accum: [0; AVG_N],
            amp_accum: [T::zero(); AVG_N],
            filled: 0,
            write_pos: 0,
        }
    }

    /// Feed *measurement* OR *error*. Using error is typical for ZN-style checks.
    /// Returns Some(stats) once it has enough cycles (>= AVG_N).
    pub fn update(&mut self, x: T) -> Option<OscillationStats<T>> {
        self.idx = self.idx.wrapping_add(1);

        let slope = match self.last {
            None => {
                self.last = Some(x);
                0
            }
            Some(prev) => {
                let up = x > prev + self.eps;
                let down = x < prev - self.eps;
                let s = match (up, down) {
                    (true, false) => 1,
                    (false, true) => -1,
                    _ => 0,
                };

                // detect turning points at *previous* sample (prev)
                if self.last_slope > 0 && s < 0 {
                    // prev was a local max (peak)
                    self.record_peak(prev, self.idx - 1);
                } else if self.last_slope < 0 && s > 0 {
                    // prev was a local min (trough)
                    self.record_trough(prev, self.idx - 1);
                }

                self.last_slope = if s != 0 { s } else { self.last_slope };
                self.last = Some(x);
                self.last_slope
            }
        };

        // Only produce stats after enough full peak→peak cycles gathered.
        if self.filled == AVG_N {
            let mut period_sum: u64 = 0;
            let mut amp_sum = T::zero();
            for i in 0..AVG_N {
                period_sum += self.period_accum[i] as u64;
                amp_sum = amp_sum + self.amp_accum[i];
            }
            let n_t = T::from_u32(AVG_N as u32).unwrap();
            let period_samples_avg_u32 =
                (period_sum / (AVG_N as u64)) as u32; // integer average okay here
            let amp_avg = amp_sum / n_t;

            let pu = T::from_u32(period_samples_avg_u32).unwrap() * self.dt;
            let f = if pu > T::zero() { T::one() / pu } else { T::zero() };

            return Some(OscillationStats {
                amplitude: amp_avg,
                period_samples: period_samples_avg_u32,
                period_time: pu,
                freq_hz: f,
            });
        }

        let _ = slope; // keep for clarity
        None
    }

    fn record_peak(&mut self, val: T, idx: u32) {
        // Period = current_peak_idx - previous_peak_idx
        if let Some(prev_peak_idx) = self.last_peak_idx {
            let period = idx.wrapping_sub(prev_peak_idx);
            // Amplitude = (peak - last_trough)/2 if we have a trough in between
            if let Some(trough) = self.last_trough_val {
                let amp = (val - trough).abs() / T::from_f32(2.0).unwrap();
                self.push_cycle(period, amp);
            }
        }
        self.last_peak_val = Some(val);
        self.last_peak_idx = Some(idx);
    }

    fn record_trough(&mut self, val: T, idx: u32) {
        // Symmetrically, we could also compute from trough-to-trough. It's enough
        // to compute on peaks (above) as long as trough exists.
        self.last_trough_val = Some(val);
        self.last_trough_idx = Some(idx);
    }

    fn push_cycle(&mut self, period_samples: u32, amp: T) {
        self.period_accum[self.write_pos] = period_samples;
        self.amp_accum[self.write_pos] = amp;

        self.write_pos = (self.write_pos + 1) % AVG_N;
        if self.filled < AVG_N {
            self.filled += 1;
        }
    }
}


/// Relay autotune (Åström–Hägglund).
/// Drive actuator as ±relay_amp (with small deadband) to provoke a clean limit cycle.
/// Measure output amplitude `a` and period `Pu`, then estimate Ku = 4d/(π a).
pub struct RelayAutotuner<T: FloatNumber, const AVG_N: usize = 3> {
    setpoint: T,
    relay_amp: T,       // output magnitude (actuator units)
    deadband: T,        // Schmitt band around error=0
    dt: T,
    rule: TuningRule,

    det: OscillationDetector<T, AVG_N>,

    // internal state
    last_cmd: T,
}

#[derive(Clone, Copy, Debug)]
pub struct AutotuneResult<T: FloatNumber> {
    pub ku: T,
    pub pu: T,
    pub amplitude: T,
    pub gains: Gains<T>,
}

impl<T: FloatNumber, const AVG_N: usize> RelayAutotuner<T, AVG_N> {
    pub fn new(setpoint: T, relay_amp: T, deadband: T, dt: T, rule: TuningRule) -> Self {
        Self {
            setpoint,
            relay_amp,
            deadband,
            dt,
            rule,
            det: OscillationDetector::new(deadband / T::from_f32(2.0).unwrap(), dt),
            last_cmd: T::zero(),
        }
    }

    /// Feed a measurement, returns:
    /// - (cmd, None) while still tuning
    /// - (cmd, Some(result)) once enough cycles collected
    ///
    /// Typical loop:
    /// ```
    /// let (u, done) = tuner.update(meas);
    /// apply_actuator(u);
    /// if let Some(res) = done { ... }
    /// ```
    pub fn update(&mut self, measurement: T) -> (T, Option<AutotuneResult<T>>) {
        let error = self.setpoint - measurement;

        // Relay with hysteresis
        // If inside deadband, keep previous command; else bang to ±relay_amp.
        let cmd = match error.partial_cmp(&self.deadband) {
            Some(Ordering::Greater) => self.relay_amp,
            _ => match error.partial_cmp(&(-self.deadband)) {
                Some(Ordering::Less) => -self.relay_amp,
                _ => self.last_cmd,
            },
        };
        self.last_cmd = cmd;

        // Detect oscillation on measurement *or* error — measurement is fine for relay.
        let stats_opt = self.det.update(measurement);

        if let Some(stats) = stats_opt {
            // Ku = 4d / (π a)    (no hysteresis correction term; works well in practice)
            let pi = T::PI();
            let ku = (T::from_f32(4.0).unwrap() * self.relay_amp) / (pi * stats.amplitude.max(T::from_f32(1e-12).unwrap()));

            // rule → continuous-time (Kp, Ti, Td)
            let (kp_c, ti, td) = match self.rule {
                TuningRule::ZieglerNichols => {
                    // Kp=0.6Ku, Ti=Pu/2, Td=Pu/8
                    (T::from_f32(0.6).unwrap() * ku,
                     stats.period_time / T::from_f32(2.0).unwrap(),
                     stats.period_time / T::from_f32(8.0).unwrap())
                }
                TuningRule::TyreusLuyben => {
                    // Kp=0.31Ku, Ti=2.2Pu, Td=0.168Pu
                    (T::from_f32(0.31).unwrap() * ku,
                     T::from_f32(2.2).unwrap() * stats.period_time,
                     T::from_f32(0.168).unwrap() * stats.period_time)
                }
            };

            // Convert to your *discrete* parameters:
            // integral_term += error * ki        => ki = (Kp/Ti) * dt
            // d_term = -(Δmeasurement) * kd      => kd = (Kp*Td) / dt
            let ki_d = if ti > T::zero() {
                (kp_c / ti) * self.dt
            } else {
                T::zero()
            };
            let kd_d = if self.dt > T::zero() {
                (kp_c * td) / self.dt
            } else {
                T::zero()
            };

            let gains = Gains { kp: kp_c, ki: ki_d, kd: kd_d };

            return (
                cmd,
                Some(AutotuneResult {
                    ku,
                    pu: stats.period_time,
                    amplitude: stats.amplitude,
                    gains,
                }),
            );
        }

        (cmd, None)
    }
}

/// Helper to translate continuous gains (Kp, Ti, Td) into your discrete form
pub fn continuous_to_discrete<T: FloatNumber>(kp: T, ti: T, td: T, dt: T) -> Gains<T> {
    let ki = if ti > T::zero() { (kp / ti) * dt } else { T::zero() };
    let kd = if dt > T::zero() { (kp * td) / dt } else { T::zero() };
    Gains { kp, ki, kd }
}
