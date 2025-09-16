use core::cmp::Ordering;
use num_traits::{Float, FloatConst, FromPrimitive};

/// Float bound used across tuner.
pub trait FloatNumber: Float + FloatConst + FromPrimitive {}
impl<T: Float + FloatConst + FromPrimitive> FloatNumber for T {}

/// Tuning rule family to turn (Ku, Pu) into continuous {Kp, Ti, Td}.
#[derive(Clone, Copy, Debug)]
pub enum TuningRule {
    /// Ziegler–Nichols classic PID: Kp=0.6Ku, Ti=Pu/2, Td=Pu/8
    ZieglerNichols,
    /// Tyreus–Luyben PID (more robust): Kp=Ku/2.2, Ti=2.2Pu, Td=Pu/6.3
    TyreusLuyben,
}

/// Final **discrete** gains compatible with your `Pid` implementation:
/// integral_term += error * ki;  d_term = -(Δmeasurement) * kd;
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
    /// Cycles used for the averages
    pub cycles_used: u32,
}

/// Detects oscillations (amplitude & period) from a streamed signal (error or measurement).
/// Peak/trough detection with a small hysteresis `eps` to avoid noise flapping.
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

    // rolling averages
    period_accum: [u32; AVG_N],
    amp_accum: [T; AVG_N],
    filled: usize,
    write_pos: usize,
    min_cycles: usize,
}

impl<T: FloatNumber, const AVG_N: usize> OscillationDetector<T, AVG_N> {
    pub fn new(eps: T, dt: T, min_cycles: usize) -> Self {
        let min_cycles = min_cycles.max(AVG_N);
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
            min_cycles,
        }
    }

    /// Feed *measurement* OR *error*. Using measurement is common in relay autotune.
    /// Returns Some(stats) once it has enough cycles.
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

        let _ = slope;

        // Only produce stats after enough full peak→peak cycles gathered.
        if self.filled >= self.min_cycles {
            let mut period_sum: u64 = 0;
            let mut amp_sum = T::zero();
            for i in 0..AVG_N {
                period_sum += self.period_accum[i] as u64;
                amp_sum = amp_sum + self.amp_accum[i];
            }
            let n_t = T::from_u32(AVG_N as u32).unwrap();
            let period_samples_avg_u32 = (period_sum / (AVG_N as u64)) as u32;
            let amp_avg = amp_sum / n_t;

            let pu = T::from_u32(period_samples_avg_u32).unwrap() * self.dt;
            let f = if pu > T::zero() {
                T::one() / pu
            } else {
                T::zero()
            };

            return Some(OscillationStats {
                amplitude: amp_avg,
                period_samples: period_samples_avg_u32,
                period_time: pu,
                freq_hz: f,
                cycles_used: AVG_N as u32,
            });
        }
        None
    }

    fn record_peak(&mut self, val: T, idx: u32) {
        if let Some(prev_peak_idx) = self.last_peak_idx {
            let period = idx.wrapping_sub(prev_peak_idx);
            if let Some(trough) = self.last_trough_val {
                let amp = (val - trough).abs() / T::from_f32(2.0).unwrap();
                self.push_cycle(period, amp);
            }
        }
        self.last_peak_val = Some(val);
        self.last_peak_idx = Some(idx);
    }

    fn record_trough(&mut self, val: T, idx: u32) {
        let _ = idx;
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

    #[inline]
    pub fn samples_seen(&self) -> u32 {
        self.idx
    }

    #[inline]
    pub fn min_cycles(&self) -> usize {
        self.min_cycles
    }
}

/// Relay autotune (Åström–Hägglund).
/// Drive actuator as ±relay_amp (with small deadband) to provoke a clean limit cycle.
/// Measure output amplitude `a` and period `Pu`, then estimate Ku = 4d/(π a).
#[derive(Clone, Copy, Debug)]
pub struct RelayAutotunerConfig<T: FloatNumber> {
    pub setpoint: T,
    pub relay_amp: T, // output magnitude (actuator units)
    pub deadband: T,  // Schmitt band around error=0
    pub dt: T,        // sample time (seconds)
    pub rule: TuningRule,

    /// Detector epsilon (default ~ deadband/2 if None)
    pub eps: Option<T>,

    /// Safety / quality gates
    pub min_cycles: usize, // minimum cycles before computing stats (>= AVG_N)
    pub max_cycles: u32,  // hard limit to avoid running forever
    pub max_time_s: T,    // abort if elapsed time exceeds this
    pub max_abs_err: T,   // abort if |error| grows beyond this
    pub min_amplitude: T, // ignore stats if amplitude below this
}

impl<T: FloatNumber> Default for RelayAutotunerConfig<T> {
    fn default() -> Self {
        Self {
            setpoint: T::zero(),
            relay_amp: T::from_f32(0.1).unwrap(),
            deadband: T::from_f32(0.01).unwrap(),
            dt: T::from_f32(0.01).unwrap(),
            rule: TuningRule::TyreusLuyben,
            eps: None,
            min_cycles: 3,
            max_cycles: 20,
            max_time_s: T::from_f32(10.0).unwrap(),
            max_abs_err: T::from_f32(1e9).unwrap(),
            min_amplitude: T::from_f32(1e-6).unwrap(),
        }
    }
}

pub enum AutotuneState<T: FloatNumber> {
    /// Still tuning; contains the current commanded relay output.
    Tuning { cmd: T, samples: u32 },
    /// Completed successfully with measured stats and discrete gains.
    Done(AutotuneResult<T>),
    /// Aborted for a reason; returns last command (usually keep actuator at last).
    Abort(&'static str, T),
}

#[derive(Clone, Copy, Debug)]
pub struct AutotuneResult<T: FloatNumber> {
    pub ku: T,
    pub pu: T,               // period (seconds)
    pub period_samples: u32, // period (samples)
    pub freq_hz: T,          // 1/pu
    pub amplitude: T,        // half peak-to-peak of measurement
    pub cycles_used: u32,
    pub gains: Gains<T>, // discrete gains (kp, ki, kd)
}

pub struct RelayAutotuner<T: FloatNumber, const AVG_N: usize = 3> {
    cfg: RelayAutotunerConfig<T>,
    det: OscillationDetector<T, AVG_N>,
    last_cmd: T,
    samples: u32,
}

impl<T: FloatNumber, const AVG_N: usize> RelayAutotuner<T, AVG_N> {
    pub fn new(mut cfg: RelayAutotunerConfig<T>) -> Self {
        let eps = cfg
            .eps
            .unwrap_or_else(|| cfg.deadband / T::from_f32(2.0).unwrap());
        let det = OscillationDetector::<T, AVG_N>::new(eps, cfg.dt, cfg.min_cycles);
        cfg.min_cycles = cfg.min_cycles.max(AVG_N);

        Self {
            cfg,
            det,
            last_cmd: T::zero(),
            samples: 0,
        }
    }

    /// Feed a measurement, returns current state (Tuning / Done / Abort).
    ///
    /// Typical loop:
    /// ```
    /// match tuner.update(meas) {
    ///     AutotuneState::Tuning { cmd, .. } => apply_actuator(cmd),
    ///     AutotuneState::Done(res) => { apply_pid(res.gains); }
    ///     AutotuneState::Abort(reason, cmd) => { log(reason); apply_actuator(cmd); }
    /// }
    /// ```
    pub fn update(&mut self, measurement: T) -> AutotuneState<T> {
        self.samples = self.samples.wrapping_add(1);
        let t_elapsed = T::from_u32(self.samples).unwrap() * self.cfg.dt;

        // Safety guards (time)
        if t_elapsed > self.cfg.max_time_s {
            return AutotuneState::Abort("autotune_timeout", self.last_cmd);
        }

        // Relay with hysteresis around error=0
        let error = self.cfg.setpoint - measurement;
        if error.abs() > self.cfg.max_abs_err {
            return AutotuneState::Abort("excess_error", self.last_cmd);
        }

        let cmd = match error.partial_cmp(&self.cfg.deadband) {
            Some(Ordering::Greater) => self.cfg.relay_amp,
            _ => match error.partial_cmp(&(-self.cfg.deadband)) {
                Some(Ordering::Less) => -self.cfg.relay_amp,
                _ => self.last_cmd, // within deadband: hold
            },
        };
        self.last_cmd = cmd;

        // Update detector with measurement (relay autotune uses measurement).
        let stats_opt = self.det.update(measurement);

        // Too many cycles?
        if self.samples
            >= self.cfg.max_cycles.saturating_mul(
                // crude but safe
                core::cmp::max(1, (self.det.min_cycles() as u32) * 2),
            )
        {
            return AutotuneState::Abort("too_many_samples", cmd);
        }

        // Not ready yet → continue tuning
        let Some(stats) = stats_opt else {
            return AutotuneState::Tuning {
                cmd,
                samples: self.samples,
            };
        };

        // Amplitude sanity (avoid division blowup)
        if stats.amplitude < self.cfg.min_amplitude {
            return AutotuneState::Tuning {
                cmd,
                samples: self.samples,
            };
        }

        // Estimate ultimate gain Ku via describing function (no hysteresis correction).
        let ku = (T::from_f32(4.0).unwrap() * self.cfg.relay_amp)
            / (T::PI() * stats.amplitude.max(T::from_f32(1e-12).unwrap()));

        // Choose rule → continuous (Kp, Ti, Td)
        let (kp_c, ti, td) = match self.cfg.rule {
            TuningRule::ZieglerNichols => {
                // Kp=0.6Ku, Ti=Pu/2, Td=Pu/8
                (
                    T::from_f32(0.6).unwrap() * ku,
                    stats.period_time / T::from_f32(2.0).unwrap(),
                    stats.period_time / T::from_f32(8.0).unwrap(),
                )
            }
            TuningRule::TyreusLuyben => {
                // Kp=Ku/2.2, Ti=2.2Pu, Td=Pu/6.3
                (
                    ku / T::from_f32(2.2).unwrap(),
                    T::from_f32(2.2).unwrap() * stats.period_time,
                    stats.period_time / T::from_f32(6.3).unwrap(),
                )
            }
        };

        // Convert to *discrete* parameters your PID expects
        let ki_d = if ti > T::zero() {
            (kp_c / ti) * self.cfg.dt
        } else {
            T::zero()
        };
        let kd_d = if self.cfg.dt > T::zero() {
            (kp_c * td) / self.cfg.dt
        } else {
            T::zero()
        };

        let res = AutotuneResult {
            ku,
            pu: stats.period_time,
            period_samples: stats.period_samples,
            freq_hz: stats.freq_hz,
            amplitude: stats.amplitude,
            cycles_used: stats.cycles_used,
            gains: Gains {
                kp: kp_c,
                ki: ki_d,
                kd: kd_d,
            },
        };

        AutotuneState::Done(res)
    }
}

/// Helper to translate continuous gains (Kp, Ti, Td) into your discrete form
pub fn continuous_to_discrete<T: FloatNumber>(kp: T, ti: T, td: T, dt: T) -> Gains<T> {
    let ki = if ti > T::zero() {
        (kp / ti) * dt
    } else {
        T::zero()
    };
    let kd = if dt > T::zero() {
        (kp * td) / dt
    } else {
        T::zero()
    };
    Gains { kp, ki, kd }
}
