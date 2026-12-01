use serde::{Deserialize, Serialize};

use crate::training::config::ScheduleKind;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LrScheduler {
    pub kind: ScheduleKind,
    pub initial_lr: f64,
    pub final_lr_ratio: f64,
    pub warmup_steps: u64,
    pub total_steps: u64,
    pub next_step: u64,
}

impl LrScheduler {
    pub fn new(
        kind: ScheduleKind,
        initial_lr: f64,
        final_lr_ratio: f64,
        warmup_steps: u64,
        total_steps: u64,
    ) -> Result<Self, &'static str> {
        if total_steps == 0 || warmup_steps >= total_steps {
            return Err("total_steps must be positive and greater than warmup_steps");
        }
        if !initial_lr.is_finite() || initial_lr <= 0.0 || !(0.0..=1.0).contains(&final_lr_ratio) {
            return Err("invalid learning-rate configuration");
        }
        Ok(Self {
            kind,
            initial_lr,
            final_lr_ratio,
            warmup_steps,
            total_steps,
            next_step: 0,
        })
    }

    /// Only the remaining epochs use the current dataset size.
    pub(super) fn resume_for_epochs(
        &mut self,
        epochs: std::ops::Range<usize>,
        steps_per_epoch: usize,
    ) {
        if epochs.is_empty() {
            return;
        }
        let remaining_steps = (epochs.len() as u64).saturating_mul(steps_per_epoch as u64);
        self.total_steps = self.next_step.saturating_add(remaining_steps);
        self.warmup_steps = self.warmup_steps.min(self.total_steps.saturating_sub(1));
    }

    /// LR for the next optimizer update. Calling this does not advance scheduler state.
    pub fn current_lr(&self) -> f64 {
        if self.warmup_steps > 0 && self.next_step < self.warmup_steps {
            return self.initial_lr * self.next_step as f64 / self.warmup_steps as f64;
        }
        let regular_steps = (self.total_steps - self.warmup_steps).max(1);
        let progress = self
            .next_step
            .saturating_sub(self.warmup_steps)
            .min(regular_steps - 1) as f64
            / (regular_steps - 1).max(1) as f64;
        let multiplier = match self.kind {
            ScheduleKind::Linear => 1.0 - progress * (1.0 - self.final_lr_ratio),
            ScheduleKind::Cosine | ScheduleKind::YoloxWarmCosine => {
                self.final_lr_ratio
                    + 0.5
                        * (1.0 - self.final_lr_ratio)
                        * (1.0 + (std::f64::consts::PI * progress).cos())
            }
        };
        self.initial_lr * multiplier
    }

    pub fn step(&mut self) -> f64 {
        let lr = self.current_lr();
        self.next_step = self.next_step.saturating_add(1).min(self.total_steps);
        lr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resume_has_no_off_by_one() {
        let mut scheduler = LrScheduler::new(ScheduleKind::Cosine, 0.1, 0.05, 2, 10).unwrap();
        for _ in 0..5 {
            scheduler.step();
        }
        let encoded = serde_json::to_vec(&scheduler).unwrap();
        let restored: LrScheduler = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(scheduler.current_lr(), restored.current_lr());
        assert_eq!(scheduler.step(), restored.clone().step());
    }

    #[test]
    fn resumed_schedule_ends_on_the_last_remaining_update() {
        // Two of four epochs completed at five optimizer updates per epoch.
        let mut saved = LrScheduler::new(ScheduleKind::Cosine, 1.0, 0.1, 2, 20).unwrap();
        for _ in 0..10 {
            saved.step();
        }
        for (steps_per_epoch, expected_total) in [(2, 14), (5, 20), (8, 26)] {
            let mut resumed = saved.clone();
            resumed.resume_for_epochs(2..4, steps_per_epoch);
            assert_eq!(resumed.next_step, 10);
            assert_eq!(resumed.total_steps, expected_total);
            for _ in 0..2 * steps_per_epoch - 1 {
                assert!(resumed.step() > 0.1);
            }
            assert!((resumed.step() - 0.1).abs() < 1e-12);
        }
    }

    #[test]
    fn exact_schedule_boundaries() {
        let mut scheduler = LrScheduler::new(ScheduleKind::Linear, 1.0, 0.1, 2, 5).unwrap();
        assert_eq!(scheduler.step(), 0.0);
        assert_eq!(scheduler.step(), 0.5);
        assert_eq!(scheduler.step(), 1.0);
        scheduler.step();
        assert!((scheduler.step() - 0.1).abs() < 1e-12);
    }
}
