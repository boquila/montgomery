use serde::{Deserialize, Serialize};

use crate::training::config::ScheduleKind;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LrScheduler {
    pub kind: ScheduleKind,
    #[serde(default)]
    quadratic_warmup: bool,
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
        let quadratic_warmup = kind == ScheduleKind::YoloxWarmCosine;
        if total_steps == 0 || (!quadratic_warmup && warmup_steps >= total_steps) {
            return Err("invalid schedule length or warmup duration");
        }
        if !initial_lr.is_finite() || initial_lr <= 0.0 || !(0.0..=1.0).contains(&final_lr_ratio) {
            return Err("invalid learning-rate configuration");
        }
        Ok(Self {
            kind,
            quadratic_warmup,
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
        completed_steps: u64,
        epochs: std::ops::Range<usize>,
        steps_per_epoch: usize,
    ) -> Result<(), &'static str> {
        if epochs.is_empty() {
            return Ok(());
        }
        let total_steps = epochs
            .len()
            .checked_mul(steps_per_epoch)
            .and_then(|remaining| completed_steps.checked_add(remaining as u64))
            .ok_or("optimizer step count overflow")?;
        if total_steps < self.total_steps && !self.quadratic_warmup {
            // Decay needs two positions to reach both the initial and final rates.
            self.warmup_steps = self.warmup_steps.min(total_steps.saturating_sub(2));
        }
        self.next_step = completed_steps;
        self.total_steps = total_steps;
        Ok(())
    }

    /// LR for the next optimizer update. Calling this does not advance scheduler state.
    pub fn current_lr(&self) -> f64 {
        if self.warmup_steps > 0 && self.next_step < self.warmup_steps {
            let fraction = self.next_step as f64 / self.warmup_steps as f64;
            return self.initial_lr
                * if self.quadratic_warmup {
                    fraction * fraction
                } else {
                    fraction
                };
        }
        let regular_steps = self.total_steps.saturating_sub(self.warmup_steps).max(1);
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
    fn yolox_can_finish_and_resume_during_quadratic_warmup() {
        let mut scheduler =
            LrScheduler::new(ScheduleKind::YoloxWarmCosine, 1.0, 0.05, 8, 3).unwrap();
        assert_eq!(scheduler.step(), 0.0);
        assert_eq!(scheduler.step(), 1.0 / 64.0);
        assert_eq!(scheduler.step(), 4.0 / 64.0);
        let mut saved = serde_json::to_value(&scheduler).unwrap();
        let mut restored: LrScheduler = serde_json::from_value(saved.clone()).unwrap();
        restored.resume_for_epochs(3, 1..4, 3).unwrap();
        assert_eq!(restored.step(), 9.0 / 64.0);
        restored.next_step = 8;
        assert_eq!(restored.step(), 1.0);

        saved.as_object_mut().unwrap().remove("quadratic_warmup");
        let previous: LrScheduler = serde_json::from_value(saved).unwrap();
        assert_eq!(previous.current_lr(), 3.0 / 8.0);
    }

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
            resumed
                .resume_for_epochs(10, 2..4, steps_per_epoch)
                .unwrap();
            assert_eq!(resumed.next_step, 10);
            assert_eq!(resumed.total_steps, expected_total);
            for _ in 0..2 * steps_per_epoch - 1 {
                assert!(resumed.step() > 0.1);
            }
            assert!((resumed.step() - 0.1).abs() < 1e-12);
        }
    }

    #[test]
    fn shrinking_during_warmup_reaches_the_final_rate() {
        let mut saved = LrScheduler::new(ScheduleKind::Linear, 1.0, 0.1, 15, 20).unwrap();
        for _ in 0..10 {
            saved.step();
        }
        for remaining_steps in [1, 3, 6] {
            let mut resumed = saved.clone();
            resumed
                .resume_for_epochs(10, 1..2, remaining_steps)
                .unwrap();
            for _ in 1..remaining_steps {
                assert!(resumed.step() > 0.1);
            }
            assert!((resumed.step() - 0.1).abs() < 1e-12);
        }
    }

    #[test]
    fn resume_uses_completed_updates_when_the_old_schedule_ran_out() {
        let mut scheduler = LrScheduler::new(ScheduleKind::Cosine, 1.0, 0.1, 0, 6).unwrap();
        for _ in 0..9 {
            scheduler.step();
        }
        assert_eq!(scheduler.next_step, 6);
        scheduler.resume_for_epochs(9, 3..6, 4).unwrap();
        assert_eq!(scheduler.next_step, 9);
        assert_eq!(scheduler.total_steps, 21);
    }

    #[test]
    fn resume_preserves_explicit_warmup_on_an_unchanged_schedule() {
        let mut scheduler = LrScheduler::new(ScheduleKind::Linear, 1.0, 0.1, 3, 4).unwrap();
        for _ in 0..2 {
            scheduler.step();
        }
        let saved = scheduler.clone();
        scheduler.resume_for_epochs(2, 1..2, 2).unwrap();
        assert_eq!(scheduler, saved);
        scheduler.step();
        scheduler.step();
        let finished = scheduler.clone();
        scheduler.resume_for_epochs(4, 2..2, 5).unwrap();
        assert_eq!(scheduler, finished);
    }

    #[test]
    fn exact_schedule_boundaries() {
        let mut single = LrScheduler::new(ScheduleKind::Linear, 1.0, 0.1, 0, 1).unwrap();
        assert_eq!(single.step(), 1.0);
        let mut scheduler = LrScheduler::new(ScheduleKind::Linear, 1.0, 0.1, 2, 5).unwrap();
        assert_eq!(scheduler.step(), 0.0);
        assert_eq!(scheduler.step(), 0.5);
        assert_eq!(scheduler.step(), 1.0);
        scheduler.step();
        assert!((scheduler.step() - 0.1).abs() < 1e-12);
    }
}
