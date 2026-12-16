use std::{
    iter::Take,
    sync::mpsc::{IntoIter, sync_channel},
};

use burn::tensor::Device;

use crate::training::engine::EpochBatchSource;

/// Prepare the next batch while the trainer runs the preceding batch.
pub(crate) trait PrepareBatch<B>: EpochBatchSource<B> + Send {
    type Host: Send;

    /// Number of additional host batches that can wait in the channel while
    /// the producer formats the next one within the configured prefetch limit.
    fn queue_capacity(&self) -> usize {
        0
    }

    fn prepare(&mut self) -> Result<Option<Self::Host>, String>;
    fn upload(batch: Self::Host, device: &Device) -> Result<B, String>;
}

struct ReceivingBatches<'a, H, B> {
    count: usize,
    receiver: Take<IntoIter<Result<H, String>>>,
    device: &'a Device,
    upload: fn(H, &Device) -> Result<B, String>,
}

impl<H, B> EpochBatchSource<B> for ReceivingBatches<'_, H, B> {
    fn batch_count(&self) -> usize {
        self.count
    }

    fn next_batch(&mut self) -> Result<Option<B>, String> {
        self.receiver
            .next()
            .transpose()?
            .map(|host| (self.upload)(host, self.device))
            .transpose()
    }
}

pub(crate) fn with_prefetch<B, R, S: PrepareBatch<B>>(
    source: &mut S,
    device: &Device,
    limit: Option<usize>,
    train: impl FnOnce(&mut dyn EpochBatchSource<B>) -> R,
) -> R {
    let total = source.batch_count();
    let count = limit.unwrap_or(total).min(total);
    std::thread::scope(|scope| {
        // Drop the receiver on early return to release a blocked producer.
        let (sender, receiver) = sync_channel(source.queue_capacity().min(count));
        scope.spawn(move || {
            // A limited AutoBatch probe stages the next batch just as ordinary training does.
            for _ in 0..total {
                let Some(batch) = source.prepare().transpose() else {
                    break;
                };
                let failed = batch.is_err();
                if sender.send(batch).is_err() || failed {
                    break;
                }
            }
        });
        train(&mut ReceivingBatches {
            count,
            receiver: receiver.into_iter().take(count),
            device,
            upload: S::upload,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::VecDeque, thread};

    struct Source(VecDeque<Result<u32, String>>);

    impl EpochBatchSource<u32> for Source {
        fn batch_count(&self) -> usize {
            self.0.len()
        }
        fn next_batch(&mut self) -> Result<Option<u32>, String> {
            self.0.pop_front().transpose()
        }
    }

    impl PrepareBatch<u32> for Source {
        type Host = (u32, thread::ThreadId);
        fn prepare(&mut self) -> Result<Option<Self::Host>, String> {
            self.next_batch()
                .map(|n| n.map(|n| (n, thread::current().id())))
        }
        fn upload((n, worker): Self::Host, _: &Device) -> Result<u32, String> {
            assert_ne!(worker, thread::current().id());
            Ok(n)
        }
    }

    #[test]
    fn prefetch_preserves_order_errors_and_early_exit() {
        let device = Device::flex();
        let mut source = Source([Ok(7), Ok(3), Err("bad image".into()), Ok(4)].into());
        with_prefetch(&mut source, &device, None, |batches| {
            assert_eq!(batches.batch_count(), 4);
            assert_eq!(batches.next_batch(), Ok(Some(7)));
            assert_eq!(batches.next_batch(), Ok(Some(3)));
            assert_eq!(batches.next_batch().unwrap_err(), "bad image");
            assert_eq!(batches.next_batch(), Ok(None));
        });
        assert_eq!(source.0.len(), 1);
        let mut source = Source((0..100).map(Ok).collect());
        with_prefetch(&mut source, &device, None, |batches| {
            assert_eq!(batches.next_batch(), Ok(Some(0)))
        });
        assert!(source.0.len() >= 98);
        let mut source = Source((0..4).map(Ok).collect());
        with_prefetch(&mut source, &device, Some(1), |batches| {
            assert_eq!(batches.batch_count(), 1);
            assert_eq!(batches.next_batch(), Ok(Some(0)));
            assert_eq!(batches.next_batch(), Ok(None));
        });
        assert_eq!(source.0.len(), 2);
    }
}
