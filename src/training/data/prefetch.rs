use std::sync::mpsc::{Receiver, sync_channel};

use burn::tensor::Device;

use crate::training::engine::EpochBatchSource;

/// Prepare host data while the trainer runs the preceding batch. Device operations stay on the
/// trainer thread so uploads and model operations share the same backend stream.
pub(crate) trait PrepareBatch<B>: EpochBatchSource<B> + Send {
    type Host: Send;

    fn prepare(&mut self) -> Result<Option<Self::Host>, String>;
    fn upload(batch: Self::Host, device: &Device) -> Result<B, String>;
}

struct ReceivingBatches<'a, H, B> {
    count: usize,
    receiver: Receiver<Result<H, String>>,
    device: &'a Device,
    upload: fn(H, &Device) -> Result<B, String>,
}

impl<H, B> EpochBatchSource<B> for ReceivingBatches<'_, H, B> {
    fn batch_count(&self) -> usize {
        self.count
    }

    fn next_batch(&mut self) -> Result<Option<B>, String> {
        self.receiver
            .recv()
            .ok()
            .transpose()?
            .map(|host| (self.upload)(host, self.device))
            .transpose()
    }
}

pub(crate) fn with_prefetch<B, R, S: PrepareBatch<B>>(
    source: &mut S,
    device: &Device,
    train: impl FnOnce(&mut dyn EpochBatchSource<B>) -> R,
) -> R {
    let count = source.batch_count();
    std::thread::scope(|scope| {
        // The formatter already owns the configured prefetch window. A rendezvous adds
        // no extra queue and dropping the receiver releases the producer on early return.
        let (sender, receiver) = sync_channel(0);
        scope.spawn(move || {
            for _ in 0..count {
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
            receiver,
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
        with_prefetch(&mut source, &device, |batches| {
            assert_eq!(batches.batch_count(), 4);
            assert_eq!(batches.next_batch(), Ok(Some(7)));
            assert_eq!(batches.next_batch(), Ok(Some(3)));
            assert_eq!(batches.next_batch().unwrap_err(), "bad image");
            assert_eq!(batches.next_batch(), Ok(None));
        });
        assert_eq!(source.0.len(), 1);
        let mut source = Source((0..100).map(Ok).collect());
        with_prefetch(&mut source, &device, |batches| {
            assert_eq!(batches.next_batch(), Ok(Some(0)))
        });
        assert!(source.0.len() >= 98);
    }
}
