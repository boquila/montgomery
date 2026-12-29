use burn::{
    module::Module,
    tensor::{DType, Device, FloatDType},
};
use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleAdapter, ModuleContext, StoreTensor};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

pub(super) fn load<M: Module>(
    mut model: M,
    store: BurnpackStore,
    device: &Device,
    prepare: impl FnOnce(&mut M),
) -> crate::Result<M> {
    if device.is_autodiff() || device.settings().float_dtype != FloatDType::F32 {
        return crate::artifact::load_burnpack(model, store);
    }

    let guard = FoldGuard::default();
    let adapter = HalfPrecisionAdapter::new().chain(guard.clone());
    crate::artifact::apply_burnpack(&mut model, store.with_from_adapter(adapter))?;
    if !guard.unsafe_to_fold.load(Ordering::Relaxed) {
        prepare(&mut model);
    }
    Ok(model)
}

#[derive(Clone, Default)]
struct FoldGuard {
    unsafe_to_fold: Arc<AtomicBool>,
}

impl ModuleAdapter for FoldGuard {
    fn adapt(&self, tensor: StoreTensor, ctx: ModuleContext<'_>) -> StoreTensor {
        if ctx.module_type() != Some("Struct:BatchNorm") || tensor.dtype() != DType::F32 {
            return tensor;
        }

        // Native FP16 weights have nonzero magnitude in [2^-24, 65504]. With
        // epsilon >= 1e-5 these bounds keep nonzero weight * scale above 5e-36
        // and the folded bias below 3.2e34, leaving room to add both RepVGG branches.
        let safe: fn(f32) -> bool = match tensor.name().rsplit('.').next() {
            Some("running_var") => |v| (0.0..=1e16).contains(&v),
            Some("gamma") => |v| v == 0.0 || (1e-20..=1e16).contains(&v.abs()),
            Some("beta" | "running_mean") => |v| v.abs() <= 1e16,
            _ => return tensor,
        };
        let name = tensor.name().to_owned();
        let shape = tensor.shape().into();
        let unsafe_to_fold = self.unsafe_to_fold.clone();
        burn_store::bridge::map_data(tensor, name, DType::F32, shape, move |data| {
            if !data
                .as_slice::<f32>()
                .is_ok_and(|values| values.iter().copied().all(safe))
            {
                unsafe_to_fold.store(true, Ordering::Relaxed);
            }
            data
        })
    }

    fn clone_box(&self) -> Box<dyn ModuleAdapter> {
        Box::new(self.clone())
    }
}
