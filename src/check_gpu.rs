use std::process::ExitCode;

pub(super) fn run() -> ExitCode {
    match probe() {
        Ok(adapter) => {
            println!("✓ GPU ready · {adapter}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("× GPU unavailable · {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(feature = "gpu", not(target_family = "wasm")))]
fn probe() -> montgomery::Result<String> {
    use burn::tensor::{Device, Tensor, wgpu::wgpu::DeviceType};

    let (device, setup) = Device::wgpu_options()
        .init_with_setup()
        .map_err(|_| "could not initialize the WGPU adapter")?;
    let info = setup.adapter.get_info();
    if info.device_type == DeviceType::Cpu {
        return Err(format!("{} is a software adapter", info.name).into());
    }
    let input = Tensor::<1>::from_floats([2.0, -3.0], &device);
    if input.square().try_into_vec_as::<f32>()? != [4.0, 9.0] {
        return Err("incorrect GPU compute result".into());
    }
    Ok(format!("{} ({:?})", info.name, info.backend))
}

#[cfg(not(all(feature = "gpu", not(target_family = "wasm"))))]
fn probe() -> montgomery::Result<String> {
    Err("requires a native build with --features gpu".into())
}
