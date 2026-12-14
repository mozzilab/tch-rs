// Smoke test for the XPU (Intel GPU) device: runs a small bf16 matmul on the device.
use tch::{Device, Kind, Tensor, Xpu};

fn main() {
    println!("xpu device count: {}", Xpu::device_count());
    if !Xpu::is_available() {
        println!("no XPU device available");
        return;
    }
    let device = Device::Xpu(0);
    let x = Tensor::randn([4, 4], (Kind::Float, device)).to_kind(Kind::BFloat16);
    let y = x.matmul(&x);
    Xpu::synchronize(0);
    println!("result on {:?}, kind {:?}, sum {:?}", y.device(), y.kind(), y.to_kind(Kind::Float).sum(Kind::Float));
    assert_eq!(y.device(), device);
    assert_eq!(y.to_device(Device::Cpu).device(), Device::Cpu);
}
