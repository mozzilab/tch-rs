use libc::c_int;

extern "C" {
    /// Returns the number of XPU (Intel GPU) devices available, 0 if libtorch has no XPU backend.
    pub fn atc_xpu_device_count() -> c_int;

    /// Waits for all kernels submitted to an XPU device to complete.
    pub fn atc_xpu_synchronize(device_index: i64);
}
