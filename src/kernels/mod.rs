pub mod scalar;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx2;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub mod avx512;

#[cfg(target_arch = "aarch64")]
pub mod neon;
