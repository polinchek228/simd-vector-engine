//! SIMD-ядра с выбором реализации в рантайме.

pub mod aligned;
pub mod cpu;
pub mod engine;
pub mod kernels;
pub mod parallel;

pub use aligned::{AlignedVec, SIMD_ALIGN};
pub use cpu::{CpuFeatures, Isa};
