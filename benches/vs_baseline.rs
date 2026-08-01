// Сравнение с идиоматичным кодом на std-итераторах, который LLVM автовекторизует
// сам. Это честный baseline: именно так напишет человек, который не берёт эту библиотеку.
// Запуск: cargo bench

use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use simd_vector_engine::{engine, parallel, AlignedVec};

const N: usize = 16 * 1024 * 1024;
const THRESHOLD: i32 = 500;

fn data() -> AlignedVec<i32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    AlignedVec::from_fn(N, |_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as i32) % 1000
    })
}

fn bench_count(c: &mut Criterion) {
    let v = data();
    let mut g = c.benchmark_group("count_gt_i32");
    g.throughput(Throughput::Bytes((N * 4) as u64));

    g.bench_function("std_iterator", |b| {
        b.iter(|| v.iter().filter(|&&x| x > black_box(THRESHOLD)).count())
    });
    g.bench_function("sve_simd", |b| {
        b.iter(|| engine::count_gt_i32(&v, black_box(THRESHOLD)))
    });
    g.bench_function("sve_parallel", |b| {
        b.iter(|| parallel::count_gt_i32(&v, black_box(THRESHOLD)))
    });
    g.finish();
}

fn bench_sum(c: &mut Criterion) {
    let v = data();
    let mut g = c.benchmark_group("sum_i32");
    g.throughput(Throughput::Bytes((N * 4) as u64));

    g.bench_function("std_iterator", |b| {
        b.iter(|| v.iter().map(|&x| x as i64).sum::<i64>())
    });
    g.bench_function("sve_simd", |b| b.iter(|| engine::sum_i32(&v)));
    g.bench_function("sve_parallel", |b| b.iter(|| parallel::sum_i32(&v)));
    g.finish();
}

fn bench_find(c: &mut Criterion) {
    let v = data();
    // заведомо отсутствующее значение — худший случай, полный проход
    let needle = i32::MIN + 7;
    let mut g = c.benchmark_group("find_i32_worst_case");
    g.throughput(Throughput::Bytes((N * 4) as u64));

    g.bench_function("std_iterator", |b| {
        b.iter(|| v.iter().position(|&x| x == black_box(needle)))
    });
    g.bench_function("sve_simd", |b| {
        b.iter(|| engine::find_i32(&v, black_box(needle)))
    });
    g.finish();
}

fn bench_filter(c: &mut Criterion) {
    let v = data();
    let mut out = vec![0i32; N];
    let mut g = c.benchmark_group("filter_into_i32");
    g.throughput(Throughput::Bytes((N * 4) as u64));

    g.bench_function("std_iterator", |b| {
        b.iter(|| {
            let mut w = 0usize;
            for &x in v.iter() {
                if x > black_box(THRESHOLD) {
                    out[w] = x;
                    w += 1;
                }
            }
            w
        })
    });
    g.bench_function("sve_simd", |b| {
        b.iter(|| engine::filter_into_i32(&v, black_box(THRESHOLD), &mut out))
    });
    g.finish();
}

criterion_group!(benches, bench_count, bench_sum, bench_find, bench_filter);
criterion_main!(benches);
