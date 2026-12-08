//! Run the standalone Whiteout benchmark outside the test harness.

#[path = "../tests/standalone_bench.rs"]
mod benchmark;

fn main() {
    benchmark::run_benchmark();
}
