//! Microbenchmark for the deduplicating task scheduler.
//! Run: cargo run -p inkling2-agent --release --example scheduler_bench

use inkling2_agent::scheduler::TaskScheduler;
use std::time::Instant;

fn main() {
    let n = 250_000usize;
    let mut scheduler = TaskScheduler::default();
    let started = Instant::now();
    for i in 0..n {
        let id = format!("task-{i}");
        let _ = scheduler.submit(id, "goal", "inkling2");
    }
    let submit_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let mut duplicates_rejected = 0usize;
    for i in 0..10_000 {
        if scheduler.submit(format!("task-{i}"), "goal", "inkling2").is_err() {
            duplicates_rejected += 1;
        }
    }
    let duplicate_ms = started.elapsed().as_secs_f64() * 1000.0;

    let started = Instant::now();
    let mut listed = 0usize;
    for _ in 0..20 {
        listed += scheduler.list().len();
    }
    let list_ms = started.elapsed().as_secs_f64() * 1000.0;

    println!(
        "submit {n} tasks: {submit_ms:.2} ms ({:.0} tasks/s)",
        n as f64 / (submit_ms / 1000.0)
    );
    println!("10k duplicate rejects: {duplicates_rejected}, {duplicate_ms:.2} ms");
    println!("20 list() calls over {listed} records: {list_ms:.2} ms");
}
