//! One-line in-place progress bar (Omar explicit: tail -f must show a
//! single updating line, never repeating spam lines).
//!
//! Every redraw is `\r` + line + spaces to clear leftovers, flushed.
//! No `\n` until `finish()`. Throttled to ~4 redraws/sec plus the
//! final 100% line, so redirected logs stay one logical line.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub fn format_duration(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return "--:--".to_string();
    }
    let s = secs.round() as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

/// Pure bar text (no \r/\n) so tests can assert single-line shape.
pub fn format_bar(done: usize, total: usize, elapsed_secs: f64) -> String {
    let total = total.max(1);
    let done = done.min(total);
    let frac = done as f64 / total as f64;
    let width = 30usize;
    let filled = (frac * width as f64).round() as usize;
    let bar: String = "█".repeat(filled) + &"░".repeat(width - filled);
    let eta = if done > 0 && done < total {
        elapsed_secs / done as f64 * (total - done) as f64
    } else {
        0.0
    };
    format!(
        "Self-play: {:3.0}%|{}| {}/{} [{}<{}]",
        frac * 100.0,
        bar,
        done,
        total,
        format_duration(elapsed_secs),
        format_duration(eta),
    )
}

pub struct ProgressBar {
    total: usize,
    done: AtomicUsize,
    started: Instant,
    last_draw: Mutex<Instant>,
    enabled: bool,
}

impl ProgressBar {
    pub fn new(total: usize) -> Self {
        let bar = ProgressBar {
            total,
            done: AtomicUsize::new(0),
            started: Instant::now(),
            last_draw: Mutex::new(Instant::now() - Duration::from_secs(1)),
            enabled: total > 0,
        };
        bar.draw(true);
        bar
    }

    /// Thread-safe: call once per finished game from any worker.
    pub fn inc(&self) {
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        self.draw(done >= self.total);
    }

    fn draw(&self, force: bool) {
        if !self.enabled {
            return;
        }
        let mut last = self.last_draw.lock().unwrap();
        if !force && last.elapsed() < Duration::from_millis(250) {
            return;
        }
        *last = Instant::now();
        let line = format_bar(
            self.done.load(Ordering::Relaxed),
            self.total,
            self.started.elapsed().as_secs_f64(),
        );
        let mut out = std::io::stdout().lock();
        // \r returns to line start; trailing spaces erase any longer
        // previous line. No newline: tail -f sees one updating line.
        let _ = write!(out, "\r{line}    ");
        let _ = out.flush();
    }

    /// Final 100% redraw + the single newline ending the bar line.
    pub fn finish(&self) {
        if !self.enabled {
            return;
        }
        self.done.store(self.total, Ordering::Relaxed);
        self.draw(true);
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out);
        let _ = out.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_is_single_line_with_counts_and_eta() {
        let line = format_bar(37, 100, 50.0);
        assert!(!line.contains('\n') && !line.contains('\r'));
        assert!(line.contains("37/100"), "{line}");
        assert!(line.contains("37%"), "{line}");
        assert!(line.contains("[00:50<01:25]"), "{line}"); // eta 50/37*63=85s
    }

    #[test]
    fn bar_edges() {
        assert!(format_bar(0, 100, 0.0).contains("0/100"));
        assert!(format_bar(100, 100, 136.0).contains("100%"));
        assert!(format_bar(5, 0, 1.0).contains("1/1")); // total clamped
    }
}
