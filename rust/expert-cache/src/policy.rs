//! Cache policy overrides read once from the environment (C ABI for the sink's RAM cache).

use std::sync::OnceLock;

fn env_f64(name: &str) -> f64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0)
}

/// count_decay2's selection-count half-life in tokens from `AE_RAM_HALF_LIFE` (0 = unset: the sink keeps 2).
#[no_mangle]
pub extern "C" fn aec_ram_half_life() -> f64 {
    static V: OnceLock<f64> = OnceLock::new();
    *V.get_or_init(|| env_f64("AE_RAM_HALF_LIFE").min(1.0e6))
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_positive_only() {
        assert_eq!(super::env_f64("AE_TEST_UNSET_VAR_XYZ"), 0.0);
    }
}
