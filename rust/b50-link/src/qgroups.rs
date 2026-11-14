//! Pure helpers of the b50-qgroups probe (src/bin/b50-qgroups.rs): queue-group classification and the JSON report.
//! Kept in the lib so `cargo test --release` can test them (a bin test target cannot link this panic=abort lib).
use crate::ze::{ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY};

pub const FLAG_COOPERATIVE_KERNELS: u32 = 4;
pub const FLAG_METRICS: u32 = 8;

/// One queue group as the driver reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Group {
    pub flags: u32,
    pub num_queues: u32,
    pub fill_pattern: usize,
}

/// A group that can copy but not compute: a blitter (BCS) engine group, separate from the compute (CCS) engines.
pub fn copy_only(g: &Group) -> bool {
    g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY != 0 && g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE == 0
}

pub fn flag_names(f: u32) -> Vec<&'static str> {
    let mut v = Vec::new();
    for (bit, n) in [
        (ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE, "compute"),
        (ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY, "copy"),
        (FLAG_COOPERATIVE_KERNELS, "cooperative_kernels"),
        (FLAG_METRICS, "metrics"),
    ] {
        if f & bit != 0 {
            v.push(n);
        }
    }
    v
}

/// JSON for one device's groups; `copy_only_ordinals` lists every copy-only group, first one is what the SSD tier
/// (`copy_ordinal()` in sycl-tier.cpp) and the hook's mask pick.
pub fn device_json(idx: usize, name: &str, pci: &str, groups: &[Group]) -> String {
    let gs: Vec<String> = groups
        .iter()
        .enumerate()
        .map(|(o, g)| {
            let names: Vec<String> = flag_names(g.flags).iter().map(|n| format!("\"{n}\"")).collect();
            format!(
                "{{\"ordinal\":{o},\"flags\":{},\"flag_names\":[{}],\"num_queues\":{},\"max_fill_pattern\":{},\"copy_only\":{}}}",
                g.flags,
                names.join(","),
                g.num_queues,
                g.fill_pattern,
                copy_only(g)
            )
        })
        .collect();
    let co: Vec<String> = groups.iter().enumerate().filter(|(_, g)| copy_only(g)).map(|(o, _)| o.to_string()).collect();
    let co_queues: u32 = groups.iter().filter(|g| copy_only(g)).map(|g| g.num_queues).sum();
    format!(
        "{{\"idx\":{idx},\"name\":{},\"pci\":\"{pci}\",\"groups\":[{}],\"copy_only_ordinals\":[{}],\"copy_only_queues\":{co_queues},\"has_copy_only\":{}}}",
        serde_json::to_string(name).unwrap_or_else(|_| "\"?\"".into()),
        gs.join(","),
        co.join(","),
        !co.is_empty()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Typical Xe2 discrete layout: CCS group, then main BCS, then link BCS engines.
    fn bmg_like() -> Vec<Group> {
        vec![
            Group { flags: 1 | 2 | 4 | 8, num_queues: 1, fill_pattern: 128 },
            Group { flags: 2, num_queues: 1, fill_pattern: 4 },
            Group { flags: 2, num_queues: 2, fill_pattern: 4 },
        ]
    }

    #[test]
    fn compute_group_is_not_copy_only() {
        let g = bmg_like();
        assert!(!copy_only(&g[0]));
        assert!(copy_only(&g[1]) && copy_only(&g[2]));
    }

    #[test]
    fn json_lists_copy_only_ordinals_and_queue_total() {
        let s = device_json(0, "Intel(R) Graphics [0xe212]", "0000:04:00.0", &bmg_like());
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["copy_only_ordinals"], serde_json::json!([1, 2]));
        assert_eq!(v["copy_only_queues"], 3);
        assert_eq!(v["has_copy_only"], true);
        assert_eq!(v["groups"][0]["flag_names"], serde_json::json!(["compute", "copy", "cooperative_kernels", "metrics"]));
    }

    #[test]
    fn compute_only_device_has_no_copy_group() {
        let s = device_json(1, "x", "?", &[Group { flags: 1 | 2, num_queues: 4, fill_pattern: 128 }]);
        let v: serde_json::Value = serde_json::from_str(&s).unwrap();
        assert_eq!(v["has_copy_only"], false);
        assert_eq!(v["copy_only_ordinals"], serde_json::json!([]));
    }
}
