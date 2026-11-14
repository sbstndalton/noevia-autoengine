//! b50-qgroups: query-only Level Zero probe (council r2 item 12(b)). For every GPU device it prints the command
//! queue groups (ordinal, flags, queue count, fill-pattern size) and whether a copy-only group exists, as one JSON
//! object on stdout. It creates no context, allocates nothing and submits nothing: zeInit, zeDriverGet,
//! zeDeviceGet, zeDeviceGetProperties, zeDevicePciGetPropertiesExt and zeDeviceGetCommandQueueGroupProperties only.
//!
//!   b50-qgroups            JSON report (exit 0 when at least one device answered, else 1)
use b50link::ze::*;
use b50link::zeapi::{loader_handle, sym_raw};
use std::ffi::{c_char, c_void, CStr};

const FLAG_COOPERATIVE_KERNELS: u32 = 4;
const FLAG_METRICS: u32 = 8;

/// One queue group as the driver reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Group {
    flags: u32,
    num_queues: u32,
    fill_pattern: usize,
}

/// A group that can copy but not compute: a blitter (BCS) engine group, separate from the compute (CCS) engines.
fn copy_only(g: &Group) -> bool {
    g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY != 0 && g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE == 0
}

fn flag_names(f: u32) -> Vec<&'static str> {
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
fn device_json(idx: usize, name: &str, pci: &str, groups: &[Group]) -> String {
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

type FInit = unsafe extern "C" fn(u32) -> ze_result_t;
type FGet = unsafe extern "C" fn(Handle, *mut u32, *mut Handle) -> ze_result_t;
type FDrvGet = unsafe extern "C" fn(*mut u32, *mut Handle) -> ze_result_t;
type FProps = unsafe extern "C" fn(Handle, *mut ze_device_properties_t) -> ze_result_t;
type FPci = unsafe extern "C" fn(Handle, *mut ze_pci_ext_properties_t) -> ze_result_t;
type FQg = unsafe extern "C" fn(Handle, *mut u32, *mut ze_command_queue_group_properties_t) -> ze_result_t;

fn sym<T>(h: *mut c_void, name: &CStr) -> Result<T, String> {
    let p = sym_raw(h, name).map_err(|_| format!("missing {}", name.to_string_lossy()))?;
    // SAFETY: T is the documented signature of the named loader entry point.
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
}

fn query(qg: FQg, dev: Handle) -> Result<Vec<Group>, String> {
    let mut n = 0u32;
    // SAFETY: count query with a null array.
    let r = unsafe { qg(dev, &mut n, std::ptr::null_mut()) };
    if r != ZE_RESULT_SUCCESS || n == 0 || n > 64 {
        return Err(format!("zeDeviceGetCommandQueueGroupProperties count: rc={r:#x} n={n}"));
    }
    let mut v: Vec<ze_command_queue_group_properties_t> = (0..n)
        .map(|_| ze_command_queue_group_properties_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES,
            p_next: std::ptr::null_mut(),
            flags: 0,
            max_memory_fill_pattern_size: 0,
            num_queues: 0,
        })
        .collect();
    // SAFETY: v holds n correctly typed out-structs.
    let r = unsafe { qg(dev, &mut n, v.as_mut_ptr()) };
    if r != ZE_RESULT_SUCCESS {
        return Err(format!("zeDeviceGetCommandQueueGroupProperties: rc={r:#x}"));
    }
    Ok(v.iter().take(n as usize).map(|g| Group { flags: g.flags, num_queues: g.num_queues, fill_pattern: g.max_memory_fill_pattern_size }).collect())
}

fn run() -> Result<Vec<String>, String> {
    let h = loader_handle().map_err(|e| e.to_string())?;
    let init: FInit = sym(h, c"zeInit")?;
    let drv_get: FDrvGet = sym(h, c"zeDriverGet")?;
    let dev_get: FGet = sym(h, c"zeDeviceGet")?;
    let props: FProps = sym(h, c"zeDeviceGetProperties")?;
    let pci: FPci = sym(h, c"zeDevicePciGetPropertiesExt")?;
    let qg: FQg = sym(h, c"zeDeviceGetCommandQueueGroupProperties")?;
    // SAFETY: plain loader calls with valid out-pointers throughout.
    unsafe {
        let r = init(1); // ZE_INIT_FLAG_GPU_ONLY
        if r != ZE_RESULT_SUCCESS {
            return Err(format!("zeInit rc={r:#x}"));
        }
        let mut nd = 0u32;
        drv_get(&mut nd, std::ptr::null_mut());
        let mut drivers = vec![std::ptr::null_mut(); nd as usize];
        drv_get(&mut nd, drivers.as_mut_ptr());
        let mut out = Vec::new();
        for drv in drivers {
            let mut n = 0u32;
            dev_get(drv, &mut n, std::ptr::null_mut());
            let mut devs = vec![std::ptr::null_mut(); n as usize];
            dev_get(drv, &mut n, devs.as_mut_ptr());
            for dev in devs {
                let mut p = device_properties_zeroed();
                let name = if props(dev, &mut p) == ZE_RESULT_SUCCESS {
                    CStr::from_ptr(p.name.as_ptr() as *const c_char).to_string_lossy().into_owned()
                } else {
                    "?".into()
                };
                let mut pp: ze_pci_ext_properties_t = std::mem::zeroed();
                pp.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
                let bdf = if pci(dev, &mut pp) == ZE_RESULT_SUCCESS {
                    let a = pp.address;
                    format!("{:04x}:{:02x}:{:02x}.{}", a.domain, a.bus, a.device, a.function)
                } else {
                    "?".into()
                };
                let groups = query(qg, dev)?;
                out.push(device_json(out.len(), &name, &bdf, &groups));
            }
        }
        Ok(out)
    }
}

fn main() {
    let env: Vec<String> = ["ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "UR_L0_USE_COPY_ENGINE", "SYCL_PI_LEVEL_ZERO_USE_COPY_ENGINE", "UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD"]
        .iter()
        .map(|k| format!("\"{k}\":{}", serde_json::to_string(&std::env::var(k).ok()).unwrap()))
        .collect();
    match run() {
        Ok(devs) if !devs.is_empty() => {
            println!("{{\"probe\":\"b50-qgroups\",\"env\":{{{}}},\"devices\":[{}]}}", env.join(","), devs.join(","));
        }
        Ok(_) => {
            println!("{{\"probe\":\"b50-qgroups\",\"error\":\"no Level Zero GPU devices\"}}");
            std::process::exit(1);
        }
        Err(e) => {
            println!("{{\"probe\":\"b50-qgroups\",\"error\":{}}}", serde_json::to_string(&e).unwrap());
            std::process::exit(1);
        }
    }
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
