//! Minimal hand-written Level Zero FFI (the subset b50-link uses). Layouts and values are taken from
//! `level_zero/ze_api.h` 1.32 in the engine image (MIT). Handles are opaque pointers.
#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_int, c_void};

pub type ze_result_t = u32;
pub type Handle = *mut c_void;
pub type ze_bool_t = u8;

pub const ZE_RESULT_SUCCESS: ze_result_t = 0;
pub const ZE_RESULT_NOT_READY: ze_result_t = 1;
pub const ZE_RESULT_ERROR_DEVICE_LOST: ze_result_t = 0x7000_0001;

pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
pub const ZE_STRUCTURE_TYPE_DEVICE_P2P_PROPERTIES: u32 = 0xb;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
pub const ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES: u32 = 0x17;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC: u32 = 0x18;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMPORT_FD: u32 = 0x19;
pub const ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD: u32 = 0x1a;
pub const ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES: u32 = 0x10008;
pub const ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC: u32 = 0x00020021;

pub const ZE_INIT_DRIVER_TYPE_FLAG_GPU: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 2;
pub const ZE_COMMAND_QUEUE_MODE_DEFAULT: u32 = 0;
pub const ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS: u32 = 1;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
pub const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: u32 = 2; // ZE_BIT(1): required for ordered immediate command lists
pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1;
pub const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 4;
pub const ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF: u32 = 2;
pub const ZE_DEVICE_P2P_PROPERTY_FLAG_ACCESS: u32 = 1;
pub const ZE_DEVICE_P2P_PROPERTY_FLAG_ATOMICS: u32 = 2;
pub const ZE_MEMORY_TYPE_UNKNOWN: u32 = 0;
pub const ZE_MEMORY_TYPE_HOST: u32 = 1;
pub const ZE_MEMORY_TYPE_DEVICE: u32 = 2;
pub const ZE_MEMORY_TYPE_SHARED: u32 = 3;

#[repr(C)]
pub struct ze_command_queue_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

#[repr(C)]
pub struct ze_command_list_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub command_queue_group_ordinal: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ze_pci_address_ext_t {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct ze_pci_speed_ext_t {
    pub gen_version: i32,
    pub width: i32,
    pub max_bandwidth: i64,
}

#[repr(C)]
pub struct ze_pci_ext_properties_t {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub address: ze_pci_address_ext_t,
    pub max_speed: ze_pci_speed_ext_t,
}

#[repr(C)]
pub struct ze_command_queue_group_properties_t {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_memory_fill_pattern_size: usize,
    pub num_queues: u32,
}

#[repr(C)]
pub struct ze_device_mem_alloc_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
pub struct ze_host_mem_alloc_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_context_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_event_pool_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub count: u32,
}

#[repr(C)]
pub struct ze_event_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub index: u32,
    pub signal: u32,
    pub wait: u32,
}

#[repr(C)]
pub struct ze_device_p2p_properties_t {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_physical_mem_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_ipc_mem_handle_t {
    pub data: [c_char; 64],
}

#[repr(C)]
pub struct ze_memory_allocation_properties_t {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub mem_type: u32,
    pub id: u64,
    pub page_size: u64,
}

#[repr(C)]
pub struct ze_external_memory_export_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_external_memory_export_fd_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub fd: c_int,
}

#[repr(C)]
pub struct ze_external_memory_import_fd_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub fd: c_int,
}

#[repr(C)]
pub struct ze_init_driver_type_desc_t {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct ze_device_properties_t {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub dev_type: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [c_char; 256],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ze_group_count_t {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

pub fn device_properties_zeroed() -> ze_device_properties_t {
    // SAFETY: plain-old-data struct; all-zero is a valid bit pattern.
    let mut p: ze_device_properties_t = unsafe { std::mem::zeroed() };
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    p
}
