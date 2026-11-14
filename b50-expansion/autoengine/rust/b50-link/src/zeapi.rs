//! The Level Zero entry points the relay uses, behind a small vtable so the relay logic can be unit-tested
//! on the host with a mock. The real vtable resolves from libze_loader.so.1 (dlopen + dlsym); it is only
//! built when a link is created inside the engine, so the host tests never touch the loader.
#![allow(non_snake_case)]

use crate::ze::*;
use std::ffi::{c_char, c_int, c_void};

/// Function table for the L0 calls the relay makes. Every fn is `unsafe extern "C"` so the real one is the
/// loader symbol as-is and a mock is a plain function.
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub struct Ze {
    pub event_pool_create: unsafe extern "C" fn(Handle, *const ze_event_pool_desc_t, u32, *mut Handle, *mut Handle) -> ze_result_t,
    pub event_pool_destroy: unsafe extern "C" fn(Handle) -> ze_result_t,
    pub event_create: unsafe extern "C" fn(Handle, *const ze_event_desc_t, *mut Handle) -> ze_result_t,
    pub event_destroy: unsafe extern "C" fn(Handle) -> ze_result_t,
    pub event_host_synchronize: unsafe extern "C" fn(Handle, u64) -> ze_result_t,
    pub event_query_status: unsafe extern "C" fn(Handle) -> ze_result_t,
    pub event_host_signal: unsafe extern "C" fn(Handle) -> ze_result_t,
    pub event_host_reset: unsafe extern "C" fn(Handle) -> ze_result_t,
    pub mem_alloc_host: unsafe extern "C" fn(Handle, *const ze_host_mem_alloc_desc_t, usize, usize, *mut *mut c_void) -> ze_result_t,
    pub mem_free: unsafe extern "C" fn(Handle, *mut c_void) -> ze_result_t,
    pub cl_append_signal_event: unsafe extern "C" fn(Handle, Handle) -> ze_result_t,
    pub cl_append_wait_on_events: unsafe extern "C" fn(Handle, u32, *mut Handle) -> ze_result_t,
    pub cl_append_event_reset: unsafe extern "C" fn(Handle, Handle) -> ze_result_t,
    // used by the step-2e upload ring
    pub cl_create_immediate: unsafe extern "C" fn(Handle, Handle, *const ze_command_queue_desc_t, *mut Handle) -> ze_result_t,
    pub cl_append_memory_copy: unsafe extern "C" fn(Handle, *mut c_void, *const c_void, usize, Handle, u32, *mut Handle) -> ze_result_t,
    pub cl_destroy: unsafe extern "C" fn(Handle) -> ze_result_t,
}

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(h: *mut c_void, name: *const c_char) -> *mut c_void;
}

macro_rules! sym {
    ($h:expr, $name:literal) => {{
        // SAFETY: NUL-terminated literal; the transmute target type is fixed by the field it initialises.
        let p = unsafe { dlsym($h, concat!($name, "\0").as_ptr() as *const c_char) };
        if p.is_null() {
            return Err(concat!("b50link: missing ", $name));
        }
        unsafe { std::mem::transmute::<*mut c_void, _>(p) }
    }};
}

/// The Level Zero loader's dlopen handle (the already-loaded one if any).
pub fn loader_handle() -> Result<*mut c_void, &'static str> {
    // SAFETY: dlopen of a loaded system library by soname (RTLD_LAZY|RTLD_NOLOAD = 1|4).
    let h = unsafe { dlopen(c"libze_loader.so.1".as_ptr(), 1 | 4) };
    let h = if h.is_null() {
        // SAFETY: fall back to a normal load.
        unsafe { dlopen(c"libze_loader.so.1".as_ptr(), 1) }
    } else {
        h
    };
    if h.is_null() {
        return Err("b50link: libze_loader.so.1 not found");
    }
    Ok(h)
}

/// One loader symbol by name, for entry points outside the vtable.
pub fn sym_raw(h: *mut c_void, name: &std::ffi::CStr) -> Result<*mut c_void, &'static str> {
    // SAFETY: NUL-terminated name, live handle.
    let p = unsafe { dlsym(h, name.as_ptr()) };
    if p.is_null() { Err("b50link: missing loader symbol") } else { Ok(p) }
}

/// Resolve the real vtable from the already-loaded Level Zero loader.
pub fn real() -> Result<Ze, &'static str> {
    let h = loader_handle()?;
    Ok(Ze {
        event_pool_create: sym!(h, "zeEventPoolCreate"),
        event_pool_destroy: sym!(h, "zeEventPoolDestroy"),
        event_create: sym!(h, "zeEventCreate"),
        event_destroy: sym!(h, "zeEventDestroy"),
        event_host_synchronize: sym!(h, "zeEventHostSynchronize"),
        event_query_status: sym!(h, "zeEventQueryStatus"),
        event_host_signal: sym!(h, "zeEventHostSignal"),
        event_host_reset: sym!(h, "zeEventHostReset"),
        mem_alloc_host: sym!(h, "zeMemAllocHost"),
        mem_free: sym!(h, "zeMemFree"),
        cl_append_signal_event: sym!(h, "zeCommandListAppendSignalEvent"),
        cl_append_wait_on_events: sym!(h, "zeCommandListAppendWaitOnEvents"),
        cl_append_event_reset: sym!(h, "zeCommandListAppendEventReset"),
        cl_create_immediate: sym!(h, "zeCommandListCreateImmediate"),
        cl_append_memory_copy: sym!(h, "zeCommandListAppendMemoryCopy"),
        cl_destroy: sym!(h, "zeCommandListDestroy"),
    })
}
