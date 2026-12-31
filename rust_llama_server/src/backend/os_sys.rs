//! Pure-Rust OS & memory telemetry replacing C helpers in `c_shim.c`.
//! Uses only standard OS syscalls (`libc`) and Metal framework device queries.

use std::ffi::{c_char, c_void, CStr, CString};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::ptr;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct RsProcStats {
    pub pageins: u64,
    pub phys_footprint: u64,
    pub lifetime_max_phys_footprint: u64,
    pub resident_size: u64,
    pub wired_size: u64,
    pub diskio_bytesread: u64,
}

#[cfg(target_os = "macos")]
mod darwin {
    use libc::{c_int, c_uint, c_void};

    pub const RUSAGE_INFO_V4: c_int = 4;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct RusageInfoV4 {
        pub ri_uuid: [u8; 16],
        pub ri_user_time: u64,
        pub ri_system_time: u64,
        pub ri_pkg_idle_wkups: u64,
        pub ri_interrupt_wkups: u64,
        pub ri_pageins: u64,
        pub ri_wired_size: u64,
        pub ri_resident_size: u64,
        pub ri_phys_footprint: u64,
        pub ri_proc_start_abstime: u64,
        pub ri_proc_exit_abstime: u64,
        pub ri_child_user_time: u64,
        pub ri_child_system_time: u64,
        pub ri_child_pkg_idle_wkups: u64,
        pub ri_child_interrupt_wkups: u64,
        pub ri_child_pageins: u64,
        pub ri_child_elapsed_abstime: u64,
        pub ri_diskio_bytesread: u64,
        pub ri_diskio_byteswritten: u64,
        pub ri_cpu_time_qos_default: u64,
        pub ri_cpu_time_qos_maintenance: u64,
        pub ri_cpu_time_qos_background: u64,
        pub ri_cpu_time_qos_utility: u64,
        pub ri_cpu_time_qos_legacy: u64,
        pub ri_cpu_time_qos_user_initiated: u64,
        pub ri_cpu_time_qos_user_interactive: u64,
        pub ri_billed_system_time: u64,
        pub ri_serviced_system_time: u64,
        pub ri_logical_writes: u64,
        pub ri_lifetime_max_phys_footprint: u64,
        pub ri_instructions: u64,
        pub ri_cycles: u64,
        pub ri_billed_energy: u64,
        pub ri_serviced_energy: u64,
        pub ri_interval_max_phys_footprint: u64,
        pub ri_runnable_time: u64,
    }

    extern "C" {
        pub fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut c_void) -> c_int;
        pub fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) -> c_int;
    }

    pub const QOS_CLASS_USER_INTERACTIVE: c_uint = 0x21;
}

pub fn rs_llama_set_thread_qos() {
    #[cfg(target_os = "macos")]
    unsafe {
        darwin::pthread_set_qos_class_self_np(darwin::QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

pub fn rs_proc_stats(out: *mut RsProcStats) -> i32 {
    if out.is_null() {
        return -1;
    }
    unsafe {
        *out = RsProcStats::default();
    }
    #[cfg(target_os = "macos")]
    unsafe {
        let mut ri: darwin::RusageInfoV4 = std::mem::zeroed();
        let rc = darwin::proc_pid_rusage(
            libc::getpid(),
            darwin::RUSAGE_INFO_V4,
            (&mut ri as *mut darwin::RusageInfoV4) as *mut libc::c_void,
        );
        if rc != 0 {
            return -1;
        }
        (*out).pageins = ri.ri_pageins;
        (*out).phys_footprint = ri.ri_phys_footprint;
        (*out).lifetime_max_phys_footprint = ri.ri_lifetime_max_phys_footprint;
        (*out).resident_size = ri.ri_resident_size;
        (*out).wired_size = ri.ri_wired_size;
        (*out).diskio_bytesread = ri.ri_diskio_bytesread;
        return 0;
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm") {
            let mut it = statm.split_whitespace();
            let _ = it.next();
            if let Some(rss_pages) = it.next().and_then(|s| s.parse::<u64>().ok()) {
                let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64;
                let rss = rss_pages.saturating_mul(if ps > 0 { ps } else { 4096 });
                unsafe {
                    (*out).resident_size = rss;
                    (*out).phys_footprint = rss;
                    (*out).lifetime_max_phys_footprint = rss;
                }
            }
        }
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        unsafe {
                            let hwm = kb.saturating_mul(1024);
                            if hwm > (*out).lifetime_max_phys_footprint {
                                (*out).lifetime_max_phys_footprint = hwm;
                            }
                        }
                        break;
                    }
                }
            }
        }
        return 0;
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        -1
    }
}

pub fn rs_hw_memsize() -> u64 {
    #[cfg(target_os = "macos")]
    unsafe {
        let name = CString::new("hw.memsize").unwrap();
        let mut mem: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        if libc::sysctlbyname(
            name.as_ptr(),
            (&mut mem as *mut u64) as *mut libc::c_void,
            &mut len,
            ptr::null_mut(),
            0,
        ) == 0
        {
            return mem;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/sys/fs/cgroup/memory.max") {
            if let Ok(lim) = s.trim().parse::<u64>() {
                if lim > 0 && lim < (1u64 << 50) {
                    return lim;
                }
            }
        }
        unsafe {
            let pages = libc::sysconf(libc::_SC_PHYS_PAGES) as u64;
            let ps = libc::sysconf(libc::_SC_PAGESIZE) as u64;
            pages.saturating_mul(ps)
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        0
    }
}

pub fn rs_gpu_memory(free_bytes: *mut u64, total_bytes: *mut u64) -> i32 {
    #[cfg(target_os = "macos")]
    {
        if let Some(dev) = metal::Device::system_default() {
            let total = dev.recommended_max_working_set_size();
            let used = dev.current_allocated_size();
            let free = total.saturating_sub(used);
            unsafe {
                if !free_bytes.is_null() {
                    *free_bytes = free;
                }
                if !total_bytes.is_null() {
                    *total_bytes = total;
                }
            }
            return 0;
        }
    }
    let _ = (free_bytes, total_bytes);
    -1
}

pub fn page_size() -> u64 {
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps > 0 {
        ps as u64
    } else {
        16384
    }
}

pub fn rs_map_file_ro(path: *const c_char, out_size: *mut u64) -> *mut c_void {
    if path.is_null() {
        return ptr::null_mut();
    }
    let p_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return ptr::null_mut(),
    };
    let file = match File::open(p_str) {
        Ok(f) => f,
        Err(_) => return ptr::null_mut(),
    };
    let size = match file.metadata() {
        Ok(m) if m.len() > 0 => m.len(),
        _ => return ptr::null_mut(),
    };
    let base = unsafe {
        libc::mmap(
            ptr::null_mut(),
            size as usize,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return ptr::null_mut();
    }
    if !out_size.is_null() {
        unsafe { *out_size = size };
    }
    base
}

pub fn rs_mlock_range(base: *mut c_void, file_size: u64, off: u64, len: u64) -> i32 {
    if base.is_null() || len == 0 || off >= file_size {
        return libc::EINVAL;
    }
    let ps = page_size();
    let start = off & !(ps - 1);
    let end = off.saturating_add(len).min(file_size);
    let aligned_end = end.saturating_add(ps - 1) & !(ps - 1);
    let rc = unsafe { libc::mlock((base as *const u8).add(start as usize) as *const c_void, (aligned_end - start) as usize) };
    if rc == 0 {
        0
    } else {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(-1)
    }
}

pub fn rs_unmap_file(base: *mut c_void, size: u64, unlock: i32) {
    if base.is_null() || size == 0 {
        return;
    }
    unsafe {
        if unlock != 0 {
            libc::munlock(base, size as usize);
        }
        libc::munmap(base, size as usize);
    }
}

#[cfg(target_os = "macos")]
type MincoreVecT = libc::c_char;
#[cfg(not(target_os = "macos"))]
type MincoreVecT = libc::c_uchar;

pub fn rs_file_resident_pages(path: *const c_char, out_resident: *mut u64, out_total: *mut u64) -> i32 {
    let mut size: u64 = 0;
    let base = rs_map_file_ro(path, &mut size);
    if base.is_null() {
        return -1;
    }
    let ps = page_size();
    let sample_window: u64 = 1u64 << 20;
    let sample_stride: u64 = if size > (1u64 << 30) { 64u64 << 20 } else { 0 };
    let vec_pages = if sample_stride > 0 {
        (sample_window + ps - 1) / ps
    } else {
        (size + ps - 1) / ps
    };
    let mut vec = vec![0 as MincoreVecT; vec_pages.max(1) as usize];
    let mut rc = 0i32;
    let mut res = 0u64;
    let mut total = 0u64;
    let step = if sample_stride > 0 { sample_stride } else { size };
    let mut off = 0u64;
    while off < size {
        let len = if sample_stride > 0 {
            sample_window.min(size - off)
        } else {
            size
        };
        let n_pages = (len + ps - 1) / ps;
        let mrc = unsafe {
            libc::mincore(
                (base as *mut u8).add(off as usize) as *mut c_void,
                len as usize,
                vec.as_mut_ptr(),
            )
        };
        if mrc != 0 {
            rc = -1;
            break;
        }
        for &b in &vec[..n_pages as usize] {
            if (b as u8 & 1) != 0 {
                res += 1;
            }
        }
        total += n_pages;
        off += step;
    }
    if rc == 0 {
        unsafe {
            if !out_resident.is_null() {
                *out_resident = res;
            }
            if !out_total.is_null() {
                *out_total = total;
            }
        }
    }
    rs_unmap_file(base, size, 0);
    rc
}

pub fn rs_file_resident_map(path: *const c_char, out: *mut u8, cap: i64, out_page_size: *mut u64) -> i64 {
    let mut size: u64 = 0;
    let base = rs_map_file_ro(path, &mut size);
    if base.is_null() {
        return -1;
    }
    let ps = page_size();
    let n_pages = (size + ps - 1) / ps;
    if !out_page_size.is_null() {
        unsafe { *out_page_size = ps };
    }
    let mut vec = vec![0 as MincoreVecT; n_pages.max(1) as usize];
    let rc = if size > 0 {
        let mrc = unsafe { libc::mincore(base, size as usize, vec.as_mut_ptr()) };
        if mrc != 0 {
            -1i64
        } else {
            let n = if cap > 0 { (cap as u64).min(n_pages) } else { 0 };
            if !out.is_null() && n > 0 {
                for i in 0..n as usize {
                    unsafe { *out.add(i) = (vec[i] as u8) & 1 };
                }
            }
            n_pages as i64
        }
    } else {
        0i64
    };
    rs_unmap_file(base, size, 0);
    rc
}
