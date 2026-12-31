#![allow(dead_code)]
//! Pure-Rust inference backend replacing `c_shim.c` and all `libllama` / `libggml` FFI calls.
//! Provides exact drop-in Rust functions matching the signatures formerly declared in `extern "C"`.

pub mod gguf;
pub mod lora;
#[cfg(target_os = "macos")]
pub mod metal_kernels;
pub mod model_arch;
pub mod os_sys;
pub mod quant;
pub mod sampler;
pub mod tokenizer;

use gguf::GgufFile;
use lora::{CvecState, LoraAdapter};
use model_arch::{InferenceBatch, LoadedWeights, PureContext};
pub use os_sys::{
    rs_file_resident_map, rs_file_resident_pages, rs_gpu_memory, rs_hw_memsize,
    rs_llama_set_thread_qos, rs_map_file_ro, rs_mlock_range, rs_proc_stats, rs_unmap_file,
    RsProcStats,
};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::{Arc, Mutex, OnceLock};

struct ModelWrap {
    inner: Arc<LoadedWeights>,
    chat_tmpl_c: Option<CString>,
    vocab_c: Vec<CString>,
}

static USE_GPU_GLOBAL: OnceLock<Mutex<bool>> = OnceLock::new();

pub fn rs_llama_init_backend(_quiet: i32, _metal_residency: i32, _residency_keep_alive_s: i32) {
    rs_llama_set_thread_qos();
    let _ = USE_GPU_GLOBAL.get_or_init(|| Mutex::new(true));
}

pub fn rs_llama_load_model_ex(
    path: *const c_char,
    n_gpu_layers: i32,
    _use_mmap: i32,
    _use_mlock: i32,
    _use_direct_io: i32,
    _use_extra_bufts: i32,
    _overrides_spec: *const c_char,
) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p_str = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let use_gpu = n_gpu_layers != 0;
    match LoadedWeights::load(p_str, use_gpu) {
        Ok(w) => {
            let chat_tmpl_c = w
                .tokenizer
                .chat_template
                .as_deref()
                .and_then(|s| CString::new(s).ok());
            let vocab_c: Vec<CString> = w
                .tokenizer
                .tokens
                .iter()
                .map(|t| CString::new(t.as_str()).unwrap_or_else(|_| CString::new("").unwrap()))
                .collect();
            Box::into_raw(Box::new(ModelWrap {
                inner: Arc::new(w),
                chat_tmpl_c,
                vocab_c,
            })) as *mut c_void
        }
        Err(e) => {
            eprintln!("[pure-rust] Failed to load model {}: {}", p_str, e);
            std::ptr::null_mut()
        }
    }
}

pub fn rs_llama_free_model(model: *mut c_void) {
    if !model.is_null() {
        unsafe {
            drop(Box::from_raw(model as *mut ModelWrap));
        }
    }
}

pub fn rs_llama_model_n_swa(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.inner.hp.sliding_window as i32
}

pub fn rs_llama_model_n_embd(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.inner.hp.n_embd as i32
}

pub fn rs_llama_model_n_layer(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.inner.hp.n_layer as i32
}

pub fn llama_model_is_recurrent(_model: *const c_void) -> bool {
    false
}

pub fn llama_model_is_hybrid(_model: *const c_void) -> bool {
    false
}

pub fn rs_llama_chat_template(model: *const c_void) -> *const c_char {
    if model.is_null() {
        return std::ptr::null();
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.chat_tmpl_c
        .as_ref()
        .map(|s| s.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[allow(clippy::too_many_arguments)]
pub fn rs_llama_create_context(
    model: *mut c_void,
    n_ctx: u32,
    n_batch: u32,
    _n_ubatch: u32,
    n_seq_max: u32,
    _n_threads: i32,
    _n_threads_batch: i32,
    _flash_attn: i32,
    _kv_q8: i32,
    _swa_full: i32,
    _n_outputs_max: u32,
    _moe_capture: i32,
) -> *mut c_void {
    if model.is_null() {
        return std::ptr::null_mut();
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    match PureContext::new(
        Arc::clone(&m.inner),
        n_ctx as usize,
        n_batch as usize,
        n_seq_max as usize,
    ) {
        Ok(ctx) => Box::into_raw(Box::new(ctx)) as *mut c_void,
        Err(e) => {
            eprintln!("[pure-rust] Failed to create context: {}", e);
            std::ptr::null_mut()
        }
    }
}

pub fn rs_llama_free_context(ctx: *mut c_void) {
    if !ctx.is_null() {
        unsafe {
            drop(Box::from_raw(ctx as *mut PureContext));
        }
    }
}

pub fn rs_llama_seq_rm_type(_ctx: *mut c_void) -> i32 {
    // Full partial-removal support for all architectures implemented here (transformer + SWA).
    1
}

pub fn rs_llama_batch_create(n_tokens_max: i32) -> *mut c_void {
    Box::into_raw(Box::new(InferenceBatch::new(n_tokens_max.max(1) as usize))) as *mut c_void
}

pub fn rs_llama_batch_destroy(batch: *mut c_void) {
    if !batch.is_null() {
        unsafe {
            drop(Box::from_raw(batch as *mut InferenceBatch));
        }
    }
}

pub fn rs_batch_clear(batch: *mut c_void) {
    if !batch.is_null() {
        unsafe { (*(batch as *mut InferenceBatch)).clear() };
    }
}

pub fn rs_batch_add(batch: *mut c_void, token: i32, pos: i32, seq_id: i32, logits: i32) {
    if !batch.is_null() {
        unsafe { (*(batch as *mut InferenceBatch)).add(token, pos, seq_id, logits != 0) };
    }
}

pub fn rs_batch_decode(ctx: *mut c_void, batch: *mut c_void) -> i32 {
    if ctx.is_null() || batch.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    let b = unsafe { &*(batch as *const InferenceBatch) };
    match c.decode(b) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("[pure-rust] decode error: {}", e);
            -1
        }
    }
}

pub fn rs_llama_sync(_ctx: *mut c_void) {
    // `decode` already waits for GPU completion before returning.
}

pub fn rs_llama_kv_seq_rm(ctx: *mut c_void, seq_id: i32, p0: i32, p1: i32) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    if c.kv_seq_rm(seq_id, p0, p1) {
        1
    } else {
        0
    }
}

pub fn rs_llama_kv_pos_min(ctx: *mut c_void, seq_id: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe { (*(ctx as *const PureContext)).kv_pos_min(seq_id) }
}

pub fn rs_llama_kv_pos_max(ctx: *mut c_void, seq_id: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    unsafe { (*(ctx as *const PureContext)).kv_pos_max(seq_id) }
}

pub fn llama_state_seq_get_size_ext(ctx: *mut c_void, seq_id: i32, flags: u32) -> usize {
    if ctx.is_null() {
        return 0;
    }
    unsafe { (*(ctx as *const PureContext)).state_seq_get_size(seq_id, flags) }
}

pub fn llama_state_seq_get_data_ext(
    ctx: *mut c_void,
    dst: *mut u8,
    size: usize,
    seq_id: i32,
    flags: u32,
) -> usize {
    if ctx.is_null() || dst.is_null() || size == 0 {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    let slice = unsafe { std::slice::from_raw_parts_mut(dst, size) };
    c.state_seq_get_data(slice, seq_id, flags)
}

pub fn llama_state_seq_set_data_ext(
    ctx: *mut c_void,
    src: *const u8,
    size: usize,
    dest_seq_id: i32,
    flags: u32,
) -> usize {
    if ctx.is_null() || src.is_null() || size == 0 {
        return 0;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    let slice = unsafe { std::slice::from_raw_parts(src, size) };
    c.state_seq_set_data(slice, dest_seq_id, flags)
}

pub fn rs_llama_tokenize(
    model: *const c_void,
    text: *const c_char,
    text_len: i32,
    out_tokens: *mut i32,
    max_tokens: i32,
    add_special: i32,
    parse_special: i32,
) -> i32 {
    if model.is_null() || text.is_null() || text_len < 0 {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    let bytes = unsafe { std::slice::from_raw_parts(text as *const u8, text_len as usize) };
    let s = String::from_utf8_lossy(bytes);
    let toks = m
        .inner
        .tokenizer
        .tokenize(&s, add_special != 0, parse_special != 0);
    if toks.len() > max_tokens.max(0) as usize || out_tokens.is_null() {
        return -(toks.len() as i32);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(toks.as_ptr(), out_tokens, toks.len());
    }
    toks.len() as i32
}

pub fn rs_llama_token_to_piece(
    model: *const c_void,
    token: i32,
    buf: *mut c_char,
    buf_len: i32,
    special: i32,
) -> i32 {
    if model.is_null() || buf.is_null() || buf_len <= 0 {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    let piece = m.inner.tokenizer.token_to_piece_bytes(token, special != 0);
    if piece.len() > buf_len as usize {
        return -(piece.len() as i32);
    }
    unsafe {
        std::ptr::copy_nonoverlapping(piece.as_ptr(), buf as *mut u8, piece.len());
    }
    piece.len() as i32
}

pub fn rs_llama_is_eog(model: *const c_void, token: i32) -> i32 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    if m.inner.tokenizer.is_eog(token) {
        1
    } else {
        0
    }
}

pub fn rs_llama_vocab_size(model: *const c_void) -> i32 {
    if model.is_null() {
        return 0;
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.inner.tokenizer.vocab_size() as i32
}

pub fn rs_llama_vocab_get_text(model: *const c_void, token: i32) -> *const c_char {
    if model.is_null() || token < 0 {
        return std::ptr::null();
    }
    let m = unsafe { &*(model as *const ModelWrap) };
    m.vocab_c
        .get(token as usize)
        .map(|s| s.as_ptr())
        .unwrap_or(std::ptr::null())
}

#[allow(clippy::too_many_arguments)]
pub fn rs_llama_sample_fast(
    ctx: *mut c_void,
    _model: *const c_void,
    temp: f32,
    penalty_freq: f32,
    penalty_present: f32,
    recent_tokens: *const i32,
    n_recent: i32,
    seed: u32,
    top_k_logprobs: i32,
    out_top_ids: *mut i32,
    out_top_logprobs: *mut f32,
    out_sampled_logprob: *mut f32,
    logits_idx: i32,
    out_full_entropy: *mut f32,
) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    let logits = match c.logits_at(logits_idx) {
        Some(l) => l,
        None => return 0,
    };
    let recent = if !recent_tokens.is_null() && n_recent > 0 {
        unsafe { std::slice::from_raw_parts(recent_tokens, n_recent as usize) }
    } else {
        &[]
    };
    let k = top_k_logprobs.max(0) as usize;
    let out_ids = if !out_top_ids.is_null() && k > 0 {
        Some(unsafe { std::slice::from_raw_parts_mut(out_top_ids, k) })
    } else {
        None
    };
    let out_lps = if !out_top_logprobs.is_null() && k > 0 {
        Some(unsafe { std::slice::from_raw_parts_mut(out_top_logprobs, k) })
    } else {
        None
    };
    let out_slp = if !out_sampled_logprob.is_null() {
        Some(unsafe { &mut *out_sampled_logprob })
    } else {
        None
    };
    let out_h = if !out_full_entropy.is_null() {
        Some(unsafe { &mut *out_full_entropy })
    } else {
        None
    };
    sampler::sample_fast(
        logits,
        temp,
        penalty_freq,
        penalty_present,
        recent,
        seed,
        k,
        out_ids,
        out_lps,
        out_slp,
        out_h,
    )
}

pub fn rs_llama_get_logits(
    ctx: *mut c_void,
    _model: *const c_void,
    idx: i32,
    out: *mut f32,
    cap: i32,
) -> i32 {
    if ctx.is_null() || out.is_null() || cap <= 0 {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    let logits = match c.logits_at(idx) {
        Some(l) => l,
        None => return 0,
    };
    if (cap as usize) < logits.len() {
        return 0;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(logits.as_ptr(), out, logits.len());
    }
    logits.len() as i32
}

// --- v9 MoE routing capture ---
pub fn rs_llama_moe_configure(ctx: *mut c_void, mode: i32, keep: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.moe.mode = if mode >= 2 { 2 } else { 1 };
    c.moe.keep = keep.clamp(1, 32) as usize;
    0
}

pub fn rs_llama_moe_set(ctx: *mut c_void, enabled: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.moe.enabled = enabled != 0;
    0
}

pub fn rs_llama_moe_begin(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.moe.data.clear();
}

pub fn rs_llama_moe_info(
    ctx: *mut c_void,
    layers: *mut i32,
    layers_cap: i32,
    n_expert: *mut i32,
    n_used: *mut i32,
    keep: *mut i32,
) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    let mut count = 0i32;
    for (il, &is_m) in c.moe.is_moe.iter().enumerate() {
        if is_m {
            if !layers.is_null() && count < layers_cap {
                unsafe { *layers.add(count as usize) = il as i32 };
            }
            count += 1;
        }
    }
    unsafe {
        if !n_expert.is_null() {
            *n_expert = c.moe.n_expert as i32;
        }
        if !n_used.is_null() {
            *n_used = c.moe.n_used as i32;
        }
        if !keep.is_null() {
            *keep = c.moe.keep as i32;
        }
    }
    count
}

pub fn rs_llama_moe_token(
    ctx: *mut c_void,
    tok_idx: i32,
    layers_cap: i32,
    out_ids: *mut i32,
    out_p: *mut f32,
    out_h: *mut f32,
    out_sel: *mut i32,
) -> i32 {
    if ctx.is_null() || tok_idx < 0 {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    let keep = c.moe.keep;
    let mut n = 0i32;
    for (il, &is_m) in c.moe.is_moe.iter().enumerate() {
        if !is_m || n >= layers_cap {
            continue;
        }
        if let Some((ids, ps, sel, h)) = c.moe.data.get(&(il, tok_idx as usize)) {
            let base = (n as usize) * keep;
            unsafe {
                std::ptr::copy_nonoverlapping(ids.as_ptr(), out_ids.add(base), keep.min(ids.len()));
                std::ptr::copy_nonoverlapping(ps.as_ptr(), out_p.add(base), keep.min(ps.len()));
                std::ptr::copy_nonoverlapping(sel.as_ptr(), out_sel.add(base), keep.min(sel.len()));
                *out_h.add(n as usize) = *h;
            }
            n += 1;
        }
    }
    n
}

// --- v10 LoRA, Cvec & Activations ---
pub fn rs_llama_lora_load(_model: *mut c_void, path: *const c_char) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    match LoraAdapter::load_gguf(p) {
        Ok(ad) => Box::into_raw(Box::new(Arc::new(ad))) as *mut c_void,
        Err(e) => {
            eprintln!("[pure-rust] Failed to load LoRA {}: {}", p, e);
            std::ptr::null_mut()
        }
    }
}

pub fn rs_llama_lora_free(adapter: *mut c_void) {
    if !adapter.is_null() {
        unsafe {
            drop(Box::from_raw(adapter as *mut Arc<LoraAdapter>));
        }
    }
}

pub fn rs_llama_set_loras(
    ctx: *mut c_void,
    adapters: *mut *mut c_void,
    scales: *mut f32,
    n: i32,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.active_loras.clear();
    if n > 0 && !adapters.is_null() {
        for i in 0..n as usize {
            let p = unsafe { *adapters.add(i) };
            let s = if !scales.is_null() {
                unsafe { *scales.add(i) }
            } else {
                1.0
            };
            if !p.is_null() {
                let ad = unsafe { &*(p as *const Arc<LoraAdapter>) };
                c.active_loras.push((Arc::clone(ad), s));
            }
        }
    }
    0
}

pub fn rs_llama_set_cvec(
    ctx: *mut c_void,
    data: *const f32,
    len: i64,
    n_embd: i32,
    il_start: i32,
    il_end: i32,
) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    if data.is_null() || len <= 0 || n_embd <= 0 {
        c.cvec = None;
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len as usize) };
    c.cvec = Some(CvecState {
        n_embd: n_embd as usize,
        data: slice.to_vec(),
        il_start,
        il_end,
    });
    0
}

pub fn rs_llama_act_configure(ctx: *mut c_void, layers: *const i32, n: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.act.layers.clear();
    if n > 0 && !layers.is_null() {
        let s = unsafe { std::slice::from_raw_parts(layers, n as usize) };
        c.act.layers.extend_from_slice(s);
    }
    0
}

pub fn rs_llama_act_set(ctx: *mut c_void, enabled: i32) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.act.enabled = enabled != 0;
    0
}

pub fn rs_llama_act_begin(ctx: *mut c_void, want: *const i32, n_want: i32) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    let c = unsafe { &mut *(ctx as *mut PureContext) };
    c.act.want_toks.clear();
    c.act.data.clear();
    if n_want > 0 && !want.is_null() {
        let s = unsafe { std::slice::from_raw_parts(want, n_want as usize) };
        c.act.want_toks.extend_from_slice(s);
    }
    c.act.want_toks.len() as i32
}

pub fn rs_llama_act_get(
    ctx: *mut c_void,
    layer: i32,
    tok_idx: i32,
    out: *mut f32,
    cap: i32,
) -> i32 {
    if ctx.is_null() || out.is_null() || cap <= 0 {
        return 0;
    }
    let c = unsafe { &*(ctx as *const PureContext) };
    match c.act.data.get(&(layer, tok_idx)) {
        Some(v) if (cap as usize) >= v.len() => {
            unsafe {
                std::ptr::copy_nonoverlapping(v.as_ptr(), out, v.len());
            }
            v.len() as i32
        }
        _ => 0,
    }
}

// --- U-Space GGUF direct reader API ---
pub fn rs_gguf_open(path: *const c_char) -> *mut c_void {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p = match unsafe { CStr::from_ptr(path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    match GgufFile::open(p) {
        Ok(g) => Box::into_raw(Box::new(g)) as *mut c_void,
        Err(_) => std::ptr::null_mut(),
    }
}

pub fn rs_gguf_close(r: *mut c_void) {
    if !r.is_null() {
        unsafe {
            drop(Box::from_raw(r as *mut GgufFile));
        }
    }
}

pub fn rs_gguf_tensor_info(
    r: *mut c_void,
    name: *const c_char,
    out_type: *mut i32,
    out_ne0: *mut i64,
    out_ne1: *mut i64,
) -> i32 {
    if r.is_null() || name.is_null() {
        return -1;
    }
    let g = unsafe { &*(r as *const GgufFile) };
    let nm = match unsafe { CStr::from_ptr(name) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match g.tensor(nm) {
        Some(info) => {
            unsafe {
                if !out_type.is_null() {
                    *out_type = info.ty as i32;
                }
                if !out_ne0.is_null() {
                    *out_ne0 = info.ne[0] as i64;
                }
                if !out_ne1.is_null() {
                    *out_ne1 = info.ne[1] as i64;
                }
            }
            0
        }
        None => -1,
    }
}

pub fn rs_gguf_rows_to_float(
    r: *mut c_void,
    name: *const c_char,
    ids: *const i32,
    n: i32,
    out: *mut f32,
) -> i32 {
    if r.is_null() || name.is_null() || ids.is_null() || out.is_null() || n < 0 {
        return -1;
    }
    let g = unsafe { &*(r as *const GgufFile) };
    let nm = match unsafe { CStr::from_ptr(name) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    let ne0 = match g.tensor(nm) {
        Some(info) => info.ne[0] as usize,
        None => return -1,
    };
    let id_slice = unsafe { std::slice::from_raw_parts(ids, n as usize) };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, (n as usize) * ne0) };
    if g.rows_to_float(nm, id_slice, out_slice).is_ok() {
        0
    } else {
        -1
    }
}

pub fn rs_gguf_project_rows4(
    r: *mut c_void,
    name: *const c_char,
    u: *const f32,
    gamma: *const f32,
    out: *mut f32,
    n_threads: i32,
) -> i32 {
    if r.is_null() || name.is_null() || u.is_null() || out.is_null() {
        return -1;
    }
    let g = unsafe { &*(r as *const GgufFile) };
    let nm = match unsafe { CStr::from_ptr(name) }.to_str() {
        Ok(s) => s,
        Err(_) => return -1,
    };
    let info = match g.tensor(nm) {
        Some(i) => i,
        None => return -1,
    };
    let ne0 = info.ne[0] as usize;
    let ne1 = info.ne[1] as usize;
    let u_slice = unsafe { std::slice::from_raw_parts(u, ne0 * 4) };
    let g_slice = if !gamma.is_null() {
        Some(unsafe { std::slice::from_raw_parts(gamma, ne0) })
    } else {
        None
    };
    let out_slice = unsafe { std::slice::from_raw_parts_mut(out, ne1 * 4) };
    if g.project_rows4(nm, u_slice, g_slice, out_slice, n_threads.max(1) as usize)
        .is_ok()
    {
        0
    } else {
        -1
    }
}
