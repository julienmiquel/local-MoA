use std::collections::HashMap;
use std::env;
use std::ffi::{CStr, CString, c_char, c_void};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod engine;
mod trace;
mod uspace;
mod uspace_terms;
use engine::{parse_spec_type, EngineCfg, EngineStats, Job, JobEvent, JobKind, MemBudget, PromptCache, SpecParams, SpecType};
use trace::TraceMode;

/// Interface de visualisation embarquée (`GET /viz`) : temps réel, relecture pas à pas, fourche.
const VIZ_HTML: &str = include_str!("viz.html");
/// Documentation en ligne de l'interface et des concepts (`GET /viz/doc`).
const VIZ_DOC_HTML: &str = include_str!("viz_doc.html");

extern "C" {
    fn rs_llama_set_thread_qos();
    fn rs_llama_init_backend(quiet: i32, metal_residency: i32, residency_keep_alive_s: i32);
    fn rs_llama_free_model(model: *mut c_void);
    fn rs_llama_create_context(
        model: *mut c_void,
        n_ctx: u32,
        n_batch: u32,
        n_ubatch: u32,
        n_seq_max: u32,
        n_threads: i32,
        n_threads_batch: i32,
        flash_attn: i32,
        kv_q8: i32,
        swa_full: i32,
        n_outputs_max: u32,
        moe_capture: i32,
    ) -> *mut c_void;
    // v9 : routage MoE (capture par cb_eval) et carte de résidence des pages
    fn rs_llama_moe_configure(ctx: *mut c_void, mode: i32, keep: i32) -> i32;
    fn rs_llama_moe_set(ctx: *mut c_void, enabled: i32) -> i32;
    fn rs_llama_moe_begin(ctx: *mut c_void);
    fn rs_llama_moe_info(ctx: *mut c_void, layers: *mut i32, layers_cap: i32, n_expert: *mut i32, n_used: *mut i32, keep: *mut i32) -> i32;
    fn rs_llama_moe_token(ctx: *mut c_void, tok_idx: i32, layers_cap: i32, out_ids: *mut i32, out_p: *mut f32, out_h: *mut f32, out_sel: *mut i32) -> i32;
    fn rs_file_resident_map(path: *const c_char, out: *mut u8, cap: i64, out_page_size: *mut u64) -> i64;
    fn rs_llama_seq_rm_type(ctx: *mut c_void) -> i32;
    fn llama_model_is_recurrent(model: *const c_void) -> bool;
    fn llama_model_is_hybrid(model: *const c_void) -> bool;
    fn rs_llama_free_context(ctx: *mut c_void);
    fn rs_llama_batch_create(n_tokens_max: i32) -> *mut c_void;
    fn rs_llama_batch_destroy(batch: *mut c_void);
    fn rs_llama_kv_seq_rm(ctx: *mut c_void, seq_id: i32, p0: i32, p1: i32) -> i32;
    fn rs_llama_kv_pos_min(ctx: *mut c_void, seq_id: i32) -> i32;
    fn rs_llama_kv_pos_max(ctx: *mut c_void, seq_id: i32) -> i32;
    fn rs_llama_tokenize(
        model: *const c_void,
        text: *const c_char,
        text_len: i32,
        out_tokens: *mut i32,
        max_tokens: i32,
        add_special: i32,
        parse_special: i32,
    ) -> i32;
    fn rs_llama_token_to_piece(
        model: *const c_void,
        token: i32,
        buf: *mut c_char,
        buf_len: i32,
        special: i32,
    ) -> i32;
    fn rs_llama_is_eog(model: *const c_void, token: i32) -> i32;
    fn rs_llama_vocab_size(model: *const c_void) -> i32;
    fn rs_llama_chat_template(model: *const c_void) -> *const c_char;
    fn rs_llama_sample_fast(
        ctx: *mut c_void,
        model: *const c_void,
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
    ) -> i32;
    fn rs_llama_load_model_ex(
        path: *const c_char,
        n_gpu_layers: i32,
        use_mmap: i32,
        use_mlock: i32,
        use_direct_io: i32,
        use_extra_bufts: i32,
        overrides_spec: *const c_char,
    ) -> *mut c_void;
    fn rs_llama_model_n_swa(model: *const c_void) -> i32;
    fn rs_proc_stats(out: *mut RsProcStats) -> i32;
    fn rs_hw_memsize() -> u64;
    fn rs_gpu_memory(free_bytes: *mut u64, total_bytes: *mut u64) -> i32;
    fn rs_map_file_ro(path: *const c_char, out_size: *mut u64) -> *mut c_void;
    fn rs_mlock_range(base: *mut c_void, file_size: u64, off: u64, len: u64) -> i32;
    fn rs_unmap_file(base: *mut c_void, size: u64, unlock: i32);
    fn rs_file_resident_pages(path: *const c_char, out_resident: *mut u64, out_total: *mut u64) -> i32;
}

// ============================================================================
// Phase 0 — télémétrie mémoire du processus (proc_pid_rusage) et cache de pages
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct RsProcStats {
    pageins: u64,
    phys_footprint: u64,
    lifetime_max_phys_footprint: u64,
    resident_size: u64,
    wired_size: u64,
    diskio_bytesread: u64,
}

const MIB: f64 = 1024.0 * 1024.0;

fn proc_stats() -> RsProcStats {
    let mut s = RsProcStats::default();
    unsafe {
        rs_proc_stats(&mut s);
    }
    s
}

/// Fraction des pages d'un fichier présentes dans le cache de pages unifié (mincore).
fn file_resident_fraction(path: &Path) -> Option<f64> {
    let c_path = CString::new(path.to_string_lossy().as_bytes()).ok()?;
    let mut res = 0u64;
    let mut total = 0u64;
    let rc = unsafe { rs_file_resident_pages(c_path.as_ptr(), &mut res, &mut total) };
    if rc != 0 || total == 0 {
        return None;
    }
    Some(res as f64 / total as f64)
}

/// Projection privée d'un GGUF dont les plages « chaudes » (tenseurs non-experts) sont verrouillées en RAM.
/// MAP_SHARED sur le même fichier => mêmes pages physiques que le mmap de libllama : le mlock les épingle
/// aussi pour libllama, sans copie ni allocation anonyme.
struct HotLock {
    base: *mut c_void,
    size: u64,
    locked_bytes: u64,
    ranges: usize,
}

unsafe impl Send for HotLock {}

impl Drop for HotLock {
    fn drop(&mut self) {
        unsafe { rs_unmap_file(self.base, self.size, 1) };
    }
}

// ----------------------------------------------------------------------------
// Lecteur minimal d'en-tête GGUF (v2/v3) : noms et offsets des tenseurs
// ----------------------------------------------------------------------------

struct GgufTensorSpan {
    name: String,
    offset: u64,
    size: u64,
}

fn gguf_read_u32(r: &mut impl Read) -> std::io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn gguf_read_u64(r: &mut impl Read) -> std::io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn gguf_read_string(r: &mut impl Read) -> std::io::Result<String> {
    let n = gguf_read_u64(r)? as usize;
    if n > (1 << 24) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "GGUF string too long"));
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8_lossy(&b).into_owned())
}

fn gguf_skip(r: &mut impl Read, n: u64) -> std::io::Result<()> {
    let copied = std::io::copy(&mut r.take(n), &mut std::io::sink())?;
    if copied != n {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "GGUF truncated"));
    }
    Ok(())
}

/// Lit (ou saute) une valeur GGUF ; retourne sa valeur entière si c'est un entier (pour general.alignment).
fn gguf_read_value(r: &mut impl Read, vtype: u32) -> std::io::Result<Option<u64>> {
    match vtype {
        0 | 1 | 7 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(b[0] as u64))
        }
        2 | 3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        4 | 5 => Ok(Some(gguf_read_u32(r)? as u64)),
        6 => {
            gguf_skip(r, 4)?;
            Ok(None)
        }
        10 | 11 => Ok(Some(gguf_read_u64(r)?)),
        12 => {
            gguf_skip(r, 8)?;
            Ok(None)
        }
        8 => {
            let n = gguf_read_u64(r)?;
            gguf_skip(r, n)?;
            Ok(None)
        }
        9 => {
            let etype = gguf_read_u32(r)?;
            let count = gguf_read_u64(r)?;
            let fixed = match etype {
                0 | 1 | 7 => Some(1u64),
                2 | 3 => Some(2),
                4 | 5 | 6 => Some(4),
                10 | 11 | 12 => Some(8),
                _ => None,
            };
            if let Some(sz) = fixed {
                gguf_skip(r, sz * count)?;
            } else {
                for _ in 0..count {
                    gguf_read_value(r, etype)?;
                }
            }
            Ok(None)
        }
        _ => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, format!("GGUF value type {}", vtype))),
    }
}

/// v9 : résultat du scan d'un GGUF — plages des tenseurs et métadonnées MoE.
struct GgufScan {
    spans: Vec<GgufTensorSpan>,
    expert_count: u32,
    expert_used_count: u32,
    block_count: u32,
}

/// Retourne les tenseurs triés par offset absolu, avec une taille déduite de l'offset suivant.
fn gguf_tensor_spans(path: &Path) -> std::io::Result<Vec<GgufTensorSpan>> {
    gguf_scan(path).map(|s| s.spans)
}

/// Lit l'en-tête GGUF : tenseurs (triés, tailles déduites) et clés entières `*.expert_count`,
/// `*.expert_used_count`, `*.block_count` (0 si absentes).
fn gguf_scan(path: &Path) -> std::io::Result<GgufScan> {
    let f = fs::File::open(path)?;
    let file_size = f.metadata()?.len();
    let mut r = BufReader::with_capacity(1 << 20, f);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not a GGUF file"));
    }
    let version = gguf_read_u32(&mut r)?;
    if version < 2 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "GGUF v1 unsupported"));
    }
    let n_tensors = gguf_read_u64(&mut r)?;
    let n_kv = gguf_read_u64(&mut r)?;
    let mut pos: u64 = 4 + 4 + 8 + 8;
    let mut alignment: u64 = 32;
    let (mut expert_count, mut expert_used_count, mut block_count) = (0u32, 0u32, 0u32);
    {
        let mut counted = CountingReader { inner: &mut r, n: 0 };
        for _ in 0..n_kv {
            let key = gguf_read_string(&mut counted)?;
            let vtype = gguf_read_u32(&mut counted)?;
            let v = gguf_read_value(&mut counted, vtype)?;
            if let Some(v) = v {
                if key == "general.alignment" && v > 0 {
                    alignment = v;
                } else if key.ends_with(".expert_count") {
                    expert_count = v as u32;
                } else if key.ends_with(".expert_used_count") {
                    expert_used_count = v as u32;
                } else if key.ends_with(".block_count") {
                    block_count = v as u32;
                }
            }
        }
        let mut infos: Vec<(String, u64)> = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = gguf_read_string(&mut counted)?;
            let n_dims = gguf_read_u32(&mut counted)?;
            gguf_skip(&mut counted, 8 * n_dims as u64)?;
            let _ttype = gguf_read_u32(&mut counted)?;
            let off = gguf_read_u64(&mut counted)?;
            infos.push((name, off));
        }
        pos += counted.n;
        let data_start = pos.div_ceil(alignment) * alignment;
        infos.sort_by_key(|(_, o)| *o);
        let mut spans = Vec::with_capacity(infos.len());
        for i in 0..infos.len() {
            let start = data_start + infos[i].1;
            let end = if i + 1 < infos.len() { data_start + infos[i + 1].1 } else { file_size };
            spans.push(GgufTensorSpan {
                name: infos[i].0.clone(),
                offset: start,
                size: end.saturating_sub(start),
            });
        }
        Ok(GgufScan { spans, expert_count, expert_used_count, block_count })
    }
}

/// Couche `N` d'un nom de tenseur `blk.N.…`.
fn tensor_layer(name: &str) -> Option<u32> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// v9 : description MoE d'un modèle (depuis le GGUF) : couches à experts, nombre d'experts, experts actifs,
/// sélection biaisée (`exp_probs_b`, DeepSeek-V3 et dérivés : ids exacts à lire dans `ffn_moe_topk`).
#[derive(Clone, Debug)]
struct MoeInfo {
    n_expert: u32,
    n_used: u32,
    n_layer: u32,
    layers: Vec<u32>,
    biased_selection: bool,
}

fn moe_info_from_scan(scan: &GgufScan) -> Option<MoeInfo> {
    let mut layers: Vec<u32> = scan
        .spans
        .iter()
        .filter(|s| is_routed_expert_tensor(&s.name))
        .filter_map(|s| tensor_layer(&s.name))
        .collect();
    layers.sort_unstable();
    layers.dedup();
    if layers.is_empty() || scan.expert_count == 0 {
        return None;
    }
    Some(MoeInfo {
        n_expert: scan.expert_count,
        n_used: scan.expert_used_count,
        n_layer: scan.block_count.max(*layers.last().unwrap_or(&0) + 1),
        layers,
        biased_selection: scan.spans.iter().any(|s| s.name.contains("exp_probs_b")),
    })
}

impl MoeInfo {
    fn json(&self) -> String {
        format!(
            "{{\"n_expert\":{},\"n_used\":{},\"n_layer\":{},\"n_layers_moe\":{},\"layers\":[{}],\"biased_selection\":{}}}",
            self.n_expert,
            self.n_used,
            self.n_layer,
            self.layers.len(),
            self.layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(","),
            self.biased_selection
        )
    }
}

/// v9 : résidence en RAM (cache de pages unifié) de chaque expert d'un GGUF MoE : pour chaque couche, la fraction
/// des pages de la tranche de chaque expert (sur l'ensemble des tenseurs `*_exps`) présentes en mémoire ; plus
/// la résidence des tenseurs non-experts (chemin chaud) et du fichier entier. `None` si le modèle n'est pas MoE.
fn expert_residency_json(model_id: &str, path: &Path) -> Result<String, String> {
    let scan = gguf_scan(path).map_err(|e| format!("GGUF parse: {}", e))?;
    let moe = moe_info_from_scan(&scan).ok_or_else(|| format!("'{}' is not a MoE model (no *_exps tensors)", model_id))?;
    let file_size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let c_path = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    let mut page_size = 0u64;
    let n_pages_guess = (file_size / 4096 + 1) as usize;
    let mut map = vec![0u8; n_pages_guess];
    let t0 = Instant::now();
    let n_pages = unsafe { rs_file_resident_map(c_path.as_ptr(), map.as_mut_ptr(), map.len() as i64, &mut page_size) };
    if n_pages < 0 || page_size == 0 {
        return Err("mincore failed".to_string());
    }
    let n_pages = (n_pages as usize).min(map.len());
    map.truncate(n_pages);
    let ps = page_size;
    let resident_in = |off: u64, len: u64| -> (u64, u64) {
        if len == 0 {
            return (0, 0);
        }
        let p0 = (off / ps) as usize;
        let p1 = ((off + len - 1) / ps) as usize;
        let p1 = p1.min(n_pages.saturating_sub(1));
        if p0 > p1 {
            return (0, 0);
        }
        let res = map[p0..=p1].iter().map(|b| *b as u64).sum::<u64>();
        (res, (p1 - p0 + 1) as u64)
    };
    let e = moe.n_expert as u64;
    // [couche][expert] = (pages résidentes, pages totales), cumulées sur les tenseurs d'experts de la couche
    let mut acc: Vec<Vec<(u64, u64)>> = moe.layers.iter().map(|_| vec![(0u64, 0u64); moe.n_expert as usize]).collect();
    let mut hot = (0u64, 0u64);
    let mut total = (0u64, 0u64);
    let mut expert_bytes = 0u64;
    for s in &scan.spans {
        if s.size == 0 {
            continue;
        }
        let (r, t) = resident_in(s.offset, s.size);
        total.0 += r;
        total.1 += t;
        if is_routed_expert_tensor(&s.name) {
            expert_bytes += s.size;
            if let Some(li) = tensor_layer(&s.name).and_then(|l| moe.layers.iter().position(|x| *x == l)) {
                let slice = s.size / e;
                for x in 0..e {
                    let (r, t) = resident_in(s.offset + x * slice, slice);
                    acc[li][x as usize].0 += r;
                    acc[li][x as usize].1 += t;
                }
            }
        } else {
            hot.0 += r;
            hot.1 += t;
        }
    }
    let frac = |(r, t): (u64, u64)| if t > 0 { r as f64 / t as f64 } else { 0.0 };
    let mut rows = String::with_capacity(moe.layers.len() * moe.n_expert as usize * 6);
    let mut n_full = 0usize;
    let mut n_partial = 0usize;
    for (li, row) in acc.iter().enumerate() {
        if li > 0 {
            rows.push(',');
        }
        rows.push('[');
        for (x, cell) in row.iter().enumerate() {
            if x > 0 {
                rows.push(',');
            }
            let f = frac(*cell);
            if f >= 0.999 {
                n_full += 1;
            } else if f > 0.0 {
                n_partial += 1;
            }
            rows.push_str(&format!("{:.3}", f));
        }
        rows.push(']');
    }
    Ok(format!(
        "{{\"model\":{},\"path\":{},\"page_size\":{},\"n_pages\":{},\"moe\":{},\"expert_mib\":{:.0},\"file_resident\":{:.4},\"hot_resident\":{:.4},\"experts_full\":{},\"experts_partial\":{},\"experts_total\":{},\"scan_ms\":{:.1},\"ts\":{},\"resident\":[{}]}}",
        json_str(model_id),
        json_str(&path.to_string_lossy()),
        ps,
        n_pages,
        moe.json(),
        expert_bytes as f64 / MIB,
        frac(total),
        frac(hot),
        n_full,
        n_partial,
        moe.layers.len() * moe.n_expert as usize,
        t0.elapsed().as_secs_f64() * 1000.0,
        trace::unix_ms(),
        rows
    ))
}

struct CountingReader<'a, R: Read> {
    inner: &'a mut R,
    n: u64,
}

impl<'a, R: Read> Read for CountingReader<'a, R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let k = self.inner.read(buf)?;
        self.n += k as u64;
        Ok(k)
    }
}

fn is_routed_expert_tensor(name: &str) -> bool {
    name.contains("_exps")
}

/// Verrouille en RAM les tenseurs non-experts (attention, normes, routeur, experts partagés, embeddings).
fn lock_hot_tensors(path: &Path, max_bytes: u64) -> Result<Option<HotLock>, String> {
    let spans = gguf_tensor_spans(path).map_err(|e| format!("GGUF parse: {}", e))?;
    let n_experts = spans.iter().filter(|s| is_routed_expert_tensor(&s.name)).count();
    if n_experts == 0 {
        return Ok(None); // modèle dense : rien à distinguer
    }
    // Fusionne les plages contiguës de tenseurs chauds
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    for s in spans.iter().filter(|s| !is_routed_expert_tensor(&s.name) && s.size > 0) {
        if let Some(last) = ranges.last_mut() {
            if last.0 + last.1 == s.offset {
                last.1 += s.size;
                continue;
            }
        }
        ranges.push((s.offset, s.size));
    }
    let hot_bytes: u64 = ranges.iter().map(|r| r.1).sum();
    if hot_bytes > max_bytes {
        return Err(format!(
            "hot tensors {:.0} MiB exceed the mlock cap {:.0} MiB",
            hot_bytes as f64 / MIB,
            max_bytes as f64 / MIB
        ));
    }
    let c_path = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    let mut size = 0u64;
    let base = unsafe { rs_map_file_ro(c_path.as_ptr(), &mut size) };
    if base.is_null() {
        return Err("mmap failed".to_string());
    }
    let mut lock = HotLock { base, size, locked_bytes: 0, ranges: ranges.len() };
    for (off, len) in &ranges {
        let rc = unsafe { rs_mlock_range(lock.base, size, *off, *len) };
        if rc != 0 {
            return Err(format!("mlock failed (errno {}) after {:.0} MiB", rc, lock.locked_bytes as f64 / MIB));
        }
        lock.locked_bytes += *len;
    }
    Ok(Some(lock))
}

/// Préchargement d'un GGUF dans le cache de pages par lecture parallèle (4 lecteurs, blocs de 8 MiB).
/// Mesuré sur ce SSD (fichier froid de 4,4 GiB) : ~2,3 GiB/s, contre ~1,1 GiB/s avec MADV_WILLNEED
/// (préchargement noyau) et 0,7 GiB/s en fautes de pages mmap.
fn prefetch_file(path: &Path, threads: usize) -> Result<(u64, f64), String> {
    let t0 = Instant::now();
    let file = fs::File::open(path).map_err(|e| e.to_string())?;
    let size = file.metadata().map_err(|e| e.to_string())?.len();
    const CHUNK: u64 = 8 << 20;
    let n_chunks = size.div_ceil(CHUNK);
    let next = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut handles = Vec::new();
    for _ in 0..threads.max(1) {
        let f = file.try_clone().map_err(|e| e.to_string())?;
        let next = Arc::clone(&next);
        handles.push(thread::spawn(move || {
            use std::os::unix::fs::FileExt;
            let mut buf = vec![0u8; CHUNK as usize];
            loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= n_chunks {
                    break;
                }
                let off = i * CHUNK;
                let len = CHUNK.min(size - off) as usize;
                if f.read_exact_at(&mut buf[..len], off).is_err() {
                    break;
                }
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    Ok((size, t0.elapsed().as_secs_f64() * 1000.0))
}

// ============================================================================
// Minimal, Fast RFC-8259 JSON Parser & Serializer (Zero External Dependencies)
// ============================================================================

#[derive(Clone, Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        if let JsonVal::Obj(entries) = self {
            for (k, v) in entries {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn as_str(&self) -> Option<&str> {
        if let JsonVal::Str(s) = self {
            Some(s.as_str())
        } else {
            None
        }
    }

    fn as_f64(&self) -> Option<f64> {
        if let JsonVal::Num(n) = self {
            Some(*n)
        } else {
            None
        }
    }

    fn as_i64(&self) -> Option<i64> {
        if let JsonVal::Num(n) = self {
            Some(*n as i64)
        } else {
            None
        }
    }

    fn as_bool(&self) -> Option<bool> {
        if let JsonVal::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }

    fn as_arr(&self) -> Option<&[JsonVal]> {
        if let JsonVal::Arr(a) = self {
            Some(a.as_slice())
        } else {
            None
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("Unexpected EOF".to_string());
        }
        match self.bytes[self.pos] {
            b'"' => self.parse_str().map(JsonVal::Str),
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("Invalid token 't'".to_string())
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("Invalid token 'f'".to_string())
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("Invalid token 'n'".to_string())
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num(),
            c => Err(format!("Unexpected char '{}' at {}", c as char, self.pos)),
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("Expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            } else if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("EOF in string escape".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                let combined = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                if let Some(ch) = char::from_u32(combined) {
                                    out.push(ch);
                                }
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                // Fast scan for unescaped UTF-8 slice
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|e| e.to_string())?;
                out.push_str(s);
            }
        }
        Err("Unterminated string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("EOF in \\uXXXX".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|e| e.to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|e| e.to_string())
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => self.pos += 1,
                _ => break,
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        let val: f64 = s.parse().map_err(|e: std::num::ParseFloatError| e.to_string())?;
        Ok(JsonVal::Num(val))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // skip '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_val()?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                _ => return Err("Expected ',' or ']' in array".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // skip '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err("Expected ':' in object".to_string());
            }
            self.pos += 1;
            let val = self.parse_val()?;
            entries.push((key, val));
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(&b',') => {
                    self.pos += 1;
                }
                Some(&b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(entries));
                }
                _ => return Err("Expected ',' or '}' in object".to_string()),
            }
        }
    }
}

fn json_escape_into(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    json_escape_into(&mut out, s);
    out
}

// ============================================================================
// Model Family & Chat Template Formatting
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelFamily {
    Gemma4,
    Gemma3,
    Qwen3,
    Qwen25,
    Generic,
}

#[derive(Clone, Debug)]
struct ChatMessage {
    role: String,
    content: String,
}

fn detect_model_family(model_id: &str, gguf_path: &Path, chat_tmpl_hint: &str) -> ModelFamily {
    let lower_id = model_id.to_lowercase();
    let lower_path = gguf_path.to_string_lossy().to_lowercase();
    if lower_id.contains("gemma4")
        || lower_id.contains("gemma-4")
        || lower_path.contains("gemma-4")
        || lower_path.contains("gemma4")
        || chat_tmpl_hint.contains("<|turn>")
    {
        ModelFamily::Gemma4
    } else if lower_id.contains("gemma3")
        || lower_id.contains("gemma2")
        || lower_path.contains("gemma3")
        || chat_tmpl_hint.contains("<start_of_turn>")
    {
        ModelFamily::Gemma3
    } else if lower_id.contains("qwen3")
        || lower_path.contains("qwen3")
        || (chat_tmpl_hint.contains("<|im_start|>") && chat_tmpl_hint.contains("enable_thinking"))
    {
        ModelFamily::Qwen3
    } else if lower_id.contains("qwen")
        || lower_path.contains("qwen")
        || chat_tmpl_hint.contains("<|im_start|>")
    {
        ModelFamily::Qwen25
    } else {
        ModelFamily::Generic
    }
}

fn strip_thinking_blocks_preserve_ws(text: &str) -> String {
    let mut s = text.to_string();
    // Strip <|channel>thought...<channel|>
    while let Some(start) = s.find("<|channel>thought") {
        if let Some(end_rel) = s[start..].find("<channel|>") {
            let end = start + end_rel + "<channel|>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    // Strip <think>...</think>
    while let Some(start) = s.find("<think>") {
        if let Some(end_rel) = s[start..].find("</think>") {
            let end = start + end_rel + "</think>".len();
            s.replace_range(start..end, "");
        } else {
            break;
        }
    }
    s
}

fn strip_thinking_blocks(text: &str) -> String {
    strip_thinking_blocks_preserve_ws(text).trim().to_string()
}

fn format_chat_prompt(
    family: ModelFamily,
    messages: &[ChatMessage],
    reasoning_on: bool,
    preserve_gemma4_history_thought_channel: bool,
) -> String {
    let mut out = String::with_capacity(1024);
    match family {
        ModelFamily::Gemma4 => {
            for msg in messages {
                let role = if msg.role == "assistant" {
                    "model"
                } else {
                    msg.role.as_str()
                };
                out.push_str("<|turn>");
                out.push_str(role);
                out.push('\n');
                if role == "model" {
                    if preserve_gemma4_history_thought_channel && !reasoning_on {
                        out.push_str("<|channel>thought\n<channel|>");
                        out.push_str(&strip_thinking_blocks_preserve_ws(&msg.content));
                    } else {
                        out.push_str(&strip_thinking_blocks(&msg.content));
                    }
                } else {
                    out.push_str(msg.content.trim());
                }
                out.push_str("<turn|>\n");
            }
            out.push_str("<|turn>model\n");
            if reasoning_on {
                out.push_str("<|channel>thought\n");
            } else {
                out.push_str("<|channel>thought\n<channel|>");
            }
        }
        ModelFamily::Gemma3 => {
            let mut idx = 0;
            let mut first_user_prefix = String::new();
            if let Some(first) = messages.first() {
                if first.role == "system" {
                    first_user_prefix = format!("{}\n\n", first.content.trim());
                    idx = 1;
                }
            }
            let mut used_prefix = false;
            for msg in &messages[idx..] {
                let role = if msg.role == "assistant" {
                    "model"
                } else {
                    msg.role.as_str()
                };
                out.push_str("<start_of_turn>");
                out.push_str(role);
                out.push('\n');
                if role == "user" && !used_prefix && !first_user_prefix.is_empty() {
                    out.push_str(&first_user_prefix);
                    used_prefix = true;
                }
                out.push_str(msg.content.trim());
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
        }
        ModelFamily::Qwen25 => {
            let has_sys = messages.first().map(|m| m.role == "system").unwrap_or(false);
            if !has_sys {
                out.push_str("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n");
            }
            for msg in messages {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
        ModelFamily::Qwen3 => {
            for msg in messages {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                if msg.role == "assistant" {
                    out.push_str(&strip_thinking_blocks(&msg.content));
                } else {
                    out.push_str(&msg.content);
                }
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
            if reasoning_on {
                out.push_str("<think>\n");
            } else {
                out.push_str("<think>\n\n</think>\n\n");
            }
        }
        ModelFamily::Generic => {
            for msg in messages {
                out.push_str("<|im_start|>");
                out.push_str(&msg.role);
                out.push('\n');
                out.push_str(&msg.content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        }
    }
    out
}

// ============================================================================
// Multi-Sequence KV Cache Slot & Loaded Model Engine
// ============================================================================

const MAX_SEQ_SLOTS: usize = 8;

#[derive(Clone, Debug)]
struct KvSlot {
    seq_id: i32,
    tokens: Vec<i32>,
    last_used: u64,
}

/// Rapport du chargement, rendu une seule fois dans la réponse de la requête qui l'a déclenché.
#[derive(Clone, Debug, Default)]
struct LoadReport {
    load_ms: f64,
    pageins: u64,
    resident_before: Option<f64>,
    evicted: Vec<String>,
    // --- v5 : chargement non bloquant ---
    /// Attente d'un chargement du même modèle lancé par une autre requête (aucun double chargement).
    wait_ms: f64,
    shared: bool,
    /// Arrêt des modèles évincés (hors verrou global) et attente du verrou de chargement (un à la fois).
    victim_stop_ms: f64,
    load_lock_wait_ms: f64,
    /// Octets de cache de prompts libérés pour faire place au modèle (au lieu d'évincer un modèle).
    trimmed_bytes: u64,
    trim_targets: usize,
}

struct LoadedModel {
    model_id: String,
    gguf_path: PathBuf,
    family: ModelFamily,
    model_ptr: *mut c_void,
    ctx_ptr: *mut c_void,
    batch_ptr: *mut c_void,
    n_ctx: u32,
    n_batch: u32,
    /// v7 : micro-batch Metal (-ub) et morceau de prefill max par pas quand d'autres séquences décodent
    /// (--prefill-chunk) ; auparavant constants 512 dans engine.rs.
    n_ubatch: u32,
    prefill_chunk: usize,
    n_swa: i32,
    swa_full: bool,
    use_mmap: bool,
    slots: Vec<KvSlot>,
    /// Taille du GGUF (poids projetés en mémoire, pages de fichier non comptées dans l'empreinte).
    file_bytes: u64,
    /// Surcoût anonyme mesuré au chargement (KV + tampons de calcul + divers), via phys_footprint.
    ctx_overhead_bytes: u64,
    hot_lock: Option<HotLock>,
    pending_report: Option<LoadReport>,
    // --- v5 : décodage spéculatif ---
    /// Sorties (logits) maximales par llama_decode (n_slots × (1 + capacité spéculative)).
    n_outputs_max: usize,
    /// Tokens proposés maximum par séquence et par pas (0 = décodage spéculatif impossible).
    spec_capacity: usize,
    /// Retrait partiel du KV : 1 = possible, 2 = complet seulement (récurrent/hybride), -1 = non testé.
    seq_rm_type: i32,
    // --- v8 : base U-Space (table V×4 projetée du désembedding, partagée par les séquences) ---
    uspace_basis: Option<Arc<uspace::USpaceBasis>>,
    // --- v9 : modèle MoE avec capture du routage configurée (None = dense, ou --trace-experts off) ---
    moe: Option<MoeInfo>,
}

unsafe impl Send for LoadedModel {}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        unsafe {
            if !self.batch_ptr.is_null() {
                rs_llama_batch_destroy(self.batch_ptr);
                self.batch_ptr = std::ptr::null_mut();
            }
            if !self.ctx_ptr.is_null() {
                rs_llama_free_context(self.ctx_ptr);
                self.ctx_ptr = std::ptr::null_mut();
            }
            if !self.model_ptr.is_null() {
                rs_llama_free_model(self.model_ptr);
                self.model_ptr = std::ptr::null_mut();
            }
        }
        self.hot_lock = None;
    }
}

impl LoadedModel {
    fn load(
        model_id: &str,
        gguf_path: &Path,
        cfg: &ServerConfig,
        mem: &MemBudget,
    ) -> Result<Self, String> {
        let c_path = CString::new(gguf_path.to_string_lossy().as_bytes())
            .map_err(|e| e.to_string())?;
        let file_bytes = fs::metadata(gguf_path).map(|m| m.len()).unwrap_or(0);
        let resident_before = file_resident_fraction(gguf_path);
        // Le chargement se fait hors du verrou global (v5) : les caches des autres moteurs peuvent grossir
        // pendant la mesure ; leur variation est retirée du surcoût mesuré.
        let dyn0 = mem.dynamic_used.load(std::sync::atomic::Ordering::Acquire);
        let ps0 = proc_stats();
        let t0 = Instant::now();
        let c_overrides = CString::new(cfg.tensor_overrides.clone().unwrap_or_default())
            .map_err(|e| e.to_string())?;
        let model_ptr = unsafe {
            rs_llama_load_model_ex(
                c_path.as_ptr(),
                cfg.n_gpu_layers,
                if cfg.use_mmap { 1 } else { 0 },
                if cfg.use_mlock { 1 } else { 0 },
                if cfg.direct_io { 1 } else { 0 },
                if cfg.repack { 1 } else { 0 },
                c_overrides.as_ptr(),
            )
        };
        if model_ptr.is_null() {
            return Err(format!("Failed to load GGUF model from {}", gguf_path.display()));
        }

        let tmpl_hint = unsafe {
            let ptr = rs_llama_chat_template(model_ptr);
            if ptr.is_null() {
                String::new()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        let family = detect_model_family(model_id, gguf_path, &tmpl_hint);
        let n_swa = unsafe { rs_llama_model_n_swa(model_ptr) };

        let n_slots = cfg.n_parallel.clamp(1, MAX_SEQ_SLOTS);
        // v7 : -b / -ub configurables (défauts llama.cpp 2048 / 512) ; n_ubatch <= n_batch <= n_ctx.
        let n_batch = cfg.n_batch.clamp(32, cfg.n_ctx.max(32));
        let n_ubatch = cfg.n_ubatch.clamp(32, n_batch);
        let prefill_chunk = cfg.prefill_chunk.max(32);
        // Capacité spéculative (v5) : 1 + draft sorties par slot, réservées seulement si un type n-gram est
        // configuré et si le KV est tronquable (les modèles récurrents / hybrides ne peuvent pas retirer les
        // drafts rejetés). Sinon 1 sortie par slot, comme la v4.
        let recurrent = unsafe { llama_model_is_recurrent(model_ptr) || llama_model_is_hybrid(model_ptr) };
        let want_spec = cfg.spec_capacity_per_seq();
        let spec_cap = if recurrent { 0 } else { want_spec };
        let n_outputs_max = (n_slots * (1 + spec_cap)).min(n_batch as usize).max(n_slots);
        // v9 : modèle MoE ? (tenseurs `*_exps` + expert_count) → capture du routage disponible pour la trace
        let moe = gguf_scan(gguf_path).ok().and_then(|s| moe_info_from_scan(&s));
        let moe_capture = cfg.trace_experts && moe.is_some() && cfg.trace_mode != TraceMode::Off;
        let ctx_ptr = unsafe {
            rs_llama_create_context(
                model_ptr,
                cfg.n_ctx,
                n_batch,
                n_ubatch,
                n_slots as u32,
                cfg.n_threads,
                cfg.n_threads_batch,
                if cfg.flash_attn { 1 } else { 0 },
                if cfg.kv_q8 { 1 } else { 0 },
                if cfg.swa_full { 1 } else { 0 },
                n_outputs_max as u32,
                if moe_capture { 1 } else { 0 },
            )
        };
        if ctx_ptr.is_null() {
            unsafe { rs_llama_free_model(model_ptr) };
            return Err("Failed to initialize llama_context".to_string());
        }
        let moe = if moe_capture {
            let info = moe.clone().unwrap();
            let mode = if info.biased_selection { 2 } else { 1 };
            let keep = cfg.trace_experts_keep.clamp(1, 32).max(info.n_used as usize) as i32;
            let rc = unsafe { rs_llama_moe_configure(ctx_ptr, mode, keep) };
            if rc != 0 {
                eprintln!("[llamaserver.rust] '{}' : capture du routage MoE indisponible (rc={})", model_id, rc);
                None
            } else {
                moe
            }
        } else {
            None
        };
        let seq_rm_type = if spec_cap > 0 {
            unsafe { rs_llama_seq_rm_type(ctx_ptr) }
        } else if recurrent {
            2
        } else {
            -1
        };
        let spec_capacity = if seq_rm_type == 1 { spec_cap.min(n_outputs_max / n_slots - 1) } else { 0 };
        if want_spec > 0 && spec_capacity == 0 {
            eprintln!(
                "[llamaserver.rust] '{}' : décodage spéculatif indisponible (KV non tronquable : seq_rm_type={}, récurrent/hybride={})",
                model_id, seq_rm_type, recurrent
            );
        }

        let batch_ptr = unsafe { rs_llama_batch_create(n_batch as i32) };
        if batch_ptr.is_null() {
            unsafe {
                rs_llama_free_context(ctx_ptr);
                rs_llama_free_model(model_ptr);
            }
            return Err("Failed to allocate llama_batch".to_string());
        }
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ps1 = proc_stats();
        let dyn1 = mem.dynamic_used.load(std::sync::atomic::Ordering::Acquire);
        let ctx_overhead_bytes = ps1
            .phys_footprint
            .saturating_sub(ps0.phys_footprint)
            .saturating_sub(dyn1.saturating_sub(dyn0));

        let hot_lock = if cfg.mlock_hot && cfg.use_mmap {
            let cap = (cfg.budget_bytes / 3).max(1 << 30);
            let t_lock = Instant::now();
            match lock_hot_tensors(gguf_path, cap) {
                Ok(Some(l)) => {
                    eprintln!(
                        "[llamaserver.rust] mlock-hot: {:.0} MiB of non-expert tensors pinned in {} ranges ({:.0} ms)",
                        l.locked_bytes as f64 / MIB,
                        l.ranges,
                        t_lock.elapsed().as_secs_f64() * 1000.0
                    );
                    Some(l)
                }
                Ok(None) => {
                    eprintln!("[llamaserver.rust] mlock-hot: dense model (no *_exps tensors), nothing pinned");
                    None
                }
                Err(e) => {
                    eprintln!("[llamaserver.rust] mlock-hot skipped: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let slots = (0..n_slots)
            .map(|i| KvSlot {
                seq_id: i as i32,
                tokens: Vec::with_capacity(cfg.n_ctx as usize),
                last_used: 0,
            })
            .collect();

        eprintln!(
            "[llamaserver.rust] Loaded model '{}' ({:?}) from {} in {:.1} ms (n_ctx={}, n_batch={}, n_ubatch={}, prefill_chunk={}, n_swa={}, swa_full={}, seq_slots={}, file={:.0} MiB, ctx_overhead={:.0} MiB, pageins={}, resident_before={}, n_outputs_max={}, spec_capacity={}, seq_rm_type={}, moe={})",
            model_id,
            family,
            gguf_path.display(),
            load_ms,
            cfg.n_ctx,
            n_batch,
            n_ubatch,
            prefill_chunk,
            n_swa,
            cfg.swa_full,
            n_slots,
            file_bytes as f64 / MIB,
            ctx_overhead_bytes as f64 / MIB,
            ps1.pageins.saturating_sub(ps0.pageins),
            resident_before.map(|f| format!("{:.1}%", f * 100.0)).unwrap_or_else(|| "?".to_string()),
            n_outputs_max,
            spec_capacity,
            seq_rm_type,
            moe.as_ref()
                .map(|m| format!("{}x{} experts/{} couches (capture routage {})", m.layers.len(), m.n_expert, m.n_layer, if m.biased_selection { "exacte" } else { "probs" }))
                .unwrap_or_else(|| "dense/off".to_string())
        );

        // v8 : base U-Space (cache disque `.uspace_cache/*.usp4`, sinon construction depuis le GGUF : lignes
        // ancres/pôles déquantifiées, Löwdin, projection des V lignes sur `n_threads_batch` threads).
        let uspace_basis = if cfg.uspace {
            let cache_dir = cfg.uspace_cache_dir.clone().unwrap_or_else(|| cfg.models_dir.join(".uspace_cache"));
            let threads = if cfg.n_threads_batch > 0 { cfg.n_threads_batch } else { 8 };
            match uspace::USpaceBasis::load_or_build(gguf_path, model_ptr, &cache_dir, threads) {
                Ok(b) => {
                    eprintln!(
                        "[llamaserver.rust] uspace: basis {} (V={}, H={}, anchors/poles={:?}, {} in {:.0} ms)",
                        b.source,
                        b.vocab,
                        b.hidden,
                        b.anchor_pole_stats,
                        if b.from_cache { "cache hit" } else { "built + cached" },
                        b.build_ms
                    );
                    Some(Arc::new(b))
                }
                Err(e) => {
                    eprintln!("[llamaserver.rust] uspace: basis unavailable for '{}' ({}) — entropy-only signals", model_id, e);
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            model_id: model_id.to_string(),
            gguf_path: gguf_path.to_path_buf(),
            family,
            model_ptr,
            ctx_ptr,
            batch_ptr,
            n_ctx: cfg.n_ctx,
            n_batch,
            n_ubatch,
            prefill_chunk,
            n_swa,
            swa_full: cfg.swa_full,
            use_mmap: cfg.use_mmap,
            slots,
            file_bytes,
            ctx_overhead_bytes,
            hot_lock,
            pending_report: Some(LoadReport {
                load_ms,
                pageins: ps1.pageins.saturating_sub(ps0.pageins),
                resident_before,
                ..Default::default()
            }),
            n_outputs_max,
            spec_capacity,
            seq_rm_type,
            uspace_basis,
            moe,
        })
    }

    fn token_to_piece_bytes(&self, token: i32, special: bool) -> Vec<u8> {
        token_piece_with(self.model_ptr, token, special)
    }

    fn token_to_piece_lossy(&self, token: i32, special: bool) -> String {
        let bytes = self.token_to_piece_bytes(token, special);
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Tokenisation via le vocabulaire (lecture seule) : appelable depuis n'importe quel thread tant que le
/// modèle reste chargé, comme les threads HTTP de llama-server.
fn tokenize_with(model_ptr: *const c_void, text: &str, add_special: bool, parse_special: bool) -> Vec<i32> {
    let max_toks = (text.len() as i32) + 64;
    let mut buf = vec![0i32; max_toks as usize];
    let n = unsafe {
        rs_llama_tokenize(
            model_ptr,
            text.as_ptr() as *const c_char,
            text.len() as i32,
            buf.as_mut_ptr(),
            max_toks,
            if add_special { 1 } else { 0 },
            if parse_special { 1 } else { 0 },
        )
    };
    if n < 0 {
        let need = (-n) as usize;
        buf.resize(need, 0);
        let n2 = unsafe {
            rs_llama_tokenize(
                model_ptr,
                text.as_ptr() as *const c_char,
                text.len() as i32,
                buf.as_mut_ptr(),
                need as i32,
                if add_special { 1 } else { 0 },
                if parse_special { 1 } else { 0 },
            )
        };
        buf.truncate(n2.max(0) as usize);
    } else {
        buf.truncate(n as usize);
    }
    buf
}

fn token_piece_with(model_ptr: *const c_void, token: i32, special: bool) -> Vec<u8> {
    let mut buf = [0u8; 256];
    let n = unsafe {
        rs_llama_token_to_piece(
            model_ptr,
            token,
            buf.as_mut_ptr() as *mut c_char,
            buf.len() as i32,
            if special { 1 } else { 0 },
        )
    };
    if n >= 0 && (n as usize) <= buf.len() {
        buf[..n as usize].to_vec()
    } else if n < 0 {
        let need = (-n) as usize;
        let mut dyn_buf = vec![0u8; need];
        let n2 = unsafe {
            rs_llama_token_to_piece(
                model_ptr,
                token,
                dyn_buf.as_mut_ptr() as *mut c_char,
                need as i32,
                if special { 1 } else { 0 },
            )
        };
        dyn_buf.truncate(n2.max(0) as usize);
        dyn_buf
    } else {
        Vec::new()
    }
}

fn lcp_length(a: &[i32], b: &[i32]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

// ============================================================================
// Server Configuration & State
// ============================================================================

#[derive(Clone, Debug)]
struct ServerConfig {
    host: String,
    port: u16,
    models_dir: PathBuf,
    models_max: usize,
    single_model_path: Option<PathBuf>,
    single_model_alias: Option<String>,
    n_gpu_layers: i32,
    n_ctx: u32,
    n_threads: i32,
    n_threads_batch: i32,
    flash_attn: bool,
    kv_q8: bool,
    reasoning_on: bool,
    preload_model: Option<String>,
    quiet: bool,
    // --- Phase 0 ---
    /// -np / --parallel : nombre de séquences KV (slots) ; défaut 1 comme le gestionnaire ADK.
    n_parallel: usize,
    /// --swa-full on|off : défaut off (comme llama.cpp) ; on = cache SWA plein (+691 MiB sur gemma4).
    swa_full: bool,
    use_mmap: bool,
    use_mlock: bool,
    direct_io: bool,
    /// --repack on|off : réempaquetage CPU des poids (use_extra_bufts) ; sans effet si tout est sur Metal.
    repack: bool,
    /// -ot / --override-tensor "regex=BUFT,..." transmis tel quel à libllama.
    tensor_overrides: Option<String>,
    /// --mlock-hot : épingle les tenseurs non-experts d'un MoE (attention, normes, routeur, embeddings).
    mlock_hot: bool,
    /// --mem-budget-mib : budget global des modèles résidents — poids projetés + surcoût KV/calcul et,
    /// depuis la v5, caches de prompts + checkpoints SWA.
    budget_bytes: u64,
    // --- v4 ---
    /// --cache-ram MiB : cache de prompts en RAM (états KV sauvegardés), 0 = désactivé.
    cache_ram_bytes: usize,
    /// --cache-min-tokens : taille minimale d'un préfixe pour être mis en cache.
    cache_min_tokens: usize,
    /// --ctx-checkpoints N : checkpoints SWA par slot (comme llama-server ; 0 = désactivé).
    ctx_checkpoints: usize,
    // --- v5 ---
    /// --spec-type et paramètres n-gram (défauts de llama.cpp) : défauts des requêtes.
    spec: SpecParams,
    /// --spec-reserve N : capacité spéculative réservée par slot même sans --spec-type (activation par requête).
    spec_reserve: usize,
    // --- v7 ---
    /// -b / --batch-size : tokens max par llama_decode (défaut 2048, borné par n_ctx).
    n_batch: u32,
    /// -ub / --ubatch-size : micro-batch Metal (défaut 512 ; 2048 = matmuls d'experts 4× plus larges en prefill).
    n_ubatch: u32,
    /// --prefill-chunk : morceau de prefill max par pas quand d'autres séquences décodent (défaut 512).
    prefill_chunk: usize,
    /// --metal-residency on|off : jeux de résidence Metal (défaut on = llama.cpp ; off = poids évincables).
    metal_residency: bool,
    /// --metal-residency-keep-alive S : inactivité avant d'arrêter d'épingler (0 = défaut llama.cpp, 180 s).
    residency_keep_alive_s: i32,
    // --- v8 ---
    /// --uspace on|off : base U-Space construite/chargée au chargement du modèle (signaux `uspace` et porte
    /// `uspace_gate` par requête). off = les requêtes `uspace` ne reçoivent que les signaux d'entropie.
    uspace: bool,
    /// --uspace-cache-dir : répertoire des tables projetées (défaut `<models_dir>/.uspace_cache`).
    uspace_cache_dir: Option<PathBuf>,
    // --- v9 ---
    /// --trace off|on|all : capture des états (on = requêtes `"trace": true` seulement ; all = toutes).
    trace_mode: TraceMode,
    /// --trace-sessions / --trace-events / --trace-mib : bornes des sessions conservées en mémoire pour relecture.
    trace_sessions: usize,
    trace_events: usize,
    trace_mib: usize,
    /// --trace-dir : répertoire des exports `POST /v1/trace/save` (défaut `output/traces/llama_server_rs`).
    trace_dir: PathBuf,
    /// v9.3 --trace-persist : archive automatiquement chaque session terminée dans `trace_dir` (relecture sans modèle).
    trace_persist: bool,
    /// v9.3 --viewer : mode relecture pur — aucun modèle découvert ni chargeable, seules l'archive et l'interface servent.
    viewer: bool,
    /// --trace-experts on|off : callback ggml de capture du routage MoE posé à la création du contexte des modèles
    /// MoE (inactif tant qu'aucune séquence tracée ne demande `experts`) ; --trace-experts-keep K candidats/couche.
    trace_experts: bool,
    trace_experts_keep: usize,
}

impl ServerConfig {
    /// Tokens proposés maximum par séquence à réserver dans le contexte (sorties de logits).
    fn spec_capacity_per_seq(&self) -> usize {
        if self.spec_reserve > 0 {
            self.spec_reserve.max(self.spec.max_draft())
        } else if self.spec.kind != SpecType::Off {
            self.spec.max_draft()
        } else {
            0
        }
    }
}

/// Modèle résident : métadonnées pour l'admission LRU + canal vers son thread moteur.
struct ModelHandle {
    model_id: String,
    gguf_path: PathBuf,
    file_bytes: u64,
    ctx_overhead_bytes: u64,
    use_mmap: bool,
    n_swa: i32,
    swa_full: bool,
    n_slots: usize,
    hot_locked_bytes: u64,
    last_used: u64,
    /// Adresse du `llama_model` (vocabulaire en lecture seule pour la tokenisation dans les threads HTTP ;
    /// valide tant que le handle existe, l'éviction étant impossible avec des requêtes en vol).
    model_addr: usize,
    tx: std::sync::mpsc::Sender<Job>,
    stats: Arc<EngineStats>,
    join: Option<thread::JoinHandle<()>>,
    pending_report: Option<LoadReport>,
    // --- v5 ---
    n_outputs_max: usize,
    spec_capacity: usize,
    seq_rm_type: i32,
    // --- v6 ---
    family: ModelFamily,
    n_ctx: u32,
}

impl ModelHandle {
    /// Part statique : poids projetés + surcoût KV/calcul mesuré au chargement.
    fn static_bytes(&self) -> u64 {
        if self.use_mmap {
            self.file_bytes + self.ctx_overhead_bytes
        } else {
            // --no-mmap : les poids sont copiés dans des tampons anonymes, déjà dans le surcoût mesuré
            self.ctx_overhead_bytes.max(self.file_bytes)
        }
    }

    /// Part dynamique publiée par le moteur : cache de prompts + checkpoints SWA (+ table ngram-mod).
    fn dyn_bytes(&self) -> u64 {
        self.stats.dyn_bytes.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Estimation de la mémoire tenue par ce modèle (v5 : caches compris).
    fn est_bytes(&self) -> u64 {
        self.static_bytes() + self.dyn_bytes()
    }

    /// Arrête le thread moteur (après les requêtes en cours) et attend la libération du modèle.
    fn stop(&mut self) {
        let _ = self.tx.send(Job { kind: JobKind::Shutdown, reply: None, enqueued: Instant::now() });
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ModelHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Chargement en cours (v5) : les autres requêtes vers le même modèle attendent son résultat (STATE_CV)
/// au lieu de le recharger ; sa réservation compte dans le budget.
struct LoadingSlot {
    path: PathBuf,
    model_id: String,
    reserved_bytes: u64,
    started: Instant,
    result: Mutex<Option<Result<(), String>>>,
}

/// Modèle évincé dont le moteur est en cours d'arrêt (hors verrou global) : sa mémoire compte jusqu'à libération.
struct StoppingModel {
    model_id: String,
    path: PathBuf,
    bytes: u64,
}

struct ServerState {
    cfg: ServerConfig,
    /// Modèles résidents (LRU : `last_used` le plus petit = prochain évincé).
    loaded: Vec<ModelHandle>,
    model_aliases: HashMap<String, PathBuf>,
    tick: u64,
    loads: u64,
    evictions: u64,
    // --- v5 ---
    loading: Vec<Arc<LoadingSlot>>,
    stopping: Vec<StoppingModel>,
    mem: Arc<MemBudget>,
    /// Surcoût mesuré lors du dernier chargement de chaque fichier (meilleure estimation à l'admission).
    known_overhead: HashMap<PathBuf, u64>,
    /// Requêtes ayant attendu le chargement lancé par une autre ; admissions servies en réduisant les caches.
    load_waits: u64,
    cache_trims_for_load: u64,
    max_concurrent_loads: usize,
}

/// Réveille les requêtes qui attendent la fin d'un chargement (utilisée avec le verrou de l'état serveur).
static STATE_CV: Condvar = Condvar::new();
/// Sérialise arrêt des victimes + chargement : mesure du surcoût propre, pas de pic de deux chargements.
/// Ne bloque jamais les requêtes vers les modèles déjà résidents.
static LOAD_LOCK: Mutex<()> = Mutex::new(());

fn discover_gemma4_hf_blob() -> Option<PathBuf> {
    let home = env::var("HOME").ok()?;
    let blobs_dir = PathBuf::from(home)
        .join(".cache/huggingface/hub/models--unsloth--gemma-4-26B-A4B-it-GGUF/blobs");
    if !blobs_dir.is_dir() {
        return None;
    }
    let mut best_path: Option<PathBuf> = None;
    let mut best_size: u64 = 0;
    if let Ok(entries) = fs::read_dir(&blobs_dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() && meta.len() > 1_000_000_000 && meta.len() > best_size {
                    best_size = meta.len();
                    best_path = Some(entry.path());
                }
            }
        }
    }
    best_path
}

fn build_model_aliases(models_dir: &Path, single_path: &Option<PathBuf>, single_alias: &Option<String>) -> HashMap<String, PathBuf> {
    let mut map = HashMap::new();

    if let Some(p) = single_path {
        if p.exists() {
            map.insert("default".to_string(), p.clone());
            if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                map.insert(stem.to_string(), p.clone());
            }
            if let Some(a) = single_alias {
                map.insert(a.clone(), p.clone());
            }
        }
    }

    if models_dir.is_dir() {
        if let Ok(entries) = fs::read_dir(models_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("gguf") {
                    if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
                        map.insert(fname.to_string(), path.clone());
                    }
                    if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                        map.insert(stem.to_string(), path.clone());
                        map.insert(stem.replace('_', ":"), path.clone());
                    }
                }
            }
        }
    }

    // Explicit mappings matching local_llm_adk/inference/llama_server_manager.py MODEL_ID_MAP
    let pairs = [
        ("gemma3n:e4b", "gemma3n_e4b.gguf"),
        ("gemma3n:latest", "gemma3n_e4b.gguf"),
        ("gemma3n_e4b", "gemma3n_e4b.gguf"),
        ("qwen2.5:0.5b", "qwen2.5_0.5b.gguf"),
        ("qwen2.5_0.5b", "qwen2.5_0.5b.gguf"),
        ("qwen2.5:3b", "qwen2.5_3b.gguf"),
        ("qwen2.5_3b", "qwen2.5_3b.gguf"),
        ("qwen2.5:7b", "qwen2.5_7b.gguf"),
        ("qwen2.5:7b-instruct", "qwen2.5_7b.gguf"),
        ("qwen2.5_7b", "qwen2.5_7b.gguf"),
        ("qwen3.8:27b-q4_K_M", "qwen3.8_27b-q4_K_M.gguf"),
        ("qwen3.5:27b", "qwen3.8_27b-q4_K_M.gguf"),
        ("qwen3.8_27b-q4_K_M", "qwen3.8_27b-q4_K_M.gguf"),
    ];
    for (alias, filename) in pairs {
        let p = models_dir.join(filename);
        if p.exists() {
            map.insert(alias.to_string(), p);
        }
    }

    if let Some(gemma4_blob) = discover_gemma4_hf_blob() {
        // Les alias explicites du dépôt HF désignent toujours le blob d'origine (comparaisons A/B).
        for alias in ["unsloth/gemma-4-26B-A4B-it-GGUF:Q4_K_M", "gemma-4-26B-A4B-it-Q4_K_M.gguf"] {
            map.insert(alias.to_string(), gemma4_blob.clone());
        }
    }
    // v7 : un GGUF gemma4* dans models_dir (ex. gemma4_26b-a4b.gguf, requantifié) l'emporte sur le blob HF
    // pour les alias de famille ; les alias dérivés du nom de fichier (déjà insérés) ne sont pas écrasés.
    if let Some(target) = gemma4_default_path(models_dir) {
        for alias in ["gemma4:26b-a4b", "gemma4:26b", "gemma4:latest", "gemma4"] {
            map.entry(alias.to_string()).or_insert_with(|| target.clone());
        }
    }

    map
}

/// Premier GGUF `gemma4*.gguf` (ordre lexicographique) présent dans `models_dir`, liens symboliques résolus.
fn gemma4_local_gguf(models_dir: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = Vec::new();
    if let Ok(entries) = fs::read_dir(models_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            let name = match path.file_name().and_then(|n| n.to_str()) {
                Some(n) => n.to_ascii_lowercase(),
                None => continue,
            };
            if name.starts_with("gemma4") && name.ends_with(".gguf") && path.exists() {
                found.push(path);
            }
        }
    }
    found.sort();
    found.into_iter().next()
}

/// Cible des alias de famille gemma4 : fichier local de `models_dir` d'abord, blob du cache HF sinon.
fn gemma4_default_path(models_dir: &Path) -> Option<PathBuf> {
    gemma4_local_gguf(models_dir).or_else(discover_gemma4_hf_blob)
}

/// Données de résolution des modèles, immuables après le démarrage : utilisables sans le verrou global
/// (le préchargement doit pouvoir démarrer pendant qu'une génération tient le verrou).
struct Resolver {
    model_aliases: HashMap<String, PathBuf>,
    models_dir: PathBuf,
    single_model_path: Option<PathBuf>,
}

static RESOLVER: std::sync::OnceLock<Resolver> = std::sync::OnceLock::new();

fn resolve_model_path(
    model_aliases: &HashMap<String, PathBuf>,
    models_dir: &Path,
    single_model_path: &Option<PathBuf>,
    req_model: &str,
) -> Option<PathBuf> {
    if let Some(p) = model_aliases.get(req_model) {
        return Some(p.clone());
    }
    let norm = req_model.replace(':', "_");
    if let Some(p) = model_aliases.get(&norm) {
        return Some(p.clone());
    }
    let direct = PathBuf::from(req_model);
    if direct.exists() {
        return Some(direct);
    }
    let in_dir = models_dir.join(format!("{}.gguf", norm));
    if in_dir.exists() {
        return Some(in_dir);
    }
    if req_model.to_lowercase().contains("gemma-4") || req_model.to_lowercase().contains("gemma4") {
        if let Some(p) = gemma4_default_path(models_dir) {
            return Some(p);
        }
    }
    single_model_path.clone()
}

/// Résolution sans verrou (données figées au démarrage).
fn resolve_path_unlocked(req_model: &str) -> Option<PathBuf> {
    let r = RESOLVER.get()?;
    resolve_model_path(&r.model_aliases, &r.models_dir, &r.single_model_path, req_model)
}

impl ServerState {
    fn resolve_path(&self, req_model: &str) -> Option<PathBuf> {
        resolve_model_path(&self.model_aliases, &self.cfg.models_dir, &self.cfg.single_model_path, req_model)
    }

    /// Part statique du budget : modèles résidents, réservations des chargements en cours, modèles en arrêt.
    fn static_total(&self) -> u64 {
        self.loaded.iter().map(|m| m.static_bytes()).sum::<u64>()
            + self.loading.iter().map(|l| l.reserved_bytes).sum::<u64>()
            + self.stopping.iter().map(|s| s.bytes).sum::<u64>()
    }

    fn publish_static(&self) {
        self.mem.static_used.store(self.static_total(), std::sync::atomic::Ordering::Release);
        self.mem.note_peak();
    }

    /// Admission d'un nouveau modèle (verrou tenu, sans E/S lourde) :
    /// 1. évince en LRU les modèles inactifs tant que --models-max ou la part *statique* du budget (poids +
    ///    surcoûts + réservations) est dépassée — jamais un modèle occupé ;
    /// 2. si seule la part *dynamique* (caches de prompts + checkpoints) fait dépasser le budget, planifie la
    ///    réduction des caches (modèles les moins récemment utilisés d'abord) au lieu d'évincer un modèle.
    fn plan_admission(&mut self, req_model: &str, target_path: &Path) -> AdmissionPlan {
        let new_file = fs::metadata(target_path).map(|m| m.len()).unwrap_or(0);
        let overhead_guess = match self.known_overhead.get(target_path) {
            Some(&o) => o,
            None => self.loaded.iter().map(|m| m.ctx_overhead_bytes).max().unwrap_or(0).max(1 << 30),
        };
        let need = new_file + overhead_guess;
        let models_max = self.cfg.models_max.max(1);
        let budget = self.cfg.budget_bytes;
        let mut plan = AdmissionPlan { victims: Vec::new(), evicted: Vec::new(), trims: Vec::new(), need };
        loop {
            let static_now = self.static_total();
            let over_count = self.loaded.len() + self.loading.len() >= models_max;
            let over_budget = !self.loaded.is_empty() && static_now + need > budget;
            if !over_count && !over_budget {
                break;
            }
            let victim_idx = self
                .loaded
                .iter()
                .enumerate()
                .filter(|(_, m)| !m.stats.busy())
                .min_by_key(|(_, m)| m.last_used)
                .map(|(i, _)| i);
            let Some(lru) = victim_idx else {
                eprintln!(
                    "[llamaserver.rust] warning: all resident models are busy; loading '{}' over the limit (loaded={}, loading={}, models_max={})",
                    req_model,
                    self.loaded.len(),
                    self.loading.len(),
                    models_max
                );
                break;
            };
            let victim = self.loaded.remove(lru);
            eprintln!(
                "[llamaserver.rust] LRU evict '{}' ({:.0} MiB static + {:.0} MiB cache) reason={} (loaded={}, loading={}, models_max={}, static={:.0} MiB + new {:.0} MiB, budget {:.0} MiB)",
                victim.model_id,
                victim.static_bytes() as f64 / MIB,
                victim.dyn_bytes() as f64 / MIB,
                if over_count { "models_max" } else { "budget" },
                self.loaded.len() + 1,
                self.loading.len(),
                models_max,
                static_now as f64 / MIB,
                need as f64 / MIB,
                budget as f64 / MIB
            );
            plan.evicted.push(victim.model_id.clone());
            plan.victims.push(victim);
            self.evictions += 1;
        }
        if need > budget {
            eprintln!(
                "[llamaserver.rust] warning: '{}' ({:.0} MiB) exceeds the memory budget ({:.0} MiB) on its own; loading anyway (mmap, pages évictables)",
                req_model,
                new_file as f64 / MIB,
                budget as f64 / MIB
            );
        }
        // Part dynamique : caches des modèles restants (ceux des victimes sont libérés à leur arrêt).
        let victims_dyn: u64 = plan.victims.iter().map(|v| v.dyn_bytes()).sum();
        let dyn_now = self.mem.dynamic_used.load(std::sync::atomic::Ordering::Acquire).saturating_sub(victims_dyn);
        let static_after = self.static_total() + need;
        if static_after + dyn_now > budget {
            let mut excess = static_after + dyn_now - budget;
            let mut order: Vec<usize> = (0..self.loaded.len()).collect();
            order.sort_by_key(|&i| self.loaded[i].last_used);
            for i in order {
                if excess == 0 {
                    break;
                }
                let h = &self.loaded[i];
                let c = h.stats.cache_bytes.load(std::sync::atomic::Ordering::Acquire);
                if c == 0 {
                    continue;
                }
                let cut = c.min(excess);
                eprintln!(
                    "[llamaserver.rust] budget: cache de '{}' réduit de {:.0} MiB (sur {:.0} MiB) pour charger '{}' sans évincer de modèle",
                    h.model_id,
                    cut as f64 / MIB,
                    c as f64 / MIB,
                    req_model
                );
                plan.trims.push((h.model_id.clone(), h.tx.clone(), c - cut));
                excess -= cut;
            }
        }
        plan
    }

    fn engine_json(&self) -> String {
        let ps = proc_stats();
        let mut models = String::new();
        let mut sorted: Vec<&ModelHandle> = self.loaded.iter().collect();
        sorted.sort_by_key(|m| std::cmp::Reverse(m.last_used));
        for (i, m) in sorted.iter().enumerate() {
            if i > 0 {
                models.push(',');
            }
            // v7 : résidence des pages du GGUF dans le cache unifié (mincore échantillonné, sub-ms) ; rend visible
            // l'éviction des poids sous pression mémoire (option 1 : --metal-residency off).
            let weights_resident = file_resident_fraction(&m.gguf_path)
                .map(|f| format!("{:.1}", f * 100.0))
                .unwrap_or_else(|| "null".to_string());
            models.push_str(&format!(
                "{{\"id\":{},\"path\":{},\"file_mib\":{:.1},\"ctx_overhead_mib\":{:.1},\"static_mib\":{:.1},\"dyn_mib\":{:.1},\"est_mib\":{:.1},\"last_used\":{},\"n_swa\":{},\"swa_full\":{},\"seq_slots\":{},\"hot_locked_mib\":{:.1},\"weights_resident_pct\":{},\"n_outputs_max\":{},\"spec_capacity\":{},\"seq_rm_type\":{},\"engine\":{}}}",
                json_str(&m.model_id),
                json_str(&m.gguf_path.to_string_lossy()),
                m.file_bytes as f64 / MIB,
                m.ctx_overhead_bytes as f64 / MIB,
                m.static_bytes() as f64 / MIB,
                m.dyn_bytes() as f64 / MIB,
                m.est_bytes() as f64 / MIB,
                m.last_used,
                m.n_swa,
                m.swa_full,
                m.n_slots,
                m.hot_locked_bytes as f64 / MIB,
                weights_resident,
                m.n_outputs_max,
                m.spec_capacity,
                m.seq_rm_type,
                m.stats.json()
            ));
        }
        let mut loading = String::new();
        for (i, l) in self.loading.iter().enumerate() {
            if i > 0 {
                loading.push(',');
            }
            loading.push_str(&format!(
                "{{\"id\":{},\"path\":{},\"elapsed_ms\":{:.0},\"reserved_mib\":{:.0}}}",
                json_str(&l.model_id),
                json_str(&l.path.to_string_lossy()),
                l.started.elapsed().as_secs_f64() * 1000.0,
                l.reserved_bytes as f64 / MIB
            ));
        }
        let mut stopping = String::new();
        for (i, s) in self.stopping.iter().enumerate() {
            if i > 0 {
                stopping.push(',');
            }
            stopping.push_str(&format!(
                "{{\"id\":{},\"path\":{},\"mib\":{:.0}}}",
                json_str(&s.model_id),
                json_str(&s.path.to_string_lossy()),
                s.bytes as f64 / MIB
            ));
        }
        let trace_json = trace::hub().map(|h| h.stats_json()).unwrap_or_else(|| "{\"mode\":\"off\"}".to_string());
        format!(
            "{{\"engine\":\"llamaserver.rust\",\"version\":\"1.7.0-v9\",\"uspace\":{},\"uspace_cache_dir\":{},\"trace\":{},\"models_max\":{},\"budget_mib\":{:.0},\"loads\":{},\"evictions\":{},\"load_waits\":{},\"cache_trims_for_load\":{},\"max_concurrent_loads\":{},\"n_parallel\":{},\"n_batch\":{},\"n_ubatch\":{},\"prefill_chunk\":{},\"metal_residency\":{},\"residency_keep_alive_s\":{},\"swa_full\":{},\"mlock_hot\":{},\"use_mmap\":{},\"direct_io\":{},\"repack\":{},\"tensor_overrides\":{},\"cache_ram_mib\":{:.0},\"cache_min_tokens\":{},\"ctx_checkpoints\":{},\"spec\":{},\"spec_reserve\":{},\"mem\":{},\"loading\":[{}],\"stopping\":[{}],\"footprint_mib\":{:.1},\"peak_footprint_mib\":{:.1},\"resident_mib\":{:.1},\"wired_mib\":{:.1},\"pageins\":{},\"models\":[{}]}}",
            self.cfg.uspace,
            json_str(&self.cfg.uspace_cache_dir.clone().unwrap_or_else(|| self.cfg.models_dir.join(".uspace_cache")).display().to_string()),
            trace_json,
            self.cfg.models_max,
            self.cfg.budget_bytes as f64 / MIB,
            self.loads,
            self.evictions,
            self.load_waits,
            self.cache_trims_for_load,
            self.max_concurrent_loads,
            self.cfg.n_parallel,
            self.cfg.n_batch,
            self.cfg.n_ubatch,
            self.cfg.prefill_chunk,
            self.cfg.metal_residency,
            if self.cfg.residency_keep_alive_s > 0 { self.cfg.residency_keep_alive_s } else { 180 },
            self.cfg.swa_full,
            self.cfg.mlock_hot,
            self.cfg.use_mmap,
            self.cfg.direct_io,
            self.cfg.repack,
            self.cfg.tensor_overrides.as_deref().map(json_str).unwrap_or_else(|| "null".to_string()),
            self.cfg.cache_ram_bytes as f64 / MIB,
            self.cfg.cache_min_tokens,
            self.cfg.ctx_checkpoints,
            self.cfg.spec.json(),
            self.cfg.spec_reserve,
            self.mem.json(),
            loading,
            stopping,
            ps.phys_footprint as f64 / MIB,
            ps.lifetime_max_phys_footprint as f64 / MIB,
            ps.resident_size as f64 / MIB,
            ps.wired_size as f64 / MIB,
            ps.pageins,
            models
        )
    }
}

/// Plan d'admission d'un nouveau modèle, calculé sous le verrou global (sans E/S) et exécuté hors verrou.
struct AdmissionPlan {
    /// Modèles évincés (déjà retirés de `loaded`) : leur moteur est arrêté hors verrou.
    victims: Vec<ModelHandle>,
    evicted: Vec<String>,
    /// Réductions de cache à demander : (modèle, canal du moteur, taille cible du cache en octets).
    trims: Vec<(String, std::sync::mpsc::Sender<Job>, u64)>,
    /// Estimation de la mémoire statique du nouveau modèle, réservée pendant son chargement.
    need: u64,
}

// ============================================================================
// Core Inference & Prefix-Cached Generation
// ============================================================================

struct TokenLogprobInfo {
    token_id: i32,
    piece: String,
    logprob: f32,
    top_candidates: Vec<(i32, String, f32)>,
}

struct GenerationResult {
    loaded_model_id: String,
    vocab_size: i32,
    content: String,
    finish_reason: String,
    prompt_tokens: usize,
    cached_tokens: usize,
    evaluated_prompt_tokens: usize,
    completion_tokens: usize,
    prompt_ms: f64,
    predicted_ms: f64,
    seq_slot_used: i32,
    logprobs: Vec<TokenLogprobInfo>,
    // --- Phase 0 : télémétrie ---
    n_seq_slots: usize,
    swa_full: bool,
    kv_reset_reason: &'static str,
    pageins: u64,
    footprint_mib: f64,
    peak_footprint_mib: f64,
    // --- v4 : ordonnancement ---
    queue_ms: f64,
    prompt_cache_restored: bool,
    concurrent_at_admit: usize,
    // --- v5 : décodage spéculatif ---
    spec_type: &'static str,
    spec_drafted: usize,
    spec_accepted: usize,
    spec_steps: usize,
    decode_steps: usize,
    // --- v6 : préparation dans le thread HTTP & équité FIFO ---
    prep_ms: f64,
    admit_order: u64,
    // --- v7 : mémoire épinglée du processus en fin de requête (résidence Metal) ---
    wired_mib: f64,
    // --- v8 : U-Space natif ---
    uspace_json: Option<String>,
    early_stop_reason: Option<&'static str>,
    // --- v9 : session de trace (relecture `/v1/trace/session?id=…`, interface `/viz`) ---
    trace_id: Option<String>,
}

fn extract_messages(root: &JsonVal) -> Vec<ChatMessage> {
    let mut out = Vec::new();
    if let Some(arr) = root.get("messages").and_then(|v| v.as_arr()) {
        for item in arr {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let content = match item.get("content") {
                Some(JsonVal::Str(s)) => s.clone(),
                Some(JsonVal::Arr(parts)) => {
                    let mut buf = String::new();
                    for p in parts {
                        if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                            buf.push_str(t);
                        }
                    }
                    buf
                }
                _ => String::new(),
            };
            out.push(ChatMessage { role, content });
        }
    }
    out
}

fn is_stop_suffix(text: &str, custom_stops: &[String]) -> Option<usize> {
    let builtin_stops = ["<turn|>", "<end_of_turn>", "<|im_end|>", "<|eot_id|>"];
    for stop in builtin_stops {
        if let Some(idx) = text.find(stop) {
            return Some(idx);
        }
    }
    for stop in custom_stops {
        if !stop.is_empty() {
            if let Some(idx) = text.find(stop.as_str()) {
                return Some(idx);
            }
        }
    }
    None
}

// La génération (prefill + décodage) est désormais assurée par le moteur par modèle : voir engine.rs.

// ============================================================================
// HTTP/1.1 Server & Endpoint Dispatch
// ============================================================================

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

fn write_json_response(stream: &mut TcpStream, status_code: u16, status_text: &str, body: &str) {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\n{}Connection: close\r\n\r\n",
        status_code,
        status_text,
        body.len(),
        CORS_HEADERS
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// v9 : réponse HTML (interface `/viz`).
fn write_html_response(stream: &mut TcpStream, body: &str) {
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n",
        body.len(),
        CORS_HEADERS
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

/// Décodage minimal d'une valeur de chaîne de requête (`%xx`, `+`).
fn url_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => {
                let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok().and_then(|h| u8::from_str_radix(h, 16).ok());
                match hex {
                    Some(v) => {
                        out.push(v);
                        i += 2;
                    }
                    None => out.push(b'%'),
                }
            }
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Paramètre `key` d'une chaîne de requête `a=1&b=2`.
fn query_param(query: &str, key: &str) -> Option<String> {
    query.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        if k == key {
            Some(url_decode(v))
        } else {
            None
        }
    })
}

/// v9 : flux SSE des événements de trace (toutes sessions ou `?id=…`) ; `hello` initial avec la liste des
/// sessions, keepalive toutes les 15 s, fin quand le client ferme (l'abonné est alors retiré du concentrateur).
fn serve_trace_live(stream: &mut TcpStream, hub: &'static trace::TraceHub, filter: Option<String>) {
    let rx = hub.subscribe(filter.clone());
    let header = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n{}Connection: close\r\n\r\n",
        CORS_HEADERS
    );
    if stream.write_all(header.as_bytes()).is_err() {
        return;
    }
    let hello = format!(
        "data: {{\"ev\":\"hello\",\"sid\":null,\"filter\":{},\"engine\":\"llamaserver.rust\",\"version\":\"1.7.0-v9\",\"ts\":{},\"sessions\":{}}}\n\n",
        filter.as_deref().map(json_str).unwrap_or_else(|| "null".to_string()),
        trace::unix_ms(),
        hub.sessions_json()
    );
    if stream.write_all(hello.as_bytes()).is_err() {
        return;
    }
    let _ = stream.flush();
    loop {
        match rx.recv_timeout(Duration::from_secs(15)) {
            Ok(ev) => {
                let mut buf = String::with_capacity(ev.len() + 8);
                buf.push_str("data: ");
                buf.push_str(&ev);
                buf.push_str("\n\n");
                // regroupe les événements déjà en attente dans la même écriture
                while let Ok(more) = rx.try_recv() {
                    buf.push_str("data: ");
                    buf.push_str(&more);
                    buf.push_str("\n\n");
                    if buf.len() > 256 * 1024 {
                        break;
                    }
                }
                if stream.write_all(buf.as_bytes()).is_err() {
                    return;
                }
                let _ = stream.flush();
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if stream.write_all(b": ping\n\n").is_err() {
                    return;
                }
                let _ = stream.flush();
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

static REQ_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn lock_state(state: &Arc<Mutex<ServerState>>) -> std::sync::MutexGuard<'_, ServerState> {
    match state.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}

/// Rend un modèle non évinçable tant qu'une requête HTTP l'utilise (tokenisation ou attente de son moteur).
struct InflightGuard(Arc<EngineStats>);

impl Drop for InflightGuard {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Modèle résident obtenu pour une requête : canal vers son moteur + garde « en vol ».
struct Acquired {
    tx: std::sync::mpsc::Sender<Job>,
    model_addr: usize,
    load_report: Option<LoadReport>,
    models_loaded: usize,
    reasoning_default: bool,
    family: ModelFamily,
    n_ctx: u32,
    use_ckpt: bool,
    spec_default: SpecParams,
    spec_capacity: usize,
    _inflight: InflightGuard,
}

/// Démarre le moteur (thread dédié) d'un modèle chargé et construit son handle.
fn spawn_model(mut m: LoadedModel, cfg: &ServerConfig, mem: &Arc<MemBudget>) -> ModelHandle {
    let stats = Arc::new(EngineStats::default());
    let report = m.pending_report.take();
    let model_id = m.model_id.clone();
    let gguf_path = m.gguf_path.clone();
    let (file_bytes, ctx_overhead_bytes, use_mmap, n_swa, swa_full, n_slots) =
        (m.file_bytes, m.ctx_overhead_bytes, m.use_mmap, m.n_swa, m.swa_full, m.slots.len());
    let hot_locked_bytes = m.hot_lock.as_ref().map(|h| h.locked_bytes).unwrap_or(0);
    let (n_outputs_max, spec_capacity, seq_rm_type) = (m.n_outputs_max, m.spec_capacity, m.seq_rm_type);
    let (family, n_ctx) = (m.family, m.n_ctx);
    let model_addr = m.model_ptr as usize;
    let cache = PromptCache::new(cfg.cache_ram_bytes, cfg.cache_min_tokens);
    let ecfg = EngineCfg { max_ckpts: cfg.ctx_checkpoints, mem: Arc::clone(mem) };
    let (tx, join) = engine::spawn_engine(m, Arc::clone(&stats), cache, ecfg);
    ModelHandle {
        model_id,
        gguf_path,
        file_bytes,
        ctx_overhead_bytes,
        use_mmap,
        n_swa,
        swa_full,
        n_slots,
        hot_locked_bytes,
        last_used: 0,
        model_addr,
        tx,
        stats,
        join: Some(join),
        pending_report: report,
        n_outputs_max,
        spec_capacity,
        seq_rm_type,
        family,
        n_ctx,
    }
}

/// Résout / charge (LRU) le modèle demandé (v5 : chargement non bloquant).
/// Le verrou global n'est tenu que pour la comptabilité (O(1), sans E/S) : une requête vers un modèle déjà
/// résident n'attend jamais un chargement en cours ; une requête vers un modèle en cours de chargement attend
/// ce chargement (STATE_CV) au lieu de le dupliquer ; l'arrêt des victimes et le chargement se font hors verrou.
fn acquire_model(state: &Arc<Mutex<ServerState>>, req_model: &str, take_report: bool) -> Result<Acquired, String> {
    // v9.3 : mode relecture pur — aucun chargement, même si un GGUF est découvrable (répertoire, cache HF, alias).
    if lock_state(state).cfg.viewer {
        return Err(format!("viewer mode (--viewer): model '{}' cannot be loaded; only the trace archive and /viz are served", req_model));
    }
    let resolved = resolve_path_unlocked(req_model).map(|p| fs::canonicalize(&p).unwrap_or(p));
    let mut guard = lock_state(state);
    let target_path = match resolved.or_else(|| guard.resolve_path(req_model).map(|p| fs::canonicalize(&p).unwrap_or(p))) {
        Some(p) => p,
        None => return Err(format!("Model not found: '{}'", req_model)),
    };
    let mut waited_ms = 0.0f64;
    let mut shared = false;
    loop {
        guard.tick += 1;
        let tick = guard.tick;
        // A) déjà résident : aucune attente
        if let Some(idx) = guard.loaded.iter().position(|m| m.gguf_path == target_path) {
            let reasoning_default = guard.cfg.reasoning_on;
            let spec_default = guard.cfg.spec;
            let ctx_checkpoints = guard.cfg.ctx_checkpoints;
            let models_loaded = guard.loaded.len();
            let h = &mut guard.loaded[idx];
            h.last_used = tick;
            h.stats.inflight.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut rep = if take_report { h.pending_report.take() } else { None };
            if shared && take_report {
                let r = rep.get_or_insert_with(LoadReport::default);
                r.wait_ms = waited_ms;
                r.shared = true;
            }
            let use_ckpt = h.n_swa > 0 && !h.swa_full && ctx_checkpoints > 0;
            return Ok(Acquired {
                tx: h.tx.clone(),
                model_addr: h.model_addr,
                load_report: rep,
                models_loaded,
                reasoning_default,
                family: h.family,
                n_ctx: h.n_ctx,
                use_ckpt,
                spec_default,
                spec_capacity: h.spec_capacity,
                _inflight: InflightGuard(Arc::clone(&h.stats)),
            });
        }
        // B) chargement en cours par une autre requête : attente de son résultat (verrou relâché)
        if let Some(slot) = guard.loading.iter().find(|l| l.path == target_path).cloned() {
            guard.load_waits += 1;
            shared = true;
            let t = Instant::now();
            while slot.result.lock().map(|r| r.is_none()).unwrap_or(false) {
                guard = STATE_CV.wait(guard).unwrap_or_else(|p| p.into_inner());
            }
            waited_ms += t.elapsed().as_secs_f64() * 1000.0;
            let res = slot.result.lock().ok().and_then(|r| r.clone());
            if let Some(Err(e)) = res {
                return Err(e);
            }
            continue;
        }
        break;
    }

    // C) chargement : admission sous le verrou (sans E/S), puis arrêt des victimes et chargement hors verrou
    let plan = guard.plan_admission(req_model, &target_path);
    let AdmissionPlan { victims, evicted, trims, need } = plan;
    let slot = Arc::new(LoadingSlot {
        path: target_path.clone(),
        model_id: req_model.to_string(),
        reserved_bytes: need,
        started: Instant::now(),
        result: Mutex::new(None),
    });
    for v in &victims {
        guard.stopping.push(StoppingModel { model_id: v.model_id.clone(), path: v.gguf_path.clone(), bytes: v.static_bytes() });
    }
    guard.loading.push(Arc::clone(&slot));
    guard.max_concurrent_loads = guard.max_concurrent_loads.max(guard.loading.len());
    guard.publish_static();
    let mut acks: Vec<std::sync::mpsc::Receiver<u64>> = Vec::new();
    for (_, tx, target) in &trims {
        let (atx, arx) = std::sync::mpsc::channel::<u64>();
        let job = Job { kind: JobKind::TrimCache { target_bytes: *target, ack: Some(atx) }, reply: None, enqueued: Instant::now() };
        if tx.send(job).is_ok() {
            acks.push(arx);
        }
    }
    if !trims.is_empty() {
        guard.cache_trims_for_load += 1;
    }
    let cfg = guard.cfg.clone();
    let mem = Arc::clone(&guard.mem);
    drop(guard);

    // Hors verrou global : les autres modèles continuent de servir pendant tout ce qui suit.
    let t_lock = Instant::now();
    let load_guard = LOAD_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let load_lock_wait_ms = t_lock.elapsed().as_secs_f64() * 1000.0;
    let t_stop = Instant::now();
    let victim_paths: Vec<PathBuf> = victims.iter().map(|v| v.gguf_path.clone()).collect();
    for mut v in victims {
        v.stop();
    }
    let victim_stop_ms = t_stop.elapsed().as_secs_f64() * 1000.0;
    if !victim_paths.is_empty() {
        let mut g = lock_state(state);
        for p in &victim_paths {
            if let Some(i) = g.stopping.iter().position(|s| &s.path == p) {
                g.stopping.remove(i);
            }
        }
        g.publish_static();
    }
    // Réductions de cache demandées : traitées par les moteurs entre deux pas (au plus ~1 pas d'attente)
    let mut trimmed_bytes = 0u64;
    let deadline = Instant::now() + Duration::from_secs(3);
    for arx in &acks {
        let left = deadline.saturating_duration_since(Instant::now());
        if let Ok(b) = arx.recv_timeout(left) {
            trimmed_bytes += b;
        }
    }
    let built = LoadedModel::load(req_model, &target_path, &cfg, &mem).map(|m| spawn_model(m, &cfg, &mem));
    drop(load_guard);

    let mut guard = lock_state(state);
    guard.loading.retain(|l| !Arc::ptr_eq(l, &slot));
    match built {
        Ok(mut handle) => {
            guard.loads += 1;
            guard.tick += 1;
            handle.last_used = guard.tick;
            // Mesure par phys_footprint bruitée (≈0 si d'autres moteurs libèrent de la mémoire pendant le
            // chargement) : on garde la plus grande valeur mesurée pour ce fichier comme plancher.
            let known = guard.known_overhead.entry(target_path.clone()).or_insert(0);
            *known = (*known).max(handle.ctx_overhead_bytes);
            handle.ctx_overhead_bytes = *known;
            if let Some(r) = handle.pending_report.as_mut() {
                r.evicted = evicted;
                r.victim_stop_ms = victim_stop_ms;
                r.load_lock_wait_ms = load_lock_wait_ms;
                r.trimmed_bytes = trimmed_bytes;
                r.trim_targets = trims.len();
            }
            let load_report = if take_report { handle.pending_report.take() } else { None };
            handle.stats.inflight.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let use_ckpt = handle.n_swa > 0 && !handle.swa_full && guard.cfg.ctx_checkpoints > 0;
            let acq = Acquired {
                tx: handle.tx.clone(),
                model_addr: handle.model_addr,
                load_report,
                models_loaded: guard.loaded.len() + 1,
                reasoning_default: guard.cfg.reasoning_on,
                family: handle.family,
                n_ctx: handle.n_ctx,
                use_ckpt,
                spec_default: guard.cfg.spec,
                spec_capacity: handle.spec_capacity,
                _inflight: InflightGuard(Arc::clone(&handle.stats)),
            };
            guard.loaded.push(handle);
            guard.publish_static();
            if let Ok(mut r) = slot.result.lock() {
                *r = Some(Ok(()));
            }
            STATE_CV.notify_all();
            Ok(acq)
        }
        Err(e) => {
            guard.publish_static();
            if let Ok(mut r) = slot.result.lock() {
                *r = Some(Err(e.clone()));
            }
            STATE_CV.notify_all();
            Err(e)
        }
    }
}

fn status_text(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}

fn chat_error_code(e: &str) -> u16 {
    if e.starts_with("exceed_context_size_error") || e.starts_with("messages array is empty") {
        400
    } else {
        500
    }
}

fn load_report_json(rep: &Option<LoadReport>) -> String {
    match rep {
        Some(r) => {
            let ev: Vec<String> = r.evicted.iter().map(|s| json_str(s)).collect();
            format!(
                "{{\"load_ms\":{:.1},\"pageins\":{},\"file_resident_before\":{},\"evicted\":[{}],\"shared\":{},\"wait_ms\":{:.1},\"victim_stop_ms\":{:.1},\"load_lock_wait_ms\":{:.1},\"trimmed_mib\":{:.1},\"trim_targets\":{}}}",
                r.load_ms,
                r.pageins,
                r.resident_before.map(|f| format!("{:.4}", f)).unwrap_or_else(|| "null".to_string()),
                ev.join(","),
                r.shared,
                r.wait_ms,
                r.victim_stop_ms,
                r.load_lock_wait_ms,
                r.trimmed_bytes as f64 / MIB,
                r.trim_targets
            )
        }
        None => "null".to_string(),
    }
}

fn logprobs_json(lps: &[TokenLogprobInfo]) -> String {
    if lps.is_empty() {
        return "null".to_string();
    }
    let mut lp_buf = String::with_capacity(lps.len() * 160);
    lp_buf.push_str("{\"content\":[");
    for (idx, item) in lps.iter().enumerate() {
        if idx > 0 {
            lp_buf.push(',');
        }
        lp_buf.push_str("{\"token\":");
        json_escape_into(&mut lp_buf, &item.piece);
        lp_buf.push_str(&format!(",\"id\":{},\"logprob\":{:.6},\"top_logprobs\":[", item.token_id, item.logprob));
        for (cidx, (cid, cpiece, clp)) in item.top_candidates.iter().enumerate() {
            if cidx > 0 {
                lp_buf.push(',');
            }
            lp_buf.push_str("{\"token\":");
            json_escape_into(&mut lp_buf, cpiece);
            lp_buf.push_str(&format!(",\"id\":{},\"logprob\":{:.6}}}", cid, clp));
        }
        lp_buf.push_str("]}");
    }
    lp_buf.push_str("]}");
    lp_buf
}

/// Bloc de télémétrie `rust_engine` commun aux réponses (non-stream et dernier morceau SSE).
fn rust_engine_json(gen: &GenerationResult, models_loaded: usize, load_json: &str) -> String {
    let spec_json = format!(
        "{{\"type\":\"{}\",\"drafted\":{},\"accepted\":{},\"accept_rate\":{:.3},\"steps\":{},\"decode_steps\":{},\"tokens_per_step\":{:.3}}}",
        gen.spec_type,
        gen.spec_drafted,
        gen.spec_accepted,
        if gen.spec_drafted > 0 { gen.spec_accepted as f64 / gen.spec_drafted as f64 } else { 0.0 },
        gen.spec_steps,
        gen.decode_steps,
        if gen.decode_steps > 0 { gen.completion_tokens.saturating_sub(1) as f64 / gen.decode_steps as f64 } else { 0.0 }
    );
    format!(
        "{{\"loaded_model\":{},\"vocab_size\":{},\"seq_slot_used\":{},\"n_seq_slots\":{},\"swa_full\":{},\"kv_reset_reason\":{},\"pageins\":{},\"footprint_mib\":{:.1},\"peak_footprint_mib\":{:.1},\"wired_mib\":{:.1},\"models_loaded\":{},\"load\":{},\"queue_ms\":{:.1},\"prep_ms\":{:.3},\"admit_order\":{},\"prompt_cache_restored\":{},\"concurrent_at_admit\":{},\"spec\":{},\"trace_id\":{},\"proxy_hops\":0}}",
        json_str(&gen.loaded_model_id),
        gen.vocab_size,
        gen.seq_slot_used,
        gen.n_seq_slots,
        gen.swa_full,
        json_str(gen.kv_reset_reason),
        gen.pageins,
        gen.footprint_mib,
        gen.peak_footprint_mib,
        gen.wired_mib,
        models_loaded,
        load_json,
        gen.queue_ms,
        gen.prep_ms,
        gen.admit_order,
        gen.prompt_cache_restored,
        gen.concurrent_at_admit,
        spec_json,
        gen.trace_id.as_deref().map(json_str).unwrap_or_else(|| "null".to_string())
    )
}

/// v9 : routes `/v1/trace/*` (503 si `--trace off`). `route` = chemin sans chaîne de requête.
fn handle_trace_route(stream: &mut TcpStream, method: &str, route: &str, query: &str, body_str: &str) -> bool {
    let is_trace = route == "/v1/trace" || route.starts_with("/v1/trace/") || route == "/trace" || route.starts_with("/trace/");
    if !is_trace {
        return false;
    }
    let sub = route.trim_start_matches("/v1").trim_start_matches("/trace").trim_matches('/');
    let Some(hub) = trace::hub() else {
        write_json_response(
            stream,
            503,
            "Service Unavailable",
            "{\"error\":{\"message\":\"tracing is disabled (start the server with --trace on|all)\",\"code\":503}}",
        );
        return true;
    };
    // identifiant : `?id=` ou segment de chemin (`/v1/trace/session/<id>`)
    let (sub, path_id) = match sub.split_once('/') {
        Some((a, b)) => (a, Some(url_decode(b))),
        None => (sub, None),
    };
    let body_json = if body_str.trim().is_empty() { JsonVal::Null } else { JsonParser::new(body_str).parse_val().unwrap_or(JsonVal::Null) };
    let id = query_param(query, "id")
        .or(path_id)
        .or_else(|| body_json.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()));
    match (method, sub) {
        ("GET", "live") | ("GET", "stream") | ("GET", "events") => {
            serve_trace_live(stream, hub, id.filter(|s| !s.is_empty()));
        }
        ("GET", "sessions") | ("GET", "") => {
            write_json_response(stream, 200, "OK", &hub.sessions_json());
        }
        // v9.3 : session en mémoire, sinon archive sur disque (relecture sans modèle)
        ("GET", "session") => match id.as_deref().and_then(|i| hub.session_json(i).or_else(|| hub.archive_read(i))) {
            Some(body) => write_json_response(stream, 200, "OK", &body),
            None => write_json_response(
                stream,
                404,
                "Not Found",
                &format!("{{\"error\":{{\"message\":{},\"code\":404}}}}", json_str(&format!("trace session not found: '{}'", id.unwrap_or_default()))),
            ),
        },
        ("DELETE", "session") | ("POST", "delete") | ("DELETE", "sessions") => {
            let mem = id.as_deref().map(|i| hub.delete(i)).unwrap_or(false);
            // `?disk=1` : supprime aussi le fichier d'archive
            let disk = matches!(query_param(query, "disk").as_deref(), Some("1") | Some("true")) && id.as_deref().map(|i| hub.archive_delete(i)).unwrap_or(false);
            let ok = mem || disk;
            write_json_response(stream, if ok { 200 } else { 404 }, if ok { "OK" } else { "Not Found" }, &format!("{{\"deleted\":{},\"memory\":{},\"disk\":{}}}", ok, mem, disk));
        }
        // v9.3 : archive sur disque (liste, archivage immédiat, suppression d'un fichier)
        ("GET", "archive") => {
            write_json_response(stream, 200, "OK", &hub.archive_list_json());
        }
        ("POST", "archive") => match id.as_deref().ok_or_else(|| "missing 'id'".to_string()).and_then(|i| hub.save(i, None)) {
            Ok(p) => write_json_response(stream, 200, "OK", &format!("{{\"saved\":true,\"path\":{}}}", json_str(&p.display().to_string()))),
            Err(e) => write_json_response(stream, 400, "Bad Request", &format!("{{\"error\":{{\"message\":{},\"code\":400}}}}", json_str(&e))),
        },
        ("DELETE", "archive") => {
            let ok = id.as_deref().map(|i| hub.archive_delete(i)).unwrap_or(false);
            write_json_response(stream, if ok { 200 } else { 404 }, if ok { "OK" } else { "Not Found" }, &format!("{{\"deleted\":{}}}", ok));
        }
        ("POST", "clear") | ("DELETE", "") => {
            let n = hub.clear();
            write_json_response(stream, 200, "OK", &format!("{{\"cleared\":{}}}", n));
        }
        ("POST", "save") | ("POST", "export") => {
            let path = body_json.get("path").and_then(|v| v.as_str()).map(|s| s.to_string()).or_else(|| query_param(query, "path"));
            match id.as_deref().ok_or_else(|| "missing 'id'".to_string()).and_then(|i| hub.save(i, path.as_deref())) {
                Ok(p) => write_json_response(stream, 200, "OK", &format!("{{\"saved\":true,\"path\":{}}}", json_str(&p.display().to_string()))),
                Err(e) => write_json_response(stream, 400, "Bad Request", &format!("{{\"error\":{{\"message\":{},\"code\":400}}}}", json_str(&e))),
            }
        }
        ("GET", "stats") => {
            write_json_response(stream, 200, "OK", &hub.stats_json());
        }
        _ => {
            write_json_response(stream, 404, "Not Found", "{\"error\":\"Trace endpoint not found (live, sessions, session?id=, archive, save, clear, stats)\"}");
        }
    }
    true
}

fn handle_client(mut stream: TcpStream, state: Arc<Mutex<ServerState>>) {
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let method = parts[0];
    // v9 : chaîne de requête séparée du chemin (`/v1/trace/session?id=…`)
    let (path, query) = parts[1].split_once('?').unwrap_or((parts[1], ""));

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        if reader.read_exact(&mut body_bytes).is_err() {
            return;
        }
    }
    let body_str = String::from_utf8_lossy(&body_bytes);

    // v9 : interface de visualisation, préflight CORS et routes de trace
    if method == "OPTIONS" {
        let header = format!("HTTP/1.1 204 No Content\r\n{}Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", CORS_HEADERS);
        let _ = stream.write_all(header.as_bytes());
        let _ = stream.flush();
        return;
    }
    if method == "GET" && matches!(path, "/viz/doc" | "/viz/doc/" | "/viz/doc.html" | "/doc" | "/help") {
        write_html_response(&mut stream, VIZ_DOC_HTML);
        return;
    }
    if method == "GET" && matches!(path, "/viz" | "/viz/" | "/viz/index.html" | "/trace/ui" | "/v1/trace/ui") {
        write_html_response(&mut stream, VIZ_HTML);
        return;
    }
    if handle_trace_route(&mut stream, method, path, query, &body_str) {
        return;
    }
    // v9 : experts MoE — métadonnées et résidence en RAM par expert (depuis le GGUF, sans charger le modèle,
    // hors verrou global : une génération en cours n'est pas retardée).
    if method == "GET" && matches!(path, "/v1/experts/residency" | "/experts/residency" | "/v1/experts/info" | "/experts/info") {
        let req_model = query_param(query, "model").unwrap_or_else(|| "gemma4:26b-a4b".to_string());
        let Some(p) = resolve_path_unlocked(&req_model).map(|p| fs::canonicalize(&p).unwrap_or(p)) else {
            write_json_response(&mut stream, 404, "Not Found", &format!("{{\"error\":{{\"message\":{},\"code\":404}}}}", json_str(&format!("Model not found: '{}'", req_model))));
            return;
        };
        let res = if path.ends_with("/info") {
            gguf_scan(&p).map_err(|e| format!("GGUF parse: {}", e)).and_then(|s| {
                moe_info_from_scan(&s)
                    .map(|m| format!("{{\"model\":{},\"path\":{},\"moe\":{}}}", json_str(&req_model), json_str(&p.to_string_lossy()), m.json()))
                    .ok_or_else(|| format!("'{}' is not a MoE model (no *_exps tensors)", req_model))
            })
        } else {
            expert_residency_json(&req_model, &p)
        };
        match res {
            Ok(body) => write_json_response(&mut stream, 200, "OK", &body),
            Err(e) => write_json_response(&mut stream, 400, "Bad Request", &format!("{{\"error\":{{\"message\":{},\"code\":400}}}}", json_str(&e))),
        }
        return;
    }

    match (method, path) {
        ("GET", "/health") | ("GET", "/v1/health") => {
            write_json_response(
                &mut stream,
                200,
                "OK",
                "{\"status\":\"ok\",\"engine\":\"llamaserver.rust\",\"version\":\"1.7.0-v9\"}",
            );
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let guard = match state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let mut models_json = String::from("{\"object\":\"list\",\"data\":[");
            let mut seen = Vec::new();
            for (alias, path) in &guard.model_aliases {
                if !alias.ends_with(".gguf") && !seen.contains(alias) {
                    seen.push(alias.clone());
                    if seen.len() > 1 {
                        models_json.push(',');
                    }
                    models_json.push_str(&format!(
                        "{{\"id\":{},\"object\":\"model\",\"owned_by\":\"llamaserver.rust\",\"path\":{}}}",
                        json_str(alias),
                        json_str(&path.to_string_lossy())
                    ));
                }
            }
            models_json.push_str("]}");
            drop(guard);
            write_json_response(&mut stream, 200, "OK", &models_json);
        }
        ("POST", "/apply-template") => {
            let mut parser = JsonParser::new(&body_str);
            let req_json = match parser.parse_val() {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":{}}}", json_str(&e)),
                    );
                    return;
                }
            };
            let req_model = req_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("gemma4:26b-a4b");
            let messages = extract_messages(&req_json);
            let guard = match state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let gguf_path = guard
                .resolve_path(req_model)
                .unwrap_or_else(|| PathBuf::from(req_model));
            let family = detect_model_family(req_model, &gguf_path, "");
            let prompt = format_chat_prompt(family, &messages, guard.cfg.reasoning_on, false);
            drop(guard);
            write_json_response(
                &mut stream,
                200,
                "OK",
                &format!("{{\"prompt\":{}}}", json_str(&prompt)),
            );
        }
        ("POST", "/tokenize") | ("POST", "/v1/tokenize") => {
            let mut parser = JsonParser::new(&body_str);
            let req_json = match parser.parse_val() {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":{}}}", json_str(&e)),
                    );
                    return;
                }
            };
            let req_model = req_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("gemma4:26b-a4b");
            let content = req_json
                .get("content")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let add_special = req_json
                .get("add_special")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let parse_special = req_json
                .get("parse_special")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            // Tokenisation dans le thread HTTP (vocabulaire en lecture seule), sans attendre le moteur.
            match acquire_model(&state, req_model, false) {
                Ok(acq) => {
                    let toks = tokenize_with(acq.model_addr as *const c_void, content, add_special, parse_special);
                    drop(acq);
                    let toks_str: Vec<String> = toks.iter().map(|t| t.to_string()).collect();
                    write_json_response(
                        &mut stream,
                        200,
                        "OK",
                        &format!("{{\"tokens\":[{}]}}", toks_str.join(",")),
                    );
                }
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &format!("{{\"error\":{}}}", json_str(&e)),
                    );
                }
            }
        }
        ("POST", "/detokenize") | ("POST", "/v1/detokenize") => {
            let mut parser = JsonParser::new(&body_str);
            let req_json = match parser.parse_val() {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":{}}}", json_str(&e)),
                    );
                    return;
                }
            };
            let req_model = req_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("gemma4:26b-a4b");
            let mut token_ids = Vec::new();
            if let Some(arr) = req_json.get("tokens").and_then(|v| v.as_arr()) {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        token_ids.push(id as i32);
                    }
                }
            }
            match acquire_model(&state, req_model, false) {
                Ok(acq) => {
                    let mut bytes = Vec::with_capacity(token_ids.len() * 4);
                    for tid in token_ids {
                        bytes.extend_from_slice(&token_piece_with(acq.model_addr as *const c_void, tid, true));
                    }
                    drop(acq);
                    let text = String::from_utf8_lossy(&bytes).into_owned();
                    write_json_response(
                        &mut stream,
                        200,
                        "OK",
                        &format!("{{\"content\":{}}}", json_str(&text)),
                    );
                }
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        500,
                        "Internal Server Error",
                        &format!("{{\"error\":{}}}", json_str(&e)),
                    );
                }
            }
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            let mut parser = JsonParser::new(&body_str);
            let req_json = match parser.parse_val() {
                Ok(v) => v,
                Err(e) => {
                    write_json_response(
                        &mut stream,
                        400,
                        "Bad Request",
                        &format!("{{\"error\":{{\"message\":{}}}}}", json_str(&e)),
                    );
                    return;
                }
            };

            let req_model = req_json
                .get("model")
                .and_then(|v| v.as_str())
                .unwrap_or("gemma4:26b-a4b")
                .to_string();
            let is_stream = req_json
                .get("stream")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);

            // Soumission au moteur du modèle (thread dédié, batching continu entre slots). Nouvel essai si
            // le moteur s'est arrêté entre la résolution et l'envoi (éviction concurrente).
            // v6 (point 5) : préparation de la requête (application du template de chat + tokenisation sur le
            // vocabulaire en lecture seule `llama_model*`) effectuée dans le thread HTTP après `acquire_model`
            // (le garde `_inflight` empêche toute éviction concurrente pendant `prepare_in_http`).
            let mut attempt = 0;
            let (mut acq, rrx, first) = loop {
                attempt += 1;
                let acq = match acquire_model(&state, &req_model, true) {
                    Ok(a) => a,
                    Err(e) => {
                        write_json_response(
                            &mut stream,
                            500,
                            "Internal Server Error",
                            &format!("{{\"error\":{{\"message\":{}}}}}", json_str(&e)),
                        );
                        return;
                    }
                };
                let prep = match engine::prepare_in_http(
                    acq.model_addr as *const c_void,
                    acq.family,
                    acq.n_ctx,
                    acq.reasoning_default,
                    acq.use_ckpt,
                    acq.spec_default,
                    acq.spec_capacity,
                    &req_json,
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        let code = chat_error_code(&e);
                        write_json_response(
                            &mut stream,
                            code,
                            status_text(code),
                            &format!("{{\"error\":{{\"message\":{},\"code\":{}}}}}", json_str(&e), code),
                        );
                        return;
                    }
                };
                let (rtx, rrx) = std::sync::mpsc::channel::<JobEvent>();
                let job = Job {
                    kind: JobKind::Chat {
                        prep: Box::new(prep),
                        stream: is_stream,
                    },
                    reply: Some(rtx),
                    enqueued: Instant::now(),
                };
                let retry_err = if acq.tx.send(job).is_err() {
                    "engine stopped (model evicted)".to_string()
                } else {
                    let r = rrx.recv();
                    match r {
                        Ok(JobEvent::Done(Err(e))) if e.starts_with("model unloaded") => e,
                        Ok(first) => break (acq, rrx, first),
                        Err(_) => "engine dropped the request".to_string(),
                    }
                };
                if attempt >= 3 {
                    write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &format!("{{\"error\":{{\"message\":{},\"code\":503}}}}", json_str(&retry_err)),
                    );
                    return;
                }
            };
            let models_loaded = acq.models_loaded;
            let load_report = acq.load_report.take();
            let created_ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let cmpl_id = format!(
                "chatcmpl-rs-{}",
                REQ_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            );

            if is_stream {
                let mut headers_sent = false;
                let mut ev = first;
                loop {
                    match ev {
                        JobEvent::Started => {
                            let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                            if stream.write_all(header.as_bytes()).is_err() {
                                return; // rrx abandonné => le moteur annule la séquence
                            }
                            let _ = stream.flush();
                            headers_sent = true;
                        }
                        JobEvent::Delta { text, logprobs } => {
                            // v8 : `delta.content` absent quand le pas n'a produit qu'une frontière UTF-8 ; `logprobs`
                            // (format OpenAI `choices[0].logprobs.content[]`) présent dès que la requête les demande.
                            let delta_json = if text.is_empty() { "{}".to_string() } else { format!("{{\"content\":{}}}", json_str(&text)) };
                            let chunk_json = format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":null,\"logprobs\":{}}}]}}\n\n",
                                json_str(&cmpl_id),
                                created_ts,
                                json_str(&req_model),
                                delta_json,
                                logprobs_json(&logprobs)
                            );
                            if stream.write_all(chunk_json.as_bytes()).is_err() {
                                return; // client parti : le prochain envoi du moteur échoue et libère le slot
                            }
                            let _ = stream.flush();
                        }
                        JobEvent::Done(Ok(gen)) => {
                            if !headers_sent {
                                let header = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                                let _ = stream.write_all(header.as_bytes());
                            }
                            let load_json = load_report_json(&load_report);
                            let final_chunk = format!(
                                "data: {{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}],\"timings\":{{\"cache_n\":{},\"prompt_n\":{},\"prompt_ms\":{:.3},\"predicted_n\":{},\"predicted_ms\":{:.3}}},\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}},\"uspace\":{},\"early_stop_reason\":{},\"rust_engine\":{}}}\n\ndata: [DONE]\n\n",
                                json_str(&cmpl_id),
                                created_ts,
                                json_str(&req_model),
                                json_str(&gen.finish_reason),
                                gen.cached_tokens,
                                gen.evaluated_prompt_tokens,
                                gen.prompt_ms,
                                gen.completion_tokens,
                                gen.predicted_ms,
                                gen.prompt_tokens,
                                gen.completion_tokens,
                                gen.prompt_tokens + gen.completion_tokens,
                                gen.uspace_json.as_deref().unwrap_or("null"),
                                gen.early_stop_reason.map(json_str).unwrap_or_else(|| "null".to_string()),
                                rust_engine_json(&gen, models_loaded, &load_json)
                            );
                            let _ = stream.write_all(final_chunk.as_bytes());
                            let _ = stream.flush();
                            return;
                        }
                        JobEvent::Done(Err(e)) => {
                            let code = chat_error_code(&e);
                            if headers_sent {
                                let _ = stream.write_all(
                                    format!(
                                        "data: {{\"error\":{{\"message\":{},\"code\":{}}}}}\n\ndata: [DONE]\n\n",
                                        json_str(&e),
                                        code
                                    )
                                    .as_bytes(),
                                );
                                let _ = stream.flush();
                            } else {
                                write_json_response(
                                    &mut stream,
                                    code,
                                    status_text(code),
                                    &format!("{{\"error\":{{\"message\":{},\"code\":{}}}}}", json_str(&e), code),
                                );
                            }
                            return;
                        }
                    }
                    ev = match rrx.recv() {
                        Ok(e) => e,
                        Err(_) => return,
                    };
                }
            }

            // Non-stream : attente de l'événement final
            let mut ev = first;
            let res = loop {
                if let JobEvent::Done(r) = ev {
                    break r;
                }
                ev = match rrx.recv() {
                    Ok(e) => e,
                    Err(_) => break Err("engine dropped the request".to_string()),
                };
            };
            drop(acq);

            match res {
                Ok(gen) => {
                    let prompt_per_sec = if gen.prompt_ms > 0.0 {
                        (gen.evaluated_prompt_tokens as f64) / (gen.prompt_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let pred_per_sec = if gen.predicted_ms > 0.0 {
                        (gen.completion_tokens as f64) / (gen.predicted_ms / 1000.0)
                    } else {
                        0.0
                    };
                    let logprobs_field = logprobs_json(&gen.logprobs);
                    let load_json = load_report_json(&load_report);
                    let resp_body = format!(
                        "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":{},\"logprobs\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}},\"timings\":{{\"cache_n\":{},\"prompt_n\":{},\"prompt_ms\":{:.3},\"prompt_per_second\":{:.2},\"predicted_n\":{},\"predicted_ms\":{:.3},\"predicted_per_second\":{:.2}}},\"uspace\":{},\"early_stop_reason\":{},\"rust_engine\":{}}}",
                        json_str(&cmpl_id),
                        created_ts,
                        json_str(&req_model),
                        json_str(&gen.content),
                        json_str(&gen.finish_reason),
                        logprobs_field,
                        gen.prompt_tokens,
                        gen.completion_tokens,
                        gen.prompt_tokens + gen.completion_tokens,
                        gen.cached_tokens,
                        gen.cached_tokens,
                        gen.evaluated_prompt_tokens,
                        gen.prompt_ms,
                        prompt_per_sec,
                        gen.completion_tokens,
                        gen.predicted_ms,
                        pred_per_sec,
                        gen.uspace_json.as_deref().unwrap_or("null"),
                        gen.early_stop_reason.map(json_str).unwrap_or_else(|| "null".to_string()),
                        rust_engine_json(&gen, models_loaded, &load_json)
                    );
                    write_json_response(&mut stream, 200, "OK", &resp_body);
                }
                Err(e) => {
                    let code = chat_error_code(&e);
                    write_json_response(
                        &mut stream,
                        code,
                        status_text(code),
                        &format!("{{\"error\":{{\"message\":{},\"code\":{}}}}}", json_str(&e), code),
                    );
                }
            }
        }
        ("GET", "/v1/engine") | ("GET", "/engine") | ("GET", "/stats") => {
            let guard = match state.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let body = guard.engine_json();
            drop(guard);
            write_json_response(&mut stream, 200, "OK", &body);
        }
        ("POST", "/v1/prefetch") | ("POST", "/prefetch") => {
            // Préchauffe le cache de pages pour le PROCHAIN modèle sans prendre le verrou pendant l'E/S
            // (le modèle courant continue de servir). {"model": "...", "wait": false}
            let mut parser = JsonParser::new(&body_str);
            let req_json = parser.parse_val().unwrap_or(JsonVal::Null);
            let req_model = req_json.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
            let wait = req_json.get("wait").and_then(|v| v.as_bool()).unwrap_or(false);
            let threads = req_json.get("threads").and_then(|v| v.as_i64()).unwrap_or(4).clamp(1, 16) as usize;
            // Résolution SANS le verrou global : une génération en cours ne doit pas retarder le préchargement.
            let path = resolve_path_unlocked(&req_model);
            let Some(path) = path else {
                write_json_response(
                    &mut stream,
                    404,
                    "Not Found",
                    &format!("{{\"error\":{}}}", json_str(&format!("Model not found: '{}'", req_model))),
                );
                return;
            };
            let resident_before = file_resident_fraction(&path);
            if wait {
                match prefetch_file(&path, threads) {
                    Ok((bytes, ms)) => {
                        let resident_after = file_resident_fraction(&path);
                        write_json_response(
                            &mut stream,
                            200,
                            "OK",
                            &format!(
                                "{{\"status\":\"done\",\"path\":{},\"bytes\":{},\"ms\":{:.1},\"gib_per_s\":{:.2},\"resident_before\":{},\"resident_after\":{}}}",
                                json_str(&path.to_string_lossy()),
                                bytes,
                                ms,
                                (bytes as f64 / (1u64 << 30) as f64) / (ms / 1000.0).max(1e-6),
                                resident_before.map(|f| format!("{:.4}", f)).unwrap_or_else(|| "null".to_string()),
                                resident_after.map(|f| format!("{:.4}", f)).unwrap_or_else(|| "null".to_string())
                            ),
                        );
                    }
                    Err(e) => {
                        write_json_response(&mut stream, 500, "Internal Server Error", &format!("{{\"error\":{}}}", json_str(&e)));
                    }
                }
            } else {
                let p2 = path.clone();
                thread::spawn(move || {
                    if let Ok((bytes, ms)) = prefetch_file(&p2, threads) {
                        eprintln!(
                            "[llamaserver.rust] prefetch {} : {:.0} MiB in {:.0} ms ({:.2} GiB/s)",
                            p2.display(),
                            bytes as f64 / MIB,
                            ms,
                            (bytes as f64 / (1u64 << 30) as f64) / (ms / 1000.0).max(1e-6)
                        );
                    }
                });
                write_json_response(
                    &mut stream,
                    202,
                    "Accepted",
                    &format!(
                        "{{\"status\":\"started\",\"path\":{},\"resident_before\":{}}}",
                        json_str(&path.to_string_lossy()),
                        resident_before.map(|f| format!("{:.4}", f)).unwrap_or_else(|| "null".to_string())
                    ),
                );
            }
        }
        _ => {
            write_json_response(
                &mut stream,
                404,
                "Not Found",
                "{\"error\":\"Endpoint not found\"}",
            );
        }
    }
}

fn parse_on_off(args: &[String], i: &mut usize, default_when_bare: bool) -> bool {
    if *i + 1 < args.len() && !args[*i + 1].starts_with('-') {
        let v = args[*i + 1].to_ascii_lowercase();
        *i += 2;
        !(v == "off" || v == "0" || v == "false" || v == "no")
    } else {
        *i += 1;
        default_when_bare
    }
}

fn parse_cli() -> ServerConfig {
    let args: Vec<String> = env::args().collect();
    let mut budget_mib: Option<u64> = None;
    let mut cfg = ServerConfig {
        host: "127.0.0.1".to_string(),
        port: 8088,
        models_dir: PathBuf::from("models/gguf"),
        models_max: 1,
        single_model_path: None,
        single_model_alias: None,
        n_gpu_layers: 99,
        n_ctx: 8192,
        n_threads: 8,
        n_threads_batch: 8,
        flash_attn: true,
        kv_q8: true,
        reasoning_on: false,
        preload_model: env::var("LLAMA_RS_PRELOAD").ok(),
        quiet: true,
        n_parallel: 1,
        swa_full: false,
        use_mmap: true,
        use_mlock: false,
        direct_io: false,
        repack: false,
        tensor_overrides: None,
        mlock_hot: false,
        budget_bytes: 0,
        cache_ram_bytes: 2048 * 1024 * 1024,
        cache_min_tokens: 256,
        ctx_checkpoints: 8,
        spec: SpecParams::defaults(SpecType::Off),
        spec_reserve: 0,
        // --- v7 : défauts llama.cpp ; la résidence Metal respecte un GGML_METAL_NO_RESIDENCY déjà posé ---
        n_batch: 2048,
        n_ubatch: 512,
        prefill_chunk: 512,
        metal_residency: env::var_os("GGML_METAL_NO_RESIDENCY").is_none(),
        residency_keep_alive_s: env::var("GGML_METAL_RESIDENCY_KEEP_ALIVE_S").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        // --- v8 : U-Space natif activé (base en cache disque après le premier chargement) ---
        uspace: !matches!(env::var("LLAMA_USPACE").as_deref(), Ok("0") | Ok("off") | Ok("false")),
        uspace_cache_dir: env::var_os("LLAMA_USPACE_CACHE_DIR").map(PathBuf::from),
        // --- v9 : trace visuelle des états (capture à la demande par défaut ; LLAMA_TRACE=off|on|all) ---
        trace_mode: env::var("LLAMA_TRACE").ok().and_then(|v| TraceMode::parse(&v)).unwrap_or(TraceMode::OnDemand),
        trace_sessions: 32,
        trace_events: 16_384,
        trace_mib: 96,
        trace_dir: env::var_os("LLAMA_TRACE_DIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("output/traces/llama_server_rs")),
        trace_persist: !matches!(env::var("LLAMA_TRACE_PERSIST").as_deref(), Ok("0") | Ok("off") | Ok("false") | Ok("no")),
        viewer: matches!(env::var("LLAMA_VIEWER").as_deref(), Ok("1") | Ok("on") | Ok("true")),
        trace_experts: !matches!(env::var("LLAMA_TRACE_EXPERTS").as_deref(), Ok("0") | Ok("off") | Ok("false")),
        trace_experts_keep: 8,
    };
    // Défaut via l'environnement (même convention que local_llm_adk/inference/llama_server_manager.py) ;
    // --spec-type sur la ligne de commande l'emporte.
    if let Ok(v) = env::var("LLAMA_SPEC_TYPE") {
        if let Some(k) = parse_spec_type(&v) {
            cfg.spec.kind = k;
        }
    } else if matches!(env::var("LLAMA_SPEC_DEFAULT").as_deref(), Ok("1") | Ok("true") | Ok("yes") | Ok("on")) {
        cfg.spec.kind = SpecType::NgramSimple;
    }

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                cfg.host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                cfg.port = args[i + 1].parse().unwrap_or(8088);
                i += 2;
            }
            "--models-dir" if i + 1 < args.len() => {
                cfg.models_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--models-max" if i + 1 < args.len() => {
                cfg.models_max = args[i + 1].parse().unwrap_or(1);
                i += 2;
            }
            "-m" | "--model" if i + 1 < args.len() => {
                cfg.single_model_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--hf-repo" if i + 1 < args.len() => {
                let repo = &args[i + 1];
                if repo.contains("gemma-4") || repo.contains("gemma4") {
                    cfg.single_model_path = discover_gemma4_hf_blob();
                }
                i += 2;
            }
            "--alias" | "-a" if i + 1 < args.len() => {
                cfg.single_model_alias = Some(args[i + 1].clone());
                i += 2;
            }
            "-ngl" | "--n-gpu-layers" if i + 1 < args.len() => {
                cfg.n_gpu_layers = args[i + 1].parse().unwrap_or(99);
                i += 2;
            }
            "-c" | "--ctx-size" if i + 1 < args.len() => {
                cfg.n_ctx = args[i + 1].parse().unwrap_or(8192);
                i += 2;
            }
            "-t" | "--threads" if i + 1 < args.len() => {
                cfg.n_threads = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "-tb" | "--threads-batch" if i + 1 < args.len() => {
                cfg.n_threads_batch = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "-fa" | "--flash-attn" => {
                cfg.flash_attn = parse_on_off(&args, &mut i, true);
            }
            "-ctk" if i + 1 < args.len() => {
                cfg.kv_q8 = args[i + 1].contains("q8");
                i += 2;
            }
            "-ctv" if i + 1 < args.len() => {
                cfg.kv_q8 = args[i + 1].contains("q8");
                i += 2;
            }
            "--reasoning" if i + 1 < args.len() => {
                cfg.reasoning_on = args[i + 1] == "on";
                i += 2;
            }
            "--preload" if i + 1 < args.len() => {
                cfg.preload_model = Some(args[i + 1].clone());
                i += 2;
            }
            "--verbose" | "-v" => {
                cfg.quiet = false;
                i += 1;
            }
            // --- Phase 0 ---
            "-np" | "--parallel" if i + 1 < args.len() => {
                let n: i64 = args[i + 1].parse().unwrap_or(1);
                cfg.n_parallel = if n <= 0 { 1 } else { (n as usize).min(MAX_SEQ_SLOTS) };
                i += 2;
            }
            "--swa-full" => {
                cfg.swa_full = parse_on_off(&args, &mut i, true);
            }
            "--no-swa-full" => {
                cfg.swa_full = false;
                i += 1;
            }
            "--mlock" => {
                cfg.use_mlock = true;
                i += 1;
            }
            "--no-mmap" => {
                cfg.use_mmap = false;
                i += 1;
            }
            "-dio" | "--direct-io" => {
                cfg.direct_io = true;
                i += 1;
            }
            "-ndio" | "--no-direct-io" => {
                cfg.direct_io = false;
                i += 1;
            }
            "-ot" | "--override-tensor" if i + 1 < args.len() => {
                let v = args[i + 1].clone();
                cfg.tensor_overrides = Some(match cfg.tensor_overrides.take() {
                    Some(prev) => format!("{},{}", prev, v),
                    None => v,
                });
                i += 2;
            }
            "--repack" => {
                cfg.repack = parse_on_off(&args, &mut i, true);
            }
            "--no-repack" => {
                cfg.repack = false;
                i += 1;
            }
            "--mlock-hot" => {
                cfg.mlock_hot = true;
                i += 1;
            }
            "--mem-budget-mib" if i + 1 < args.len() => {
                budget_mib = args[i + 1].parse().ok();
                i += 2;
            }
            // --- v4 ---
            "-cram" | "--cache-ram" if i + 1 < args.len() => {
                let v: i64 = args[i + 1].parse().unwrap_or(2048);
                // convention llama-server : 0 = désactivé, -1 = sans limite (plafonné ici à 8 GiB)
                let mib: usize = if v < 0 { 8192 } else { v as usize };
                cfg.cache_ram_bytes = mib * 1024 * 1024;
                i += 2;
            }
            "--cache-min-tokens" if i + 1 < args.len() => {
                cfg.cache_min_tokens = args[i + 1].parse().unwrap_or(256);
                i += 2;
            }
            "-ctxcp" | "--ctx-checkpoints" | "--swa-checkpoints" if i + 1 < args.len() => {
                cfg.ctx_checkpoints = args[i + 1].parse().unwrap_or(8);
                i += 2;
            }
            "--cpu-moe" | "-cmoe" => {
                eprintln!("[llamaserver.rust] --cpu-moe ignoré : sur Apple Silicon (mémoire unifiée) les experts sur CPU décodent 26,8-30,9 t/s contre 49,6 t/s sur Metal (mesuré) ; utiliser -ot explicitement si voulu");
                i += 1;
            }
            "--n-cpu-moe" | "-ncmoe" if i + 1 < args.len() => {
                eprintln!("[llamaserver.rust] --n-cpu-moe {} ignoré (voir --cpu-moe)", args[i + 1]);
                i += 2;
            }
            // --- v5 : décodage spéculatif n-gram (mêmes options que llama-server) ---
            "--spec-type" if i + 1 < args.len() => {
                match parse_spec_type(&args[i + 1]) {
                    Some(k) => cfg.spec.kind = k,
                    None => {
                        eprintln!(
                            "[llamaserver.rust] --spec-type {} non pris en charge (types n-gram uniquement : ngram-simple, ngram-map-k, ngram-mod) ; décodage spéculatif désactivé",
                            args[i + 1]
                        );
                        cfg.spec.kind = SpecType::Off;
                    }
                }
                i += 2;
            }
            "--spec-ngram-simple-size-n" | "--spec-ngram-map-k-size-n" | "--spec-ngram-size-n" if i + 1 < args.len() => {
                cfg.spec.size_n = args[i + 1].parse::<usize>().unwrap_or(12).clamp(1, 1024);
                i += 2;
            }
            "--spec-ngram-simple-size-m" | "--spec-ngram-map-k-size-m" | "--spec-ngram-size-m" if i + 1 < args.len() => {
                cfg.spec.size_m = args[i + 1].parse::<usize>().unwrap_or(48).clamp(1, 1024);
                i += 2;
            }
            "--spec-ngram-simple-min-hits" | "--spec-ngram-map-k-min-hits" if i + 1 < args.len() => {
                cfg.spec.min_hits = args[i + 1].parse::<usize>().unwrap_or(1).max(1);
                i += 2;
            }
            "--spec-ngram-mod-n-match" if i + 1 < args.len() => {
                cfg.spec.mod_n_match = args[i + 1].parse::<usize>().unwrap_or(24).clamp(1, 1024);
                i += 2;
            }
            "--spec-ngram-mod-n-max" if i + 1 < args.len() => {
                cfg.spec.mod_n_max = args[i + 1].parse::<usize>().unwrap_or(64).clamp(1, 1024);
                i += 2;
            }
            "--spec-ngram-mod-n-min" if i + 1 < args.len() => {
                cfg.spec.mod_n_min = args[i + 1].parse::<usize>().unwrap_or(48).min(1024);
                i += 2;
            }
            "--draft-max" | "--draft" | "--draft-n" | "--spec-draft-n-max" if i + 1 < args.len() => {
                cfg.spec.n_max_cap = args[i + 1].parse::<usize>().unwrap_or(0).min(1024);
                i += 2;
            }
            "--draft-min" | "--draft-n-min" | "--spec-draft-n-min" if i + 1 < args.len() => {
                cfg.spec.n_min = args[i + 1].parse::<usize>().unwrap_or(0).min(1024);
                i += 2;
            }
            "--spec-reserve" if i + 1 < args.len() => {
                cfg.spec_reserve = args[i + 1].parse::<usize>().unwrap_or(0).min(1024);
                i += 2;
            }
            // --- v7 : tailles de batch (même orthographe que llama-server), résidence Metal (option 1) ---
            "-b" | "--batch-size" if i + 1 < args.len() => {
                cfg.n_batch = args[i + 1].parse::<u32>().unwrap_or(2048).clamp(32, 1 << 16);
                i += 2;
            }
            "-ub" | "--ubatch-size" if i + 1 < args.len() => {
                cfg.n_ubatch = args[i + 1].parse::<u32>().unwrap_or(512).clamp(32, 1 << 16);
                i += 2;
            }
            "--prefill-chunk" if i + 1 < args.len() => {
                cfg.prefill_chunk = args[i + 1].parse::<usize>().unwrap_or(512).clamp(32, 1 << 16);
                i += 2;
            }
            "--metal-residency" => {
                cfg.metal_residency = parse_on_off(&args, &mut i, true);
            }
            "--no-metal-residency" => {
                cfg.metal_residency = false;
                i += 1;
            }
            "--metal-residency-keep-alive" if i + 1 < args.len() => {
                cfg.residency_keep_alive_s = args[i + 1].parse::<i32>().unwrap_or(0).clamp(0, 86_400);
                i += 2;
            }
            // Mode « experts paresseux » : chemin chaud (attention, tête, FFN dense) épinglé par mlock, experts
            // (pages mmap) évincables par macOS sous pression mémoire, rechargés par fautes de page.
            "--lazy-experts" => {
                cfg.metal_residency = false;
                cfg.mlock_hot = true;
                i += 1;
            }
            // v8 : U-Space natif
            "--uspace" => {
                cfg.uspace = parse_on_off(&args, &mut i, true);
            }
            "--no-uspace" => {
                cfg.uspace = false;
                i += 1;
            }
            "--uspace-cache-dir" if i + 1 < args.len() => {
                cfg.uspace_cache_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            // v9 : trace visuelle des états
            "--trace" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    match TraceMode::parse(&args[i + 1]) {
                        Some(m) => cfg.trace_mode = m,
                        None => eprintln!("[llamaserver.rust] --trace {} inconnu (off|on|all) ; valeur ignorée", args[i + 1]),
                    }
                    i += 2;
                } else {
                    cfg.trace_mode = TraceMode::OnDemand;
                    i += 1;
                }
            }
            "--no-trace" => {
                cfg.trace_mode = TraceMode::Off;
                i += 1;
            }
            "--trace-all" => {
                cfg.trace_mode = TraceMode::All;
                i += 1;
            }
            "--trace-sessions" if i + 1 < args.len() => {
                cfg.trace_sessions = args[i + 1].parse::<usize>().unwrap_or(32).clamp(1, 4096);
                i += 2;
            }
            "--trace-events" if i + 1 < args.len() => {
                cfg.trace_events = args[i + 1].parse::<usize>().unwrap_or(16_384).clamp(64, 1 << 22);
                i += 2;
            }
            "--trace-mib" if i + 1 < args.len() => {
                cfg.trace_mib = args[i + 1].parse::<usize>().unwrap_or(96).clamp(1, 65_536);
                i += 2;
            }
            "--trace-persist" if i + 1 < args.len() => {
                cfg.trace_persist = !matches!(args[i + 1].as_str(), "0" | "off" | "false" | "no");
                i += 2;
            }
            "--no-trace-persist" => {
                cfg.trace_persist = false;
                i += 1;
            }
            "--viewer" | "--replay-only" => {
                cfg.viewer = true;
                i += 1;
            }
            "--trace-dir" if i + 1 < args.len() => {
                cfg.trace_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--trace-experts" => {
                cfg.trace_experts = parse_on_off(&args, &mut i, true);
            }
            "--no-trace-experts" => {
                cfg.trace_experts = false;
                i += 1;
            }
            "--trace-experts-keep" if i + 1 < args.len() => {
                cfg.trace_experts_keep = args[i + 1].parse::<usize>().unwrap_or(8).clamp(1, 32);
                i += 2;
            }
            // Ignored compatibility flags from llama-server.cpp (with a value)
            "--models-preset" | "--chat-template-file" | "--reasoning-format" | "--reasoning-budget"
                if i + 1 < args.len() =>
            {
                i += 2;
            }
            "--jinja" => {
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }
    let hw = unsafe { rs_hw_memsize() };
    cfg.budget_bytes = match budget_mib {
        Some(m) if m > 0 => m * 1024 * 1024,
        _ => {
            if hw > 0 {
                hw / 10 * 6
            } else {
                24u64 << 30
            }
        }
    };
    cfg
}

fn main() {
    let cfg = parse_cli();
    unsafe {
        // v7 : la résidence Metal doit être décidée avant le premier accès au registre ggml (ici).
        rs_llama_init_backend(
            if cfg.quiet { 1 } else { 0 },
            if cfg.metal_residency { 1 } else { 0 },
            cfg.residency_keep_alive_s,
        );
    }

    // v9.3 : en mode --viewer, aucun modèle n'est découvert (ni répertoire, ni cache HF) : relecture de l'archive seulement.
    let aliases = if cfg.viewer {
        HashMap::new()
    } else {
        build_model_aliases(
            &cfg.models_dir,
            &cfg.single_model_path,
            &cfg.single_model_alias,
        )
    };
    let _ = RESOLVER.set(Resolver {
        model_aliases: aliases.clone(),
        models_dir: cfg.models_dir.clone(),
        single_model_path: cfg.single_model_path.clone(),
    });
    // v9 : concentrateur de trace (sessions bornées, abonnés SSE) ; inactif avec --trace off.
    trace::init(cfg.trace_mode, cfg.trace_sessions, cfg.trace_events, cfg.trace_mib << 20, cfg.trace_dir.clone(), cfg.trace_persist);

    let n_aliases = aliases.len();
    let state = ServerState {
        cfg: cfg.clone(),
        loaded: Vec::new(),
        model_aliases: aliases,
        tick: 0,
        loads: 0,
        evictions: 0,
        loading: Vec::new(),
        stopping: Vec::new(),
        mem: Arc::new(MemBudget::new(cfg.budget_bytes)),
        known_overhead: HashMap::new(),
        load_waits: 0,
        cache_trims_for_load: 0,
        max_concurrent_loads: 0,
    };
    let shared_state = Arc::new(Mutex::new(state));

    let preload = if cfg.viewer { None } else { cfg.preload_model.clone() }.or_else(|| {
        cfg.single_model_path.as_ref().map(|single_path| {
            cfg.single_model_alias.clone().unwrap_or_else(|| single_path.to_string_lossy().into_owned())
        })
    });
    if let Some(name) = preload {
        // le rapport de chargement reste en attente pour la première requête (comme la v4)
        match acquire_model(&shared_state, &name, false) {
            Ok(acq) => drop(acq),
            Err(e) => eprintln!("[llamaserver.rust] preload '{}' failed: {}", name, e),
        }
    }

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("[llamaserver.rust] Failed to bind {}: {}", addr, e);
        std::process::exit(1);
    });

    let mut gpu_free = 0u64;
    let mut gpu_total = 0u64;
    unsafe {
        rs_gpu_memory(&mut gpu_free, &mut gpu_total);
    }
    eprintln!(
        "[llamaserver.rust] v9 listening on http://{} ({}models_dir={}, aliases={}, n_ctx={}, n_batch={}, n_ubatch={}, prefill_chunk={}, seq_slots={} [batching continu + prefill FIFO + prep HTTP], engine=1 thread/modèle, chargement non bloquant, cache_ram={} MiB (min {} tokens), ctx_checkpoints={}, swa_full={}, models_max={}, budget={:.0} MiB (caches compris), spec={} (max_draft={}, reserve/slot={}), gpu_working_set={:.0} MiB, metal_residency={} (keep_alive={}s), mmap={}, mlock={}, mlock_hot={}, direct_io={}, repack={}, overrides={:?}, uspace={}, trace={} [viz: http://{}/viz, sessions={}, events/session={}, {} MiB])",
        addr,
        if cfg.viewer { "VIEWER (relecture seule), " } else { "" },
        cfg.models_dir.display(),
        n_aliases,
        cfg.n_ctx,
        cfg.n_batch,
        cfg.n_ubatch,
        cfg.prefill_chunk,
        cfg.n_parallel,
        cfg.cache_ram_bytes / (1024 * 1024),
        cfg.cache_min_tokens,
        cfg.ctx_checkpoints,
        cfg.swa_full,
        cfg.models_max,
        cfg.budget_bytes as f64 / MIB,
        cfg.spec.kind.name(),
        cfg.spec.max_draft(),
        cfg.spec_capacity_per_seq(),
        gpu_total as f64 / MIB,
        if cfg.metal_residency { "on" } else { "off" },
        if cfg.residency_keep_alive_s > 0 { cfg.residency_keep_alive_s } else { 180 },
        cfg.use_mmap,
        cfg.use_mlock,
        cfg.mlock_hot,
        cfg.direct_io,
        cfg.repack,
        cfg.tensor_overrides,
        if cfg.uspace { "on" } else { "off" },
        cfg.trace_mode.name(),
        addr,
        cfg.trace_sessions,
        cfg.trace_events,
        cfg.trace_mib
    );

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let st = Arc::clone(&shared_state);
                thread::spawn(move || {
                    handle_client(stream, st);
                });
            }
            Err(e) => {
                eprintln!("[llamaserver.rust] Accept error: {}", e);
            }
        }
    }
}
