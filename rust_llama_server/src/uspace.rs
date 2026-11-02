//! U-Space natif (v8) — signaux d'incertitude U-Space / U-Lens (Braun et al., 2026) calculés dans le moteur.
//!
//! Réplique, token par token, les formules de `local_llm_adk/inference/uspace_signals.py` (source de vérité
//! Python, seuils calibrés le 2026-10-24) à partir des `top_ids` / `top_logprobs` que le sampler vient de
//! produire (encore en cache L1), au lieu de sérialiser 20 candidats par token en JSON et de les recalculer
//! en Python à chaque point de contrôle :
//!
//! - **base** `U ∈ R^{H×4}` : orthonormalisation de Löwdin des 4 axes ancre − pôle du lexique officiel
//!   (`uspace_terms.rs`, généré depuis Python), lue directement dans le tenseur de désembedding du GGUF
//!   (`output.weight` sinon `token_embd.weight`, pondéré par `output_norm.weight`) ; la table projetée
//!   `Q ∈ R^{V×4}` (4 Mio pour 262 144 tokens) est mise en cache sur disque (`.uspace_cache/*.usp4`) et
//!   relue par Python (`GGUFUSpaceBasis`) : même base des deux côtés, construction unique ;
//! - **accumulateur** par séquence : entropie top-K normalisée `H_t`, NLL, DeepConf, auto-certitude,
//!   trace U-Space pondérée par l'entropie, cône positif, entropie focale numérique, pics d'entropie ;
//! - **porte** d'arrêt anticipé (`uspace_gate`) : mêmes points de contrôle (32/64/128/256) et mêmes règles
//!   que `USpaceGate.classify` ; la décision est prise dans le pas de décodage, sans aller-retour HTTP ;
//! - **sortie** : bloc JSON `uspace` (réponse non-stream et dernier morceau SSE).

use super::*;
use crate::uspace_terms::{terms_for, MISSING_INFO_CUES, USPACE_CATEGORIES};
use std::collections::HashMap;

extern "C" {
    fn rs_gguf_open(path: *const c_char) -> *mut c_void;
    fn rs_gguf_close(r: *mut c_void);
    fn rs_gguf_tensor_info(r: *mut c_void, name: *const c_char, out_type: *mut i32, out_ne0: *mut i64, out_ne1: *mut i64) -> i32;
    fn rs_gguf_rows_to_float(r: *mut c_void, name: *const c_char, ids: *const i32, n: i32, out: *mut f32) -> i32;
    fn rs_gguf_project_rows4(r: *mut c_void, name: *const c_char, u: *const f32, gamma: *const f32, out: *mut f32, n_threads: i32) -> i32;
    fn rs_llama_vocab_get_text(model: *const c_void, token: i32) -> *const c_char;
}

pub(crate) const CONE_D: usize = 4;
/// Nombre de candidats top-K utilisés par les signaux (identique à `top_logprobs=20` côté Python).
pub(crate) const USPACE_TOPK: i32 = 20;
pub(crate) const EXTERNAL_INFO_NEED: &str = "external_info_need";
pub(crate) const UNCERTAINTY: &str = "uncertainty";
const CACHE_MAGIC: &[u8; 4] = b"USP4";
const CACHE_VERSION: u32 = 1;

// ----------------------------------------------------------------------------------------------------------
// Base de Löwdin (construction, cache disque)
// ----------------------------------------------------------------------------------------------------------

pub(crate) struct USpaceBasis {
    pub(crate) vocab: usize,
    pub(crate) hidden: usize,
    /// Projection unitaire de chaque token : `table[v*4 + c]` = (unit(w_v ⊙ γ) @ U)[c].
    pub(crate) table: Vec<f32>,
    pub(crate) z_neutral: [f32; CONE_D],
    /// Tenseur source et fichier GGUF (ex. `token_embd.weight@gemma-4-26B-A4B-it-RS-….gguf`).
    pub(crate) source: String,
    /// (ancres trouvées, pôles trouvés) par catégorie.
    pub(crate) anchor_pole_stats: [(u32, u32); CONE_D],
    pub(crate) build_ms: f64,
    pub(crate) from_cache: bool,
}

struct GgufReader(*mut c_void);

impl GgufReader {
    fn open(path: &Path) -> Result<Self, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let p = unsafe { rs_gguf_open(c.as_ptr()) };
        if p.is_null() {
            return Err(format!("cannot open GGUF {}", path.display()));
        }
        Ok(GgufReader(p))
    }

    fn tensor_info(&self, name: &str) -> Option<(i32, i64, i64)> {
        let c = CString::new(name).ok()?;
        let (mut ty, mut ne0, mut ne1) = (0i32, 0i64, 0i64);
        let rc = unsafe { rs_gguf_tensor_info(self.0, c.as_ptr(), &mut ty, &mut ne0, &mut ne1) };
        if rc == 0 {
            Some((ty, ne0, ne1))
        } else {
            None
        }
    }

    fn rows(&self, name: &str, ids: &[i32], hidden: usize) -> Result<Vec<f32>, String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut out = vec![0f32; ids.len() * hidden];
        let rc = unsafe { rs_gguf_rows_to_float(self.0, c.as_ptr(), ids.as_ptr(), ids.len() as i32, out.as_mut_ptr()) };
        if rc != 0 {
            return Err(format!("cannot dequantize rows of {} (rc={})", name, rc));
        }
        Ok(out)
    }

    fn project_all(&self, name: &str, u: &[f32], gamma: Option<&[f32]>, vocab: usize, n_threads: i32) -> Result<Vec<f32>, String> {
        let c = CString::new(name).map_err(|e| e.to_string())?;
        let mut out = vec![0f32; vocab * CONE_D];
        let rc = unsafe {
            rs_gguf_project_rows4(
                self.0,
                c.as_ptr(),
                u.as_ptr(),
                gamma.map(|g| g.as_ptr()).unwrap_or(std::ptr::null()),
                out.as_mut_ptr(),
                n_threads,
            )
        };
        if rc != 0 {
            return Err(format!("cannot project {} (rc={})", name, rc));
        }
        Ok(out)
    }
}

impl Drop for GgufReader {
    fn drop(&mut self) {
        unsafe { rs_gguf_close(self.0) };
    }
}

fn unit_f64(v: &mut [f64]) {
    let n: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt() + 1e-9;
    for x in v.iter_mut() {
        *x /= n;
    }
}

/// Valeurs propres / vecteurs propres d'une matrice symétrique 4×4 (Jacobi cyclique).
fn eigh4(s: [[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut a = s;
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut off = 0.0;
        for p in 0..4 {
            for q in (p + 1)..4 {
                off += a[p][q] * a[p][q];
            }
        }
        if off < 1e-30 {
            break;
        }
        for p in 0..4 {
            for q in (p + 1)..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = if theta == 0.0 { 1.0 } else { theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let sn = t * c;
                for k in 0..4 {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - sn * akq;
                    a[k][q] = sn * akp + c * akq;
                }
                for k in 0..4 {
                    let apk = a[p][k];
                    let aqk = a[q][k];
                    a[p][k] = c * apk - sn * aqk;
                    a[q][k] = sn * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - sn * vkq;
                    row[q] = sn * vkp + c * vkq;
                }
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// Orthonormalisation symétrique de Löwdin `U = M (MᵀM)^{-1/2}` avec alignement des signes (comme
/// `uspace_signals.lowdin`). `m` est H×4 (ligne-majeur).
fn lowdin(m: &[f64], hidden: usize) -> Vec<f64> {
    let mut s = [[0.0f64; 4]; 4];
    for h in 0..hidden {
        let r = &m[h * 4..h * 4 + 4];
        for (i, si) in s.iter_mut().enumerate() {
            for (j, sij) in si.iter_mut().enumerate() {
                *sij += r[i] * r[j];
            }
        }
    }
    let (w, v) = eigh4(s);
    // A = V diag(max(w,1e-12)^-1/2) Vᵀ
    let mut a = [[0.0f64; 4]; 4];
    for (i, ai) in a.iter_mut().enumerate() {
        for (j, aij) in ai.iter_mut().enumerate() {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += v[i][k] * w[k].max(1e-12).powf(-0.5) * v[j][k];
            }
            *aij = acc;
        }
    }
    let mut u = vec![0.0f64; hidden * 4];
    for h in 0..hidden {
        let r = &m[h * 4..h * 4 + 4];
        for c in 0..4 {
            let mut acc = 0.0;
            for k in 0..4 {
                acc += r[k] * a[k][c];
            }
            u[h * 4 + c] = acc;
        }
    }
    for c in 0..4 {
        let mut dot = 0.0;
        for h in 0..hidden {
            dot += u[h * 4 + c] * m[h * 4 + c];
        }
        if dot < 0.0 {
            for h in 0..hidden {
                u[h * 4 + c] = -u[h * 4 + c];
            }
        }
    }
    u
}

fn cache_path(cache_dir: &Path, gguf_path: &Path) -> Option<PathBuf> {
    let canon = fs::canonicalize(gguf_path).ok()?;
    let meta = fs::metadata(&canon).ok()?;
    let mtime = meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs();
    let stem = canon.file_stem()?.to_string_lossy().into_owned();
    Some(cache_dir.join(format!("{}-{}-{}.usp4", stem, meta.len(), mtime)))
}

impl USpaceBasis {
    /// Charge la table depuis le cache disque si elle existe, sinon la construit depuis le GGUF (et l'écrit).
    pub(crate) fn load_or_build(gguf_path: &Path, model_ptr: *const c_void, cache_dir: &Path, n_threads: i32) -> Result<USpaceBasis, String> {
        let t0 = Instant::now();
        let cpath = cache_path(cache_dir, gguf_path);
        if let Some(p) = cpath.as_ref() {
            if let Ok(mut b) = Self::read_cache(p) {
                b.build_ms = t0.elapsed().as_secs_f64() * 1000.0;
                b.from_cache = true;
                return Ok(b);
            }
        }
        let mut b = Self::build(gguf_path, model_ptr, n_threads)?;
        b.build_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if let Some(p) = cpath {
            if let Err(e) = b.write_cache(&p) {
                eprintln!("[llamaserver.rust] uspace: cache non écrit ({}) : {}", p.display(), e);
            }
        }
        Ok(b)
    }

    fn build(gguf_path: &Path, model_ptr: *const c_void, n_threads: i32) -> Result<USpaceBasis, String> {
        let reader = GgufReader::open(gguf_path)?;
        // Même préférence que Python : output.weight si présent, sinon token_embd.weight (liés).
        let (tensor, hidden, vocab) = match reader.tensor_info("output.weight") {
            Some((_, h, v)) if h > 0 && v > 0 => ("output.weight", h as usize, v as usize),
            _ => match reader.tensor_info("token_embd.weight") {
                Some((_, h, v)) if h > 0 && v > 0 => ("token_embd.weight", h as usize, v as usize),
                _ => return Err("no unembedding tensor (output.weight / token_embd.weight)".to_string()),
            },
        };
        // γ = output_norm.weight si F32 (Python n'utilise que ce cas), sinon 1.
        let gamma: Option<Vec<f32>> = match reader.tensor_info("output_norm.weight") {
            Some((0, h, _)) if h as usize == hidden => reader.rows("output_norm.weight", &[0], hidden).ok(),
            _ => None,
        };
        // Vocabulaire -> id (la dernière occurrence l'emporte, comme le dict Python).
        let n_vocab_model = unsafe { rs_llama_vocab_size(model_ptr) }.max(0) as usize;
        let mut tok2id: HashMap<String, i32> = HashMap::with_capacity(n_vocab_model);
        for id in 0..n_vocab_model.min(vocab) as i32 {
            let p = unsafe { rs_llama_vocab_get_text(model_ptr, id) };
            if p.is_null() {
                continue;
            }
            let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
            tok2id.insert(s, id);
        }
        let find = |word: &str| -> Option<i32> {
            for pfx in ["\u{2581}", "\u{0120}", ""] {
                if let Some(id) = tok2id.get(&format!("{}{}", pfx, word)) {
                    return Some(*id);
                }
            }
            None
        };
        let gamma64: Vec<f64> = gamma.as_ref().map(|g| g.iter().map(|x| *x as f64).collect()).unwrap_or_else(|| vec![1.0; hidden]);
        let unit_rows = |ids: &[i32]| -> Result<Vec<Vec<f64>>, String> {
            let raw = reader.rows(tensor, ids, hidden)?;
            Ok((0..ids.len())
                .map(|i| {
                    let mut v: Vec<f64> = raw[i * hidden..(i + 1) * hidden].iter().zip(gamma64.iter()).map(|(x, g)| *x as f64 * g).collect();
                    unit_f64(&mut v);
                    v
                })
                .collect())
        };
        let mut m = vec![0.0f64; hidden * 4];
        let mut midpoints: Vec<Vec<f64>> = Vec::with_capacity(4);
        let mut stats = [(0u32, 0u32); CONE_D];
        for c in 0..CONE_D {
            let (anchors, poles) = terms_for(c);
            let a_ids: Vec<i32> = anchors.iter().filter_map(|w| find(w)).collect();
            let p_ids: Vec<i32> = poles.iter().filter_map(|w| find(w)).collect();
            if a_ids.is_empty() || p_ids.is_empty() {
                return Err(format!("category '{}' has no single-token anchors/poles in this vocabulary", USPACE_CATEGORIES[c]));
            }
            stats[c] = (a_ids.len() as u32, p_ids.len() as u32);
            let a_rows = unit_rows(&a_ids)?;
            let p_rows = unit_rows(&p_ids)?;
            let mut a_mean = vec![0.0f64; hidden];
            let mut p_mean = vec![0.0f64; hidden];
            for r in &a_rows {
                for (h, x) in r.iter().enumerate() {
                    a_mean[h] += x / a_rows.len() as f64;
                }
            }
            for r in &p_rows {
                for (h, x) in r.iter().enumerate() {
                    p_mean[h] += x / p_rows.len() as f64;
                }
            }
            let mut mid = vec![0.0f64; hidden];
            let mut col = vec![0.0f64; hidden];
            for h in 0..hidden {
                mid[h] = 0.5 * (a_mean[h] + p_mean[h]);
                col[h] = a_mean[h] - p_mean[h];
            }
            unit_f64(&mut col);
            for h in 0..hidden {
                m[h * 4 + c] = col[h];
            }
            midpoints.push(mid);
        }
        let u = lowdin(&m, hidden);
        let mut z_neutral = [0f32; CONE_D];
        for c in 0..CONE_D {
            let mut acc = 0.0;
            for h in 0..hidden {
                let mid_mean: f64 = midpoints.iter().map(|mp| mp[h]).sum::<f64>() / midpoints.len() as f64;
                acc += mid_mean * u[h * 4 + c];
            }
            z_neutral[c] = acc as f32;
        }
        let u32s: Vec<f32> = u.iter().map(|x| *x as f32).collect();
        let table = reader.project_all(tensor, &u32s, gamma.as_deref(), vocab, n_threads)?;
        let file_name = fs::canonicalize(gguf_path)
            .ok()
            .and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned()))
            .unwrap_or_else(|| gguf_path.display().to_string());
        Ok(USpaceBasis {
            vocab,
            hidden,
            table,
            z_neutral,
            source: format!("{}@{}", tensor, file_name),
            anchor_pole_stats: stats,
            build_ms: 0.0,
            from_cache: false,
        })
    }

    fn write_cache(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let tmp = path.with_extension("usp4.tmp");
        {
            let mut f = std::io::BufWriter::new(fs::File::create(&tmp).map_err(|e| e.to_string())?);
            f.write_all(CACHE_MAGIC).map_err(|e| e.to_string())?;
            f.write_all(&CACHE_VERSION.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(self.vocab as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(self.hidden as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for z in &self.z_neutral {
                f.write_all(&z.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            for (a, p) in &self.anchor_pole_stats {
                f.write_all(&a.to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&p.to_le_bytes()).map_err(|e| e.to_string())?;
            }
            let src = self.source.as_bytes();
            f.write_all(&(src.len() as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(src).map_err(|e| e.to_string())?;
            let bytes: &[u8] = unsafe { std::slice::from_raw_parts(self.table.as_ptr() as *const u8, self.table.len() * 4) };
            f.write_all(bytes).map_err(|e| e.to_string())?;
            f.flush().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp, path).map_err(|e| e.to_string())
    }

    fn read_cache(path: &Path) -> Result<USpaceBasis, String> {
        let data = fs::read(path).map_err(|e| e.to_string())?;
        let rd_u32 = |off: usize| -> Result<u32, String> {
            data.get(off..off + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).ok_or_else(|| "short cache".to_string())
        };
        if data.len() < 4 || &data[0..4] != CACHE_MAGIC || rd_u32(4)? != CACHE_VERSION {
            return Err("bad cache header".to_string());
        }
        let vocab = rd_u32(8)? as usize;
        let hidden = rd_u32(12)? as usize;
        let mut off = 16;
        let mut z_neutral = [0f32; CONE_D];
        for z in z_neutral.iter_mut() {
            *z = f32::from_bits(rd_u32(off)?);
            off += 4;
        }
        let mut stats = [(0u32, 0u32); CONE_D];
        for s in stats.iter_mut() {
            s.0 = rd_u32(off)?;
            s.1 = rd_u32(off + 4)?;
            off += 8;
        }
        let slen = rd_u32(off)? as usize;
        off += 4;
        let source = String::from_utf8_lossy(data.get(off..off + slen).ok_or("short cache")?).into_owned();
        off += slen;
        let need = vocab * CONE_D * 4;
        let tbl = data.get(off..off + need).ok_or("short cache table")?;
        let mut table = vec![0f32; vocab * CONE_D];
        for (i, chunk) in tbl.chunks_exact(4).enumerate() {
            table[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(USpaceBasis { vocab, hidden, table, z_neutral, source, anchor_pole_stats: stats, build_ms: 0.0, from_cache: true })
    }

    #[inline]
    fn project(&self, id: i32) -> [f32; CONE_D] {
        let i = id as usize;
        if id < 0 || i >= self.vocab {
            return [0.0; CONE_D];
        }
        let r = &self.table[i * CONE_D..i * CONE_D + CONE_D];
        [r[0], r[1], r[2], r[3]]
    }

    /// v9 (trace) : projection U-Space centrée d'un pas, `z_t = Σ ps_norm[k]·q_{id_k} − z_neutral`, à partir des K
    /// meilleurs logprobs bruts — même calcul que [`USpaceAcc::push`], sans accumulateur.
    pub(crate) fn project_topk_centered(&self, ids: &[i32], lps: &[f32]) -> [f32; CONE_D] {
        let k = ids.len().min(lps.len()).min(20);
        let mut z = [0.0f64; CONE_D];
        if k == 0 {
            return self.z_neutral.map(|v| -v);
        }
        let mut ps = [0.0f64; 20];
        let mut sum = 0.0f64;
        for i in 0..k {
            let p = (lps[i] as f64).clamp(-60.0, 0.0).exp();
            ps[i] = p;
            sum += p;
        }
        let inv = 1.0 / (sum + 1e-12);
        for i in 0..k {
            let q = self.project(ids[i]);
            for c in 0..CONE_D {
                z[c] += ps[i] * inv * q[c] as f64;
            }
        }
        let mut out = [0.0f32; CONE_D];
        for c in 0..CONE_D {
            out[c] = (z[c] - self.z_neutral[c] as f64) as f32;
        }
        out
    }
}

// ----------------------------------------------------------------------------------------------------------
// Porte d'arrêt anticipé (mêmes règles et défauts que `USpaceGateConfig` / `USpaceGate.classify`)
// ----------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct USpaceGateCfg {
    pub(crate) checkpoints: Vec<usize>,
    pub(crate) ext_max_tokens: usize,
    pub(crate) ext_min_incompleteness: f64,
    pub(crate) unc_min_tokens: usize,
    pub(crate) unc_ulens_debiased_min: f64,
    pub(crate) unc_window_entropy_min: f64,
    pub(crate) allow_external: bool,
}

impl Default for USpaceGateCfg {
    fn default() -> Self {
        USpaceGateCfg {
            checkpoints: vec![32, 64, 128, 256],
            ext_max_tokens: 128,
            ext_min_incompleteness: 0.0,
            unc_min_tokens: 64,
            unc_ulens_debiased_min: 0.22,
            unc_window_entropy_min: 0.40,
            allow_external: true,
        }
    }
}

impl USpaceGateCfg {
    /// `uspace_gate: true` ou `uspace_gate: {checkpoints, ext_max_tokens, …}` (clés Python `USpaceGateConfig`).
    pub(crate) fn from_json(v: &JsonVal) -> Option<USpaceGateCfg> {
        match v {
            JsonVal::Bool(true) => Some(USpaceGateCfg::default()),
            JsonVal::Obj(_) => {
                let mut cfg = USpaceGateCfg::default();
                if let Some(JsonVal::Bool(false)) = v.get("enabled") {
                    return None;
                }
                if let Some(arr) = v.get("checkpoints").and_then(|c| c.as_arr()) {
                    let mut cps: Vec<usize> = arr.iter().filter_map(|x| x.as_i64()).filter(|x| *x > 0).map(|x| x as usize).collect();
                    cps.sort_unstable();
                    cps.dedup();
                    if !cps.is_empty() {
                        cfg.checkpoints = cps;
                    }
                }
                if let Some(x) = v.get("ext_max_tokens").and_then(|x| x.as_i64()) {
                    cfg.ext_max_tokens = x.max(0) as usize;
                }
                if let Some(x) = v.get("ext_min_incompleteness").and_then(|x| x.as_f64()) {
                    cfg.ext_min_incompleteness = x;
                }
                if let Some(x) = v.get("unc_min_tokens").and_then(|x| x.as_i64()) {
                    cfg.unc_min_tokens = x.max(0) as usize;
                }
                if let Some(x) = v.get("unc_ulens_debiased_min").and_then(|x| x.as_f64()) {
                    cfg.unc_ulens_debiased_min = x;
                }
                if let Some(x) = v.get("unc_window_entropy_min").and_then(|x| x.as_f64()) {
                    cfg.unc_window_entropy_min = x;
                }
                if let Some(x) = v.get("allow_external").and_then(|x| x.as_bool()) {
                    cfg.allow_external = x;
                }
                Some(cfg)
            }
            _ => None,
        }
    }
}

pub(crate) fn missing_info_cue(text: &str) -> Option<&'static str> {
    let low = text.to_lowercase().replace('\u{2019}', "'");
    MISSING_INFO_CUES.iter().copied().find(|cue| low.contains(cue))
}

// ----------------------------------------------------------------------------------------------------------
// Accumulateur par séquence
// ----------------------------------------------------------------------------------------------------------

struct Span {
    pos: usize,
    token: i32,
    entropy: f32,
    alts: [(i32, f32); 3],
    n_alts: usize,
}

struct CheckpointRec {
    n: usize,
    ulens_debiased: f64,
    window32_entropy: f64,
    max_entropy: f64,
    incompleteness: f64,
    dominant: &'static str,
    cue: Option<&'static str>,
    decision: &'static str,
}

pub(crate) struct USpaceAcc {
    pub(crate) basis: Option<Arc<USpaceBasis>>,
    pub(crate) gate: Option<USpaceGateCfg>,
    next_checkpoint: usize,
    entropies: Vec<f32>,
    full_entropy_sum: f64,
    nll_sum: f64,
    first_nll: f32,
    deepconf_sum: f64,
    selfcert_sum: f64,
    /// Σ (H_t + 0.05) · (z_t − z_neutral) et Σ (H_t + 0.05).
    zw_sum: [f64; CONE_D],
    w_sum: f64,
    /// Σ max(0, z_t − z_neutral).
    pos_sum: [f64; CONE_D],
    numeric_sum: f64,
    numeric_max: f32,
    numeric_n: usize,
    spans: Vec<Span>,
    checkpoints: Vec<CheckpointRec>,
    pub(crate) early_stop: Option<&'static str>,
    compute_ns: u64,
}

pub(crate) struct USpaceSnapshot {
    n: usize,
    pe: f64,
    max_h: f64,
    peak_idx: usize,
    p95: f64,
    mean_nll: f64,
    deepconf: f64,
    self_cert: f64,
    msp: f64,
    a_cone: f64,
    shares: [f64; CONE_D],
    centered: [f64; CONE_D],
    dominant: usize,
    ulens: f64,
    ulens_debiased: f64,
    focal_num_max: f64,
    focal_num_mean: f64,
    full_entropy_mean: f64,
}

fn a_cone(z: &[f64; CONE_D]) -> (f64, [f64; CONE_D]) {
    let nrm = z.iter().map(|x| x * x).sum::<f64>().sqrt() + 1e-30;
    let mut g = [0.0f64; CONE_D];
    for (gi, zi) in g.iter_mut().zip(z.iter()) {
        *gi = ((CONE_D as f64).sqrt() * (zi / nrm)).exp().ln_1p();
    }
    let ac = g.iter().map(|x| x * x).sum::<f64>().sqrt();
    let gsum: f64 = g.iter().sum::<f64>() + 1e-30;
    let mut sh = [0.0f64; CONE_D];
    for (si, gi) in sh.iter_mut().zip(g.iter()) {
        *si = gi / gsum;
    }
    (ac, sh)
}

/// `np.percentile(x, 95)` (interpolation linéaire) sur une copie triée.
fn percentile95(xs: &[f32]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v: Vec<f32> = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let pos = 0.95 * (v.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    v[lo] as f64 + (v[hi] as f64 - v[lo] as f64) * frac
}

fn fnum(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

impl USpaceAcc {
    pub(crate) fn new(basis: Option<Arc<USpaceBasis>>, gate: Option<USpaceGateCfg>) -> Self {
        USpaceAcc {
            basis,
            gate,
            next_checkpoint: 0,
            entropies: Vec::with_capacity(256),
            full_entropy_sum: 0.0,
            nll_sum: 0.0,
            first_nll: 0.0,
            deepconf_sum: 0.0,
            selfcert_sum: 0.0,
            zw_sum: [0.0; CONE_D],
            w_sum: 0.0,
            pos_sum: [0.0; CONE_D],
            numeric_sum: 0.0,
            numeric_max: 0.0,
            numeric_n: 0,
            spans: Vec::new(),
            checkpoints: Vec::new(),
            early_stop: None,
            compute_ns: 0,
        }
    }

    /// Un token échantillonné : `top_ids`/`top_lps` = les K meilleurs logprobs bruts (non pénalisés), dans
    /// l'ordre décroissant ; `sampled_lp` = logprob du token retenu ; `piece` = texte du token.
    pub(crate) fn push(&mut self, top_ids: &[i32], top_lps: &[f32], sampled_lp: f32, full_entropy: f32, token: i32, piece: &str) {
        let t0 = Instant::now();
        let k = top_lps.len().max(1);
        let pos = self.entropies.len();
        // ps = exp(clip(lp, -60, 0)) ; ps_norm = ps / (Σps + 1e-12)
        let mut ps = [0.0f64; 20];
        let mut ps_sum = 0.0f64;
        let mut lp_sum = 0.0f64;
        for i in 0..k {
            let lp = if top_lps.is_empty() { sampled_lp as f64 } else { top_lps[i] as f64 };
            lp_sum += lp;
            let p = lp.clamp(-60.0, 0.0).exp();
            ps[i] = p;
            ps_sum += p;
        }
        let inv = 1.0 / (ps_sum + 1e-12);
        let mut h = 0.0f64;
        let mut log_sum = 0.0f64;
        for p in ps.iter_mut().take(k) {
            *p *= inv;
            let lp = (*p + 1e-12).ln();
            h -= *p * lp;
            log_sum += lp;
        }
        let h32 = h as f32;
        if pos == 0 {
            self.first_nll = -sampled_lp;
        }
        self.nll_sum += -(sampled_lp as f64);
        self.deepconf_sum += -(lp_sum / k as f64);
        self.selfcert_sum += -((k as f64).ln() + log_sum / k as f64);
        self.full_entropy_sum += full_entropy as f64;
        // z_t = Σ ps_norm[k] q_{id_k}, centré sur z_neutral
        let mut z = [0.0f64; CONE_D];
        if let Some(b) = self.basis.as_ref() {
            if !top_ids.is_empty() {
                for i in 0..k.min(top_ids.len()) {
                    let q = b.project(top_ids[i]);
                    for c in 0..CONE_D {
                        z[c] += ps[i] * q[c] as f64;
                    }
                }
            } else {
                let q = b.project(token);
                for c in 0..CONE_D {
                    z[c] = q[c] as f64;
                }
            }
            for c in 0..CONE_D {
                z[c] -= b.z_neutral[c] as f64;
            }
        }
        let w = h + 0.05;
        self.w_sum += w;
        for c in 0..CONE_D {
            self.zw_sum[c] += w * z[c];
            self.pos_sum[c] += z[c].max(0.0);
        }
        // Entropie focale numérique : le morceau contient un chiffre (après retrait des espaces/▁/Ġ).
        let clean = piece.trim_matches(|ch: char| ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\u{2581}' || ch == '\u{0120}');
        if clean.chars().any(|ch| ch.is_numeric()) {
            self.numeric_sum += h;
            self.numeric_n += 1;
            if h32 > self.numeric_max {
                self.numeric_max = h32;
            }
        }
        if h32 >= 0.85 {
            let mut alts = [(0i32, 0f32); 3];
            let n_alts = k.min(3).min(top_ids.len());
            for (i, alt) in alts.iter_mut().enumerate().take(n_alts) {
                *alt = (top_ids[i], (top_lps[i].max(-50.0)).exp());
            }
            self.spans.push(Span { pos, token, entropy: h32, alts, n_alts });
        }
        self.entropies.push(h32);
        self.compute_ns += t0.elapsed().as_nanos() as u64;
    }

    fn window_entropy(&self, end: usize, width: usize) -> f64 {
        let end = end.min(self.entropies.len());
        let start = end.saturating_sub(width);
        let w = &self.entropies[start..end];
        if w.is_empty() {
            return 0.0;
        }
        w.iter().map(|x| *x as f64).sum::<f64>() / w.len() as f64
    }

    pub(crate) fn snapshot(&self) -> USpaceSnapshot {
        let n = self.entropies.len();
        if n == 0 {
            let ac = (CONE_D as f64).sqrt() * 2f64.ln();
            return USpaceSnapshot {
                n,
                pe: 0.0,
                max_h: 0.0,
                peak_idx: 0,
                p95: 0.0,
                mean_nll: 0.0,
                deepconf: 0.0,
                self_cert: 0.0,
                msp: -1.0,
                a_cone: ac,
                shares: [0.25; CONE_D],
                centered: [0.0; CONE_D],
                dominant: 3,
                ulens: 0.0,
                ulens_debiased: 0.0,
                focal_num_max: 0.0,
                focal_num_mean: 0.0,
                full_entropy_mean: 0.0,
            };
        }
        let pe = self.entropies.iter().map(|x| *x as f64).sum::<f64>() / n as f64;
        let mut max_h = f32::MIN;
        let mut peak_idx = 0usize;
        for (i, h) in self.entropies.iter().enumerate() {
            if *h > max_h {
                max_h = *h;
                peak_idx = i;
            }
        }
        let mut z_trace = [0.0f64; CONE_D];
        let mut centered = [0.0f64; CONE_D];
        for c in 0..CONE_D {
            z_trace[c] = if self.w_sum > 0.0 { self.zw_sum[c] / self.w_sum } else { 0.0 };
            centered[c] = (self.pos_sum[c] / n as f64 * 100.0 * 1e4).round() / 1e4;
        }
        let (ac, sh_raw) = a_cone(&z_trace);
        let mut shares = [0.0f64; CONE_D];
        for c in 0..CONE_D {
            shares[c] = (sh_raw[c] * 1e4).round() / 1e4;
        }
        let dominant = if centered.iter().cloned().fold(0.0, f64::max) > 0.0 {
            (0..CONE_D).fold(0, |best, c| if centered[c] > centered[best] { c } else { best })
        } else {
            (0..CONE_D).fold(0, |best, c| if shares[c] > shares[best] { c } else { best })
        };
        let ulens = ac * pe;
        let length_factor = 1.0 + 0.15 * ((n as f64).ln() - (32f64).ln()).max(0.0);
        USpaceSnapshot {
            n,
            pe,
            max_h: max_h as f64,
            peak_idx,
            p95: percentile95(&self.entropies),
            mean_nll: self.nll_sum / n as f64,
            deepconf: self.deepconf_sum / n as f64,
            self_cert: self.selfcert_sum / n as f64,
            msp: -(-(self.first_nll as f64)).max(-50.0).exp(),
            a_cone: ac,
            shares,
            centered,
            dominant,
            ulens,
            ulens_debiased: ulens / length_factor,
            focal_num_max: self.numeric_max as f64,
            focal_num_mean: if self.numeric_n > 0 { self.numeric_sum / self.numeric_n as f64 } else { 0.0 },
            full_entropy_mean: self.full_entropy_sum / n as f64,
        }
    }

    /// À appeler après chaque token : évalue la porte au point de contrôle atteint. Retourne la raison
    /// d'arrêt (`external_info_need` / `uncertainty`) ou None.
    pub(crate) fn check_gate(&mut self, text: &str) -> Option<&'static str> {
        let cfg = self.gate.as_ref()?;
        let n = self.entropies.len();
        if self.next_checkpoint >= cfg.checkpoints.len() || n < cfg.checkpoints[self.next_checkpoint] {
            return None;
        }
        let t0 = Instant::now();
        let cp = cfg.checkpoints[self.next_checkpoint];
        let allow_external = cfg.allow_external;
        let ext_max_tokens = cfg.ext_max_tokens;
        let ext_min_inc = cfg.ext_min_incompleteness;
        let unc_min_tokens = cfg.unc_min_tokens;
        let unc_ulens_min = cfg.unc_ulens_debiased_min;
        let unc_window_min = cfg.unc_window_entropy_min;
        self.next_checkpoint += 1;
        let snap = self.snapshot();
        let w_ent = self.window_entropy(cp, 32);
        let cue = if allow_external && cp <= ext_max_tokens { missing_info_cue(text) } else { None };
        let inc = snap.centered[1];
        let mut decision: Option<&'static str> = None;
        if cue.is_some() && inc >= ext_min_inc {
            decision = Some(EXTERNAL_INFO_NEED);
        } else if cp >= unc_min_tokens && snap.ulens_debiased >= unc_ulens_min && w_ent >= unc_window_min {
            decision = Some(UNCERTAINTY);
        }
        self.checkpoints.push(CheckpointRec {
            n: cp,
            ulens_debiased: snap.ulens_debiased,
            window32_entropy: w_ent,
            max_entropy: snap.max_h,
            incompleteness: inc,
            dominant: USPACE_CATEGORIES[snap.dominant],
            cue,
            decision: decision.unwrap_or("continue"),
        });
        self.compute_ns += t0.elapsed().as_nanos() as u64;
        if decision.is_some() {
            self.early_stop = decision;
        }
        decision
    }

    /// v9 (trace) : nombre de points de contrôle déjà évalués par la porte.
    pub(crate) fn n_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    /// v9 (trace) : champs JSON (sans accolades) du dernier point de contrôle évalué.
    pub(crate) fn last_checkpoint_json(&self) -> Option<String> {
        let cp = self.checkpoints.last()?;
        Some(format!(
            "\"n\":{},\"ulens_debiased\":{:.4},\"window32_entropy\":{:.4},\"max_entropy\":{:.4},\"incompleteness\":{:.4},\"dominant\":\"{}\",\"cue\":{},\"decision\":\"{}\"",
            cp.n,
            fnum(cp.ulens_debiased),
            fnum(cp.window32_entropy),
            fnum(cp.max_entropy),
            fnum(cp.incompleteness),
            cp.dominant,
            cp.cue.map(json_str).unwrap_or_else(|| "null".to_string()),
            cp.decision
        ))
    }

    /// Bloc JSON `uspace` (mêmes clés que `USpaceSignals.to_dict()` pour les champs numériques ; les champs
    /// textuels — paragraphes, drapeaux d'anomalie — restent calculés côté Python à partir du texte).
    pub(crate) fn to_json(&self, piece_of: &dyn Fn(i32) -> String) -> String {
        let s = self.snapshot();
        let n = s.n;
        let mut out = String::with_capacity(1200);
        out.push_str("{\"source\":\"llama-server-rs\",\"basis_source\":");
        match self.basis.as_ref() {
            Some(b) => {
                out.push_str("\"gguf_lowdin\",\"basis\":");
                out.push_str(&json_str(&b.source));
            }
            None => out.push_str("\"none\",\"basis\":null"),
        }
        out.push_str(&format!(
            ",\"n_tokens\":{},\"a_cone\":{:.4},\"ulens\":{:.4},\"ulens_debiased\":{:.4},\"predictive_entropy\":{:.4},\"max_entropy\":{:.4},\"p95_entropy\":{:.4},\"mean_nll\":{:.4},\"deepconf\":{:.4},\"self_certainty\":{:.4},\"msp\":{:.4},\"full_vocab_entropy_mean\":{:.4}",
            n,
            fnum(s.a_cone),
            fnum(s.ulens),
            fnum(s.ulens_debiased),
            fnum(s.pe),
            fnum(s.max_h),
            fnum(s.p95),
            fnum(s.mean_nll),
            fnum(s.deepconf),
            fnum(s.self_cert),
            fnum(s.msp),
            fnum(s.full_entropy_mean)
        ));
        out.push_str(",\"shares\":{");
        for c in 0..CONE_D {
            if c > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":{:.4}", USPACE_CATEGORIES[c], fnum(s.shares[c])));
        }
        out.push_str("},\"centered_cone_scores\":{");
        for c in 0..CONE_D {
            if c > 0 {
                out.push(',');
            }
            out.push_str(&format!("\"{}\":{:.4}", USPACE_CATEGORIES[c], fnum(s.centered[c])));
        }
        out.push_str(&format!(
            "}},\"dominant_category\":\"{}\",\"focal_numeric_max_entropy\":{:.4},\"focal_numeric_mean_entropy\":{:.4},\"peak_entropy_token_idx\":{},\"peak_entropy_position_ratio\":{:.4},\"window32_entropy\":{:.4}",
            USPACE_CATEGORIES[s.dominant],
            fnum(s.focal_num_max),
            fnum(s.focal_num_mean),
            s.peak_idx,
            fnum(s.peak_idx as f64 / n.max(1) as f64),
            fnum(self.window_entropy(n, 32))
        ));
        // Pics d'entropie (8 plus forts), comme `high_entropy_spans`.
        let mut idx: Vec<usize> = (0..self.spans.len()).collect();
        idx.sort_by(|a, b| self.spans[*b].entropy.partial_cmp(&self.spans[*a].entropy).unwrap_or(std::cmp::Ordering::Equal));
        out.push_str(",\"high_entropy_spans\":[");
        for (j, i) in idx.iter().take(8).enumerate() {
            let sp = &self.spans[*i];
            if j > 0 {
                out.push(',');
            }
            out.push_str(&format!("{{\"pos\":{},\"token\":{},\"entropy\":{:.3},\"top_alternatives\":[", sp.pos, json_str(&piece_of(sp.token)), sp.entropy));
            for (a, alt) in sp.alts.iter().take(sp.n_alts).enumerate() {
                if a > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{{\"token\":{},\"prob\":{:.3}}}", json_str(&piece_of(alt.0)), alt.1));
            }
            out.push_str("]}");
        }
        out.push_str("],\"checkpoints\":[");
        for (j, cp) in self.checkpoints.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"n\":{},\"ulens_debiased\":{:.4},\"window32_entropy\":{:.4},\"max_entropy\":{:.4},\"incompleteness\":{:.4},\"dominant\":\"{}\",\"cue\":{},\"decision\":\"{}\"}}",
                cp.n,
                fnum(cp.ulens_debiased),
                fnum(cp.window32_entropy),
                fnum(cp.max_entropy),
                fnum(cp.incompleteness),
                cp.dominant,
                cp.cue.map(json_str).unwrap_or_else(|| "\"\"".to_string()),
                cp.decision
            ));
        }
        out.push_str(&format!(
            "],\"gate_enabled\":{},\"early_stop_reason\":{},\"compute_us\":{:.1}}}",
            self.gate.is_some(),
            self.early_stop.map(json_str).unwrap_or_else(|| "null".to_string()),
            self.compute_ns as f64 / 1000.0
        ));
        out
    }
}
