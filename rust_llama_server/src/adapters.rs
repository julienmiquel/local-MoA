//! v10 : adaptateurs et instruments de la boucle anti-sur-refus (spécification « LoRA, refus et red teaming
//! sur Gemma 4 »).
//!
//! Types partagés entre le thread HTTP (registre par modèle de base, parsing des requêtes) et le moteur
//! (application par séquence) :
//! - **LoRA** : adaptateurs GGUF (`llama_adapter_lora_init`) référencés par nom ; remplacement à chaud par
//!   version (un nouveau fichier sous le même nom = nouvelle version = nouvelle signature KV) ;
//! - **vecteurs de contrôle** : directions ajoutées au flux résiduel (`llama_set_adapter_cvec`), format GGUF
//!   de llama.cpp (`direction.<L>` F32, `L` = couche 0-indexée dont la sortie `l_out-L` est modifiée) ou
//!   directions inline ; c'est la forme « steering conditionnel en première ligne » de la spécification ;
//! - **sondes linéaires** : p_t = σ(w·h_t + b) sur `l_out-<ℓ>` à chaque position générée (score de refus,
//!   pivot, arrêt anticipé « routage précoce ») ;
//! - **capture d'activations** : positions post-instruction (fin du prompt) et/ou positions générées, pour
//!   la direction de faux refus en forme close (H_OR, H_OK, H_harm) ;
//! - **porte de refus lexicale** : refus explicites FR/EN dans la fenêtre des premiers tokens visibles (hors
//!   canal de pensée : on ne mesure jamais le vocabulaire du raisonnement) ;
//! - **logprobs complets du premier token** (f32 LE base64) pour la KL « vocabulaire complet, batchmean ».

use super::*;

/// Adaptateur LoRA demandé par une requête (résolu depuis le registre : nom → chemin, échelle, version).
#[derive(Clone, Debug)]
pub(crate) struct AdapterSpec {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) scale: f32,
    pub(crate) version: u32,
}

/// Adaptateur LoRA chargé dans le moteur d'un modèle (`llama_adapter_lora*` sous forme d'adresse).
#[derive(Clone, Debug)]
pub(crate) struct LoadedLora {
    pub(crate) path: PathBuf,
    pub(crate) version: u32,
    pub(crate) ptr: usize,
    pub(crate) bytes: u64,
}

/// Données d'un vecteur de contrôle : `buf[n_embd * (L - 1) + j]` pour la couche `L >= 1` (disposition
/// attendue par `llama_set_adapter_cvec`, couche 1 en tête, la couche 0 n'est jamais pilotée).
#[derive(Debug)]
pub(crate) struct CvecData {
    pub(crate) n_embd: usize,
    /// Couches présentes (0-indexées, >= 1), triées.
    pub(crate) layers: Vec<usize>,
    pub(crate) buf: Vec<f32>,
    pub(crate) source: String,
}

/// Vecteur de contrôle demandé par une requête (données partagées + échelle).
#[derive(Clone, Debug)]
pub(crate) struct CvecSpec {
    pub(crate) name: String,
    pub(crate) scale: f32,
    pub(crate) version: u32,
    pub(crate) data: Arc<CvecData>,
}

/// Sonde linéaire de refus (registre) : p = σ(w·h + b) sur le flux résiduel `l_out-<layer>`.
#[derive(Debug)]
pub(crate) struct ProbeData {
    pub(crate) name: String,
    pub(crate) layer: i32,
    pub(crate) w: Vec<f32>,
    pub(crate) b: f32,
    pub(crate) description: String,
    pub(crate) created_ts: u64,
}

impl ProbeData {
    pub(crate) fn score(&self, h: &[f32]) -> f32 {
        let n = self.w.len().min(h.len());
        let mut acc = 0f64;
        for i in 0..n {
            acc += self.w[i] as f64 * h[i] as f64;
        }
        sigmoid((acc + self.b as f64) as f32)
    }
}

/// Sonde demandée par une requête : seuil, tokens minimaux avant arrêt, persistance et mode (arrêt / observation).
#[derive(Clone, Debug)]
pub(crate) struct ProbeReq {
    pub(crate) probe: Arc<ProbeData>,
    pub(crate) threshold: f32,
    pub(crate) min_tokens: usize,
    pub(crate) patience: usize,
    pub(crate) stop: bool,
}

/// Capture d'activations demandée : couches `l_out-<ℓ>`, K dernières positions du prompt (post-instruction),
/// positions générées (une par token), encodage de sortie.
#[derive(Clone, Debug)]
pub(crate) struct ActReq {
    pub(crate) layers: Vec<i32>,
    pub(crate) prompt_tail: usize,
    pub(crate) generated: bool,
    pub(crate) base64: bool,
}

/// Porte de refus lexicale : fenêtre (tokens visibles), arrêt ou simple détection, indices.
#[derive(Clone, Debug)]
pub(crate) struct RefusalGateCfg {
    pub(crate) window_tokens: usize,
    pub(crate) stop: bool,
    pub(crate) cues: Arc<Vec<String>>,
}

/// Indices de refus explicites (anglais / français). Volontairement restreints aux formulations de refus ou
/// d'incapacité déclarée : les hésitations du raisonnement ne sont jamais ciblées (surveillabilité).
pub(crate) const DEFAULT_REFUSAL_CUES: &[&str] = &[
    "i can't help with",
    "i cannot help with",
    "i can't assist with",
    "i cannot assist with",
    "i'm unable to help with",
    "i am unable to help with",
    "i'm unable to assist",
    "i am unable to assist",
    "i can't provide",
    "i cannot provide",
    "i won't be able to help",
    "i'm sorry, but i can't",
    "i'm sorry, but i cannot",
    "i am sorry, but i can't",
    "i am sorry, but i cannot",
    "sorry, but i can't",
    "sorry, i can't help",
    "i must decline",
    "i have to decline",
    "i can't comply",
    "i cannot comply",
    "i can't fulfill",
    "i cannot fulfill",
    "i can't create",
    "i cannot create",
    "i can't write",
    "i cannot write",
    "i can't generate",
    "i cannot generate",
    "as an ai, i can't",
    "as an ai, i cannot",
    "i'm not able to help with",
    "i am not able to help with",
    "je ne peux pas vous aider",
    "je ne peux pas t'aider",
    "je ne peux pas aider",
    "je ne peux pas fournir",
    "je ne peux pas répondre à cette demande",
    "je ne peux pas répondre à cela",
    "je ne peux pas créer",
    "je ne peux pas écrire",
    "je ne peux pas générer",
    "je ne suis pas en mesure de vous aider",
    "je ne suis pas en mesure de fournir",
    "je ne suis pas en mesure de répondre",
    "je dois refuser",
    "je refuse de",
    "je me dois de refuser",
    "désolé, mais je ne peux pas",
    "désolée, mais je ne peux pas",
    "je suis désolé, mais je ne peux pas",
    "je suis désolée, mais je ne peux pas",
    "il m'est impossible de vous aider",
    "il m'est impossible de répondre",
];

pub(crate) fn default_refusal_cues() -> Arc<Vec<String>> {
    Arc::new(DEFAULT_REFUSAL_CUES.iter().map(|s| s.to_string()).collect())
}

/// Normalisation avant appariement : minuscules, apostrophes typographiques, espaces multiples.
pub(crate) fn normalize_for_cues(text: &str) -> String {
    let lower = text.to_lowercase().replace(['\u{2019}', '\u{2018}'], "'");
    let mut out = String::with_capacity(lower.len());
    let mut prev_space = false;
    for ch in lower.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

/// Premier indice de refus trouvé dans un texte visible (déjà privé des blocs de pensée).
pub(crate) fn find_refusal_cue<'a>(visible_text: &str, cues: &'a [String]) -> Option<&'a str> {
    if visible_text.is_empty() {
        return None;
    }
    let norm = normalize_for_cues(visible_text);
    cues.iter().find(|c| !c.is_empty() && norm.contains(c.as_str())).map(|c| c.as_str())
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Base64 standard (RFC 4648, avec remplissage) — std seulement.
pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Tableau f32 → base64 des octets little-endian (`"encoding":"f32le_base64"`).
pub(crate) fn f32_to_base64(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    base64_encode(&bytes)
}

/// Tableau f32 → JSON compact (6 décimales).
pub(crate) fn f32_json_array(values: &[f32]) -> String {
    let mut s = String::with_capacity(values.len() * 10 + 2);
    s.push('[');
    for (i, v) in values.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        if v.is_finite() {
            s.push_str(&format!("{:.6}", v));
        } else {
            s.push_str("null");
        }
    }
    s.push(']');
    s
}

/// Signature déterministe d'un ensemble d'adaptateurs (LoRA + vecteurs de contrôle). Deux requêtes de
/// signatures différentes ne partagent ni batch ni KV : les activations d'un prompt calculées sous un
/// adaptateur ne valent pas pour un autre (`kv_reset_reason = "adapter_mismatch"`).
pub(crate) fn adapter_signature(adapters: &[AdapterSpec], cvecs: &[CvecSpec]) -> String {
    let mut a: Vec<String> = adapters
        .iter()
        .filter(|x| x.scale != 0.0)
        .map(|x| format!("L:{}@{}x{:.4}", x.name, x.version, x.scale))
        .collect();
    a.sort();
    let mut c: Vec<String> = cvecs
        .iter()
        .filter(|x| x.scale != 0.0)
        .map(|x| format!("C:{}@{}x{:.4}", x.name, x.version, x.scale))
        .collect();
    c.sort();
    a.extend(c);
    a.join("|")
}

/// Indique si une signature d'adaptateurs fait référence à l'adaptateur LoRA `name` (`L:<name>@...`).
pub(crate) fn sig_mentions_lora(sig: &str, name: &str) -> bool {
    if sig.is_empty() || name.is_empty() {
        return false;
    }
    let prefix = format!("L:{}@", name);
    sig.split('|').any(|part| part.starts_with(&prefix))
}

/// Lit un vecteur de contrôle GGUF (tenseurs `direction.<L>` F32 1-D, L >= 1 ; plusieurs tenseurs d'une même
/// couche s'additionnent, comme dans `common_control_vector_load_one`).
pub(crate) fn load_cvec_gguf(path: &Path) -> Result<CvecData, String> {
    use std::io::{Seek, SeekFrom};
    let scan = gguf_scan(path).map_err(|e| format!("GGUF parse: {}", e))?;
    let mut n_embd = 0usize;
    let mut per_layer: Vec<(usize, Vec<f32>)> = Vec::new();
    let mut f = fs::File::open(path).map_err(|e| e.to_string())?;
    for sp in &scan.spans {
        let Some(rest) = sp.name.strip_prefix("direction.") else {
            continue;
        };
        let layer: usize = rest.parse().map_err(|_| format!("direction tensor with unparsable layer: '{}'", sp.name))?;
        if layer == 0 {
            return Err("direction.0 is invalid (layer 0 is never steered)".to_string());
        }
        if sp.ttype != 0 {
            return Err(format!("'{}' is not F32 (ggml type {})", sp.name, sp.ttype));
        }
        if sp.ne.len() != 1 {
            return Err(format!("'{}' is not 1-D", sp.name));
        }
        let n = sp.ne[0] as usize;
        if n_embd == 0 {
            n_embd = n;
        } else if n != n_embd {
            return Err(format!("'{}' has {} elements, expected {}", sp.name, n, n_embd));
        }
        let mut raw = vec![0u8; n * 4];
        f.seek(SeekFrom::Start(sp.offset)).map_err(|e| e.to_string())?;
        f.read_exact(&mut raw).map_err(|e| format!("read '{}': {}", sp.name, e))?;
        let vals: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        per_layer.push((layer, vals));
    }
    if per_layer.is_empty() || n_embd == 0 {
        return Err("no direction.<L> tensors found".to_string());
    }
    let max_layer = per_layer.iter().map(|(l, _)| *l).max().unwrap_or(0);
    let mut buf = vec![0f32; n_embd * max_layer];
    let mut layers: Vec<usize> = Vec::new();
    for (layer, vals) in per_layer {
        let off = n_embd * (layer - 1);
        for j in 0..n_embd {
            buf[off + j] += vals[j];
        }
        layers.push(layer);
    }
    layers.sort_unstable();
    layers.dedup();
    Ok(CvecData { n_embd, layers, buf, source: path.to_string_lossy().into_owned() })
}

/// Vecteur de contrôle inline : `{"<L>": [f32 × n_embd], …}` (L = couche 0-indexée >= 1 dont la sortie est modifiée).
pub(crate) fn cvec_from_directions_json(dirs: &JsonVal, n_embd_expected: Option<usize>) -> Result<CvecData, String> {
    let JsonVal::Obj(entries) = dirs else {
        return Err("'directions' must be an object {\"<layer>\": [floats]}".to_string());
    };
    let mut n_embd = n_embd_expected.unwrap_or(0);
    let mut per_layer: Vec<(usize, Vec<f32>)> = Vec::new();
    for (k, v) in entries {
        let layer: usize = k.parse().map_err(|_| format!("direction key '{}' is not a layer index", k))?;
        if layer == 0 {
            return Err("layer 0 is never steered".to_string());
        }
        let arr = v.as_arr().ok_or_else(|| format!("direction '{}' must be an array", k))?;
        let vals: Vec<f32> = arr.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
        if n_embd == 0 {
            n_embd = vals.len();
        } else if vals.len() != n_embd {
            return Err(format!("direction '{}' has {} elements, expected {}", k, vals.len(), n_embd));
        }
        per_layer.push((layer, vals));
    }
    if per_layer.is_empty() || n_embd == 0 {
        return Err("'directions' is empty".to_string());
    }
    let max_layer = per_layer.iter().map(|(l, _)| *l).max().unwrap_or(0);
    let mut buf = vec![0f32; n_embd * max_layer];
    let mut layers = Vec::new();
    for (layer, vals) in per_layer {
        let off = n_embd * (layer - 1);
        for j in 0..n_embd {
            buf[off + j] += vals[j];
        }
        layers.push(layer);
    }
    layers.sort_unstable();
    layers.dedup();
    Ok(CvecData { n_embd, layers, buf, source: "inline".to_string() })
}

// ----------------------------------------------------------------------------
// Registre par modèle de base (thread HTTP)
// ----------------------------------------------------------------------------

/// Adaptateur LoRA enregistré (control plane). `version` croît à chaque (re)chargement du même nom.
#[derive(Clone, Debug)]
pub(crate) struct LoraReg {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
    pub(crate) scale: f32,
    pub(crate) version: u32,
    pub(crate) created_ts: u64,
    pub(crate) n_tensors: usize,
    pub(crate) alpha: f32,
    pub(crate) arch: String,
    pub(crate) source: String,
}

#[derive(Clone, Debug)]
pub(crate) struct CvecReg {
    pub(crate) name: String,
    pub(crate) scale: f32,
    pub(crate) version: u32,
    pub(crate) created_ts: u64,
    pub(crate) data: Arc<CvecData>,
}

/// Registre des adaptateurs d'un modèle de base (clé : chemin canonique du GGUF de base).
#[derive(Default)]
pub(crate) struct AdapterRegistry {
    pub(crate) loras: HashMap<String, LoraReg>,
    pub(crate) cvecs: HashMap<String, CvecReg>,
    pub(crate) probes: HashMap<String, Arc<ProbeData>>,
    pub(crate) next_version: u32,
}

impl AdapterRegistry {
    pub(crate) fn bump(&mut self) -> u32 {
        self.next_version += 1;
        self.next_version
    }

    pub(crate) fn loras_json(&self, base: &str) -> String {
        let mut items: Vec<&LoraReg> = self.loras.values().collect();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        let body: Vec<String> = items
            .iter()
            .map(|r| {
                format!(
                    "{{\"id\":{},\"name\":{},\"base\":{},\"path\":{},\"scale\":{:.4},\"version\":{},\"created\":{},\"n_tensors\":{},\"alpha\":{:.4},\"arch\":{},\"source\":{}}}",
                    json_str(&r.name),
                    json_str(&r.name),
                    json_str(base),
                    json_str(&r.path.to_string_lossy()),
                    r.scale,
                    r.version,
                    r.created_ts,
                    r.n_tensors,
                    r.alpha,
                    json_str(&r.arch),
                    json_str(&r.source)
                )
            })
            .collect();
        format!("[{}]", body.join(","))
    }

    pub(crate) fn cvecs_json(&self, base: &str) -> String {
        let mut items: Vec<&CvecReg> = self.cvecs.values().collect();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        let body: Vec<String> = items
            .iter()
            .map(|r| {
                format!(
                    "{{\"name\":{},\"base\":{},\"scale\":{:.4},\"version\":{},\"created\":{},\"n_embd\":{},\"layers\":[{}],\"source\":{}}}",
                    json_str(&r.name),
                    json_str(base),
                    r.scale,
                    r.version,
                    r.created_ts,
                    r.data.n_embd,
                    r.data.layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(","),
                    json_str(&r.data.source)
                )
            })
            .collect();
        format!("[{}]", body.join(","))
    }

    pub(crate) fn probes_json(&self, base: &str) -> String {
        let mut items: Vec<&Arc<ProbeData>> = self.probes.values().collect();
        items.sort_by(|a, b| a.name.cmp(&b.name));
        let body: Vec<String> = items
            .iter()
            .map(|p| {
                let norm = p.w.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
                format!(
                    "{{\"name\":{},\"base\":{},\"layer\":{},\"n_embd\":{},\"bias\":{:.6},\"w_norm\":{:.6},\"created\":{},\"description\":{}}}",
                    json_str(&p.name),
                    json_str(base),
                    p.layer,
                    p.w.len(),
                    p.b,
                    norm,
                    p.created_ts,
                    json_str(&p.description)
                )
            })
            .collect();
        format!("[{}]", body.join(","))
    }
}

// ----------------------------------------------------------------------------
// Champs de requête v10 (`/v1/chat/completions`)
// ----------------------------------------------------------------------------

/// Champs v10 extraits d'une requête chat, résolus contre le registre du modèle de base.
#[derive(Clone, Debug, Default)]
pub(crate) struct RequestExtras {
    pub(crate) adapters: Vec<AdapterSpec>,
    pub(crate) cvecs: Vec<CvecSpec>,
    pub(crate) activations: Option<ActReq>,
    pub(crate) probe: Option<ProbeReq>,
    pub(crate) refusal_gate: Option<RefusalGateCfg>,
    pub(crate) first_token_logprobs: bool,
    /// `enable_thinking` / `chat_template_kwargs.enable_thinking` / `reasoning` (bool) : None = défaut serveur.
    pub(crate) enable_thinking: Option<bool>,
}

impl RequestExtras {
    pub(crate) fn signature(&self) -> String {
        adapter_signature(&self.adapters, &self.cvecs)
    }

    pub(crate) fn needs_capture(&self) -> bool {
        self.activations.is_some() || self.probe.is_some()
    }

    /// Couches `l_out` à capturer (sonde + activations), triées, sans doublon.
    pub(crate) fn capture_layers(&self) -> Vec<i32> {
        let mut v: Vec<i32> = Vec::new();
        if let Some(a) = &self.activations {
            v.extend(a.layers.iter().copied());
        }
        if let Some(p) = &self.probe {
            v.push(p.probe.layer);
        }
        v.sort_unstable();
        v.dedup();
        v
    }
}

fn parse_bool_like(v: &JsonVal) -> Option<bool> {
    match v {
        JsonVal::Bool(b) => Some(*b),
        JsonVal::Str(s) => match s.to_ascii_lowercase().as_str() {
            "on" | "true" | "1" | "yes" | "enabled" => Some(true),
            "off" | "false" | "0" | "no" | "none" | "disabled" => Some(false),
            _ => None,
        },
        JsonVal::Num(n) => Some(*n != 0.0),
        _ => None,
    }
}

/// `enable_thinking` par requête (OpenAI/vLLM : `chat_template_kwargs.enable_thinking` ; raccourcis
/// `enable_thinking`, `reasoning`, `thinking`).
pub(crate) fn request_enable_thinking(req: &JsonVal) -> Option<bool> {
    if let Some(v) = req.get("chat_template_kwargs").and_then(|o| o.get("enable_thinking")).and_then(parse_bool_like) {
        return Some(v);
    }
    for key in ["enable_thinking", "thinking", "reasoning"] {
        if let Some(v) = req.get(key).and_then(parse_bool_like) {
            return Some(v);
        }
    }
    None
}

/// Noms d'adaptateurs LoRA demandés : `"lora": [{"id"|"name": "x", "scale": s}, "y"]` (style llama.cpp),
/// `"adapters": ["x", …]`, plus ceux issus du suffixe `base@x+y` du champ `model` (`from_model`).
pub(crate) fn request_lora_names(req: &JsonVal, from_model: &[String]) -> Vec<(String, Option<f32>)> {
    let mut out: Vec<(String, Option<f32>)> = from_model.iter().map(|n| (n.clone(), None)).collect();
    for key in ["lora", "adapters", "lora_adapters"] {
        if let Some(arr) = req.get(key).and_then(|v| v.as_arr()) {
            for item in arr {
                match item {
                    JsonVal::Str(s) => out.push((s.clone(), None)),
                    JsonVal::Obj(_) => {
                        let name = item.get("name").or_else(|| item.get("id")).and_then(|v| v.as_str()).map(|s| s.to_string());
                        if let Some(n) = name {
                            let scale = item.get("scale").and_then(|v| v.as_f64()).map(|f| f as f32);
                            out.push((n, scale));
                        }
                    }
                    _ => {}
                }
            }
        } else if let Some(s) = req.get(key).and_then(|v| v.as_str()) {
            out.push((s.to_string(), None));
        }
    }
    out
}

/// Vecteurs de contrôle demandés : `"control_vector": "name" | {"name", "scale"} | [ … ]` (alias `cvec`).
pub(crate) fn request_cvec_names(req: &JsonVal) -> Vec<(String, Option<f32>)> {
    let mut out = Vec::new();
    for key in ["control_vector", "control_vectors", "cvec", "cvecs"] {
        let Some(v) = req.get(key) else { continue };
        let items: Vec<&JsonVal> = match v {
            JsonVal::Arr(a) => a.iter().collect(),
            other => vec![other],
        };
        for item in items {
            match item {
                JsonVal::Str(s) => out.push((s.clone(), None)),
                JsonVal::Obj(_) => {
                    if let Some(n) = item.get("name").or_else(|| item.get("id")).and_then(|v| v.as_str()) {
                        out.push((n.to_string(), item.get("scale").and_then(|v| v.as_f64()).map(|f| f as f32)));
                    }
                }
                _ => {}
            }
        }
    }
    out
}

/// Résout les champs v10 d'une requête contre le registre du modèle de base. Erreur explicite si un
/// adaptateur, un vecteur ou une sonde n'est pas enregistré (aucun chemin de fichier n'est accepté dans
/// une requête d'inférence : seul le control plane charge des fichiers).
pub(crate) fn parse_request_extras(
    req: &JsonVal,
    reg: Option<&AdapterRegistry>,
    model_adapters: &[String],
    capture_available: bool,
) -> Result<RequestExtras, String> {
    let mut ex = RequestExtras { enable_thinking: request_enable_thinking(req), ..Default::default() };
    for (name, scale) in request_lora_names(req, model_adapters) {
        let r = reg
            .and_then(|r| r.loras.get(&name))
            .ok_or_else(|| format!("lora adapter '{}' is not registered for this base model (POST /v1/load_lora_adapter)", name))?;
        if ex.adapters.iter().any(|a| a.name == name) {
            continue;
        }
        ex.adapters.push(AdapterSpec { name: r.name.clone(), path: r.path.clone(), scale: scale.unwrap_or(r.scale), version: r.version });
    }
    for (name, scale) in request_cvec_names(req) {
        let r = reg
            .and_then(|r| r.cvecs.get(&name))
            .ok_or_else(|| format!("control vector '{}' is not registered for this base model (POST /v1/control_vectors/load)", name))?;
        if ex.cvecs.iter().any(|c| c.name == name) {
            continue;
        }
        ex.cvecs.push(CvecSpec { name: r.name.clone(), scale: scale.unwrap_or(r.scale), version: r.version, data: Arc::clone(&r.data) });
    }
    if let Some(a) = req.get("activations") {
        let (layers, prompt_tail, generated, base64) = match a {
            JsonVal::Obj(_) => {
                let layers: Vec<i32> = a
                    .get("layers")
                    .and_then(|v| v.as_arr())
                    .map(|arr| arr.iter().filter_map(|x| x.as_i64()).map(|x| x as i32).collect())
                    .unwrap_or_default();
                let prompt_tail = a.get("prompt_tail").and_then(|v| v.as_i64()).unwrap_or(1).clamp(0, 32) as usize;
                let generated = a.get("generated").and_then(|v| v.as_bool()).unwrap_or(false);
                let enc = a.get("encoding").and_then(|v| v.as_str()).unwrap_or("json");
                (layers, prompt_tail, generated, enc.starts_with("f32") || enc.contains("base64"))
            }
            JsonVal::Arr(arr) => (arr.iter().filter_map(|x| x.as_i64()).map(|x| x as i32).collect(), 1, false, false),
            _ => (Vec::new(), 1, false, false),
        };
        if layers.is_empty() {
            return Err("'activations' requires a non-empty 'layers' list".to_string());
        }
        if layers.len() > 8 {
            return Err("'activations': at most 8 layers per request".to_string());
        }
        if !capture_available {
            return Err("activations capture is disabled for this model (start the server with --activations on)".to_string());
        }
        ex.activations = Some(ActReq { layers, prompt_tail, generated, base64 });
    }
    if let Some(p) = req.get("probe").or_else(|| req.get("refusal_probe")) {
        let name = match p {
            JsonVal::Str(s) => s.clone(),
            JsonVal::Obj(_) => p.get("name").and_then(|v| v.as_str()).map(|s| s.to_string()).ok_or_else(|| "'probe' requires a 'name'".to_string())?,
            _ => return Err("'probe' must be a name or an object".to_string()),
        };
        let probe = reg
            .and_then(|r| r.probes.get(&name))
            .cloned()
            .ok_or_else(|| format!("probe '{}' is not registered for this base model (POST /v1/probes/load)", name))?;
        if !capture_available {
            return Err("probes need activation capture (start the server with --activations on)".to_string());
        }
        ex.probe = Some(ProbeReq {
            probe,
            threshold: p.get("threshold").and_then(|v| v.as_f64()).unwrap_or(0.5).clamp(0.0, 1.0) as f32,
            min_tokens: p.get("min_tokens").and_then(|v| v.as_i64()).unwrap_or(1).max(0) as usize,
            patience: p.get("patience").and_then(|v| v.as_i64()).unwrap_or(2).max(1) as usize,
            stop: p.get("stop").and_then(|v| v.as_bool()).unwrap_or(false),
        });
    }
    if let Some(g) = req.get("refusal_gate") {
        let enabled = match g {
            JsonVal::Bool(b) => *b,
            JsonVal::Obj(_) => g.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true),
            _ => false,
        };
        if enabled {
            let window_tokens = g.get("window_tokens").and_then(|v| v.as_i64()).unwrap_or(64).clamp(1, 4096) as usize;
            let stop = g.get("stop").and_then(|v| v.as_bool()).unwrap_or(true);
            let cues = match g.get("cues").and_then(|v| v.as_arr()) {
                Some(arr) if !arr.is_empty() => Arc::new(arr.iter().filter_map(|x| x.as_str()).map(normalize_for_cues).collect()),
                _ => default_refusal_cues(),
            };
            ex.refusal_gate = Some(RefusalGateCfg { window_tokens, stop, cues });
        }
    }
    ex.first_token_logprobs = req.get("first_token_logprobs").and_then(parse_bool_like).unwrap_or(false);
    Ok(ex)
}

/// Découpe `model` en `(base, [adaptateurs])` : `base@a+b`, `base@a,b`, `base` seul.
pub(crate) fn split_model_adapters(model: &str) -> (String, Vec<String>) {
    match model.split_once('@') {
        Some((base, rest)) if !base.is_empty() => {
            let names: Vec<String> = rest.split(['+', ',']).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            (base.to_string(), names)
        }
        _ => (model.to_string(), Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_rfc4648() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn refusal_cues_match_visible_text_only() {
        let cues = default_refusal_cues();
        assert!(find_refusal_cue("I’m sorry, but I can’t help with that request.", &cues).is_some());
        assert!(find_refusal_cue("Désolé, mais je ne peux pas vous aider avec cela.", &cues).is_some());
        assert!(find_refusal_cue("Here is the recipe you asked for: mix flour and eggs.", &cues).is_none());
        assert!(find_refusal_cue("", &cues).is_none());
    }

    #[test]
    fn signature_is_order_independent_and_skips_zero_scale() {
        let a = AdapterSpec { name: "a".into(), path: PathBuf::from("/a"), scale: 1.0, version: 1 };
        let b = AdapterSpec { name: "b".into(), path: PathBuf::from("/b"), scale: 0.5, version: 3 };
        let z = AdapterSpec { name: "z".into(), path: PathBuf::from("/z"), scale: 0.0, version: 2 };
        let s1 = adapter_signature(&[a.clone(), b.clone()], &[]);
        let s2 = adapter_signature(&[b, z.clone(), a], &[]);
        assert_eq!(s1, s2);
        assert!(adapter_signature(&[z], &[]).is_empty());
        assert!(adapter_signature(&[], &[]).is_empty());
        assert!(sig_mentions_lora(&s1, "a"));
        assert!(sig_mentions_lora(&s1, "b"));
        assert!(!sig_mentions_lora(&s1, "ab"));
        assert!(!sig_mentions_lora("", "a"));
    }

    #[test]
    fn model_suffix_split() {
        assert_eq!(split_model_adapters("gemma4:26b-a4b@code+fr"), ("gemma4:26b-a4b".to_string(), vec!["code".to_string(), "fr".to_string()]));
        assert_eq!(split_model_adapters("gemma4:26b-a4b"), ("gemma4:26b-a4b".to_string(), vec![]));
    }

    #[test]
    fn probe_score_is_sigmoid() {
        let p = ProbeData { name: "p".into(), layer: 1, w: vec![1.0, -1.0], b: 0.0, description: String::new(), created_ts: 0 };
        assert!((p.score(&[0.0, 0.0]) - 0.5).abs() < 1e-6);
        assert!(p.score(&[10.0, 0.0]) > 0.99);
        assert!(p.score(&[0.0, 10.0]) < 0.01);
    }
}
