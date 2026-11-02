//! Moteur d'inférence par modèle (v5).
//!
//! Chaque modèle chargé possède un thread dédié qui détient le contexte `llama` et sert jusqu'à
//! N séquences simultanées (slots, `-np N`) par **batching continu** : à chaque pas, un seul
//! `llama_decode` contient un token par séquence en décodage plus des morceaux de prompt des
//! séquences en prefill. Les requêtes vers des modèles différents s'exécutent en parallèle
//! (un thread par modèle) au lieu d'être sérialisées par le verrou global de la v3.
//!
//! Le thread garde aussi un **cache de prompts en RAM** (`--cache-ram`) : avant d'écraser le KV
//! d'un slot, son état est sauvegardé (`llama_state_seq_get_data`) ; une requête qui partage un long
//! préfixe avec une entrée du cache la restaure (`llama_state_seq_set_data`) au lieu de recalculer.
//!
//! v5 :
//! - **budget mémoire global** ([`MemBudget`]) : le cache de prompts et les checkpoints SWA comptent dans
//!   `--mem-budget-mib` avec les poids et le surcoût KV/calcul des modèles ; en dépassement, le moteur libère
//!   ses entrées de cache LRU (puis les checkpoints des slots inactifs) — avant toute éviction de modèle ;
//! - **décodage spéculatif n-gram** (`--spec-type ngram-simple|ngram-map-k|ngram-mod`, mêmes algorithmes et
//!   défauts que llama.cpp) : les tokens proposés par l'historique sont vérifiés dans le même `llama_decode`
//!   que le token courant ; les drafts rejetés sont retirés du KV (`llama_memory_seq_rm`). Chaque token est
//!   échantillonné exactement comme en décodage normal (même graine, mêmes pénalités).
//!
//! v9 :
//! - **trace visuelle des états** ([`crate::trace`]) : une séquence tracée (`"trace": true`, `--trace all`) publie
//!   à chaque pas son état (token, K candidats, entropies, projection U-Space, drafts, checkpoints, prefill) et le
//!   moteur publie l'état de ses slots KV et la durée de chaque `llama_decode` (`step`) ; flux temps réel SSE,
//!   relecture et fourche depuis une étape (`trace_fork` : le prompt et les N premiers tokens générés d'une
//!   session sont rejoués tels quels, le cache de préfixe du slot rend la fourche quasi gratuite).

use super::*;
use crate::adapters::{f32_json_array, f32_to_base64, find_refusal_cue, ActReq, CvecSpec, ProbeReq, RefusalGateCfg, RequestExtras};
use crate::trace::{SeqTrace, TraceReq};
use crate::uspace::{USpaceAcc, USpaceGateCfg, USPACE_TOPK};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;

extern "C" {
    fn llama_state_seq_get_size_ext(ctx: *mut c_void, seq_id: i32, flags: u32) -> usize;
    fn llama_state_seq_get_data_ext(ctx: *mut c_void, dst: *mut u8, size: usize, seq_id: i32, flags: u32) -> usize;
    fn llama_state_seq_set_data_ext(ctx: *mut c_void, src: *const u8, size: usize, dest_seq_id: i32, flags: u32) -> usize;
    fn rs_batch_clear(b: *mut c_void);
    fn rs_batch_add(b: *mut c_void, token: i32, pos: i32, seq_id: i32, logits: i32);
    fn rs_batch_decode(ctx: *mut c_void, b: *mut c_void) -> i32;
    fn rs_llama_sync(ctx: *mut c_void);
    // --- v10 : adaptateurs LoRA, vecteurs de contrôle, activations, logits bruts ---
    fn rs_llama_lora_load(model: *mut c_void, path: *const c_char) -> *mut c_void;
    pub(crate) fn rs_llama_lora_free(adapter: *mut c_void);
    fn rs_llama_set_loras(ctx: *mut c_void, adapters: *mut *mut c_void, scales: *mut f32, n: i32) -> i32;
    fn rs_llama_set_cvec(ctx: *mut c_void, data: *const f32, len: i64, n_embd: i32, il_start: i32, il_end: i32) -> i32;
    fn rs_llama_act_configure(ctx: *mut c_void, layers: *const i32, n: i32) -> i32;
    fn rs_llama_act_set(ctx: *mut c_void, enabled: i32) -> i32;
    fn rs_llama_act_begin(ctx: *mut c_void, want: *const i32, n_want: i32) -> i32;
    fn rs_llama_act_get(ctx: *mut c_void, layer: i32, tok_idx: i32, out: *mut f32, cap: i32) -> i32;
    fn rs_llama_get_logits(ctx: *mut c_void, model: *const c_void, idx: i32, out: *mut f32, cap: i32) -> i32;
}

/// v10 : nombre maximal de couches capturées simultanément par contexte (= RS_ACT_MAX_LAYERS du shim C).
pub(crate) const ACT_MAX_LAYERS: usize = 8;
/// v10 : nombre maximal de tokens dont les activations sont conservées par `llama_decode` (= RS_ACT_WANT_MAX).
const ACT_WANT_MAX: usize = 64;
/// v10 : pas consécutifs accordés à une signature d'adaptateurs quand d'autres signatures attendent (équité).
const SIG_SLICE_STEPS: u64 = 32;

/// Taille maximale d'un morceau de prefill quand des séquences sont en cours de décodage : borne la latence
/// par token des autres requêtes (un morceau de 2 048 tokens coûte ~3.4 s sur gemma4). v7 : configurable par
/// `--prefill-chunk` (défaut 512), lue dans `LoadedModel::prefill_chunk`.

/// État complet (toutes les couches) / partiel (couches SWA seulement), cf. llama.h.
const STATE_FULL: u32 = 0;
const STATE_PARTIAL_ONLY: u32 = 1;
/// Checkpoints de fin de prompt, comme llama-server (PR #20288) : 4 + n_ubatch et 4 tokens avant la fin.
/// v7 : dérivés du n_ubatch effectif (`-ub`) au lieu de la constante 512.
fn ckpt_tail_offsets(n_ubatch: usize) -> [usize; 2] {
    [4 + n_ubatch, 4]
}
/// Écart minimal entre deux checkpoints d'une même séquence ; taille minimale d'un préfixe checkpointé
/// (en dessous, recalculer coûte < 0,4 s et couper le prefill ajouterait des passes à chaque requête courte).
const CKPT_MIN_STEP: usize = 64;
const CKPT_MIN_TOKENS: usize = 256;
/// Table de hachage partagée de ngram-mod (comme llama.cpp : 4 Mi entrées i32 = 16 MiB).
const NGRAM_MOD_TABLE: usize = 4 * 1024 * 1024;

// ----------------------------------------------------------------------------
// Budget mémoire global (v5)
// ----------------------------------------------------------------------------

/// Budget mémoire partagé par l'état serveur et tous les moteurs.
/// - part **statique** (tenue par l'état serveur, sous son verrou) : poids projetés + surcoût KV/calcul des
///   modèles résidents, réservations des chargements en cours, modèles en cours d'arrêt ;
/// - part **dynamique** (publiée par chaque moteur) : cache de prompts + checkpoints SWA (+ table ngram-mod).
///
/// Invariant visé : `statique + dynamique <= budget`. Les moteurs le rétablissent en libérant leur cache.
pub(crate) struct MemBudget {
    pub(crate) budget: u64,
    pub(crate) static_used: AtomicU64,
    pub(crate) dynamic_used: AtomicU64,
    pub(crate) peak_used: AtomicU64,
    /// Entrées de cache / checkpoints libérés pour respecter le budget, et octets correspondants.
    pub(crate) trimmed_entries: AtomicU64,
    pub(crate) trimmed_bytes: AtomicU64,
    /// Sauvegardes de cache refusées faute de place dans le budget global.
    pub(crate) save_skips: AtomicU64,
}

impl MemBudget {
    pub(crate) fn new(budget: u64) -> Self {
        Self {
            budget,
            static_used: AtomicU64::new(0),
            dynamic_used: AtomicU64::new(0),
            peak_used: AtomicU64::new(0),
            trimmed_entries: AtomicU64::new(0),
            trimmed_bytes: AtomicU64::new(0),
            save_skips: AtomicU64::new(0),
        }
    }

    pub(crate) fn used(&self) -> u64 {
        self.static_used.load(Ordering::Acquire) + self.dynamic_used.load(Ordering::Acquire)
    }

    /// Octets au-delà du budget (0 si respecté).
    pub(crate) fn over_by(&self) -> u64 {
        self.used().saturating_sub(self.budget)
    }

    pub(crate) fn note_peak(&self) {
        self.peak_used.fetch_max(self.used(), Ordering::Relaxed);
    }

    /// Publie la part dynamique d'un moteur (`slot` = son compteur) et met à jour le total.
    fn publish(&self, slot: &AtomicU64, new: u64) {
        let old = slot.swap(new, Ordering::AcqRel);
        if new >= old {
            self.dynamic_used.fetch_add(new - old, Ordering::AcqRel);
        } else {
            self.dynamic_used.fetch_sub(old - new, Ordering::AcqRel);
        }
        self.note_peak();
    }

    /// Part dynamique maximale d'un moteur dont la part actuelle est `mine`.
    fn allowance_for(&self, mine: u64) -> u64 {
        let others = self.dynamic_used.load(Ordering::Acquire).saturating_sub(mine);
        self.budget.saturating_sub(self.static_used.load(Ordering::Acquire)).saturating_sub(others)
    }

    pub(crate) fn json(&self) -> String {
        let used = self.used();
        format!(
            "{{\"budget_mib\":{:.0},\"static_mib\":{:.1},\"dynamic_mib\":{:.1},\"used_mib\":{:.1},\"headroom_mib\":{:.1},\"peak_used_mib\":{:.1},\"trimmed_entries\":{},\"trimmed_mib\":{:.1},\"save_skips\":{}}}",
            self.budget as f64 / MIB,
            self.static_used.load(Ordering::Acquire) as f64 / MIB,
            self.dynamic_used.load(Ordering::Acquire) as f64 / MIB,
            used as f64 / MIB,
            (self.budget as f64 - used as f64) / MIB,
            self.peak_used.load(Ordering::Relaxed) as f64 / MIB,
            self.trimmed_entries.load(Ordering::Relaxed),
            self.trimmed_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.save_skips.load(Ordering::Relaxed)
        )
    }
}

// ----------------------------------------------------------------------------
// Décodage spéculatif n-gram (v5) — mêmes algorithmes que common/ngram-map.cpp et ngram-mod.cpp
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpecType {
    Off,
    NgramSimple,
    NgramMapK,
    NgramMod,
}

impl SpecType {
    pub(crate) fn name(self) -> &'static str {
        match self {
            SpecType::Off => "none",
            SpecType::NgramSimple => "ngram-simple",
            SpecType::NgramMapK => "ngram-map-k",
            SpecType::NgramMod => "ngram-mod",
        }
    }
}

/// Valeur de `--spec-type` / `speculative.type` (liste séparée par des virgules : premier type n-gram reconnu).
/// `None` si aucun type pris en charge (les types à modèle de brouillon — draft, eagle3, mtp — ne le sont pas).
pub(crate) fn parse_spec_type(s: &str) -> Option<SpecType> {
    let mut saw_none = false;
    for part in s.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "0" | "false" | "" => saw_none = true,
            "ngram-simple" | "ngram_simple" | "ngram" | "simple" => return Some(SpecType::NgramSimple),
            "ngram-map-k" | "ngram_map_k" | "ngram-map-k4v" | "ngram_map_k4v" | "ngram-cache" | "ngram_cache" => {
                return Some(SpecType::NgramMapK)
            }
            "ngram-mod" | "ngram_mod" => return Some(SpecType::NgramMod),
            _ => {}
        }
    }
    if saw_none {
        Some(SpecType::Off)
    } else {
        None
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SpecParams {
    pub(crate) kind: SpecType,
    /// ngram-simple / ngram-map-k : taille du n-gramme cherché et longueur max du draft (llama.cpp : 12 / 48).
    pub(crate) size_n: usize,
    pub(crate) size_m: usize,
    /// ngram-map-k : occurrences minimales de la clé dans l'historique.
    pub(crate) min_hits: usize,
    /// ngram-mod : taille du n-gramme haché, draft max, draft min (llama.cpp : 24 / 64 / 48).
    pub(crate) mod_n_match: usize,
    pub(crate) mod_n_max: usize,
    pub(crate) mod_n_min: usize,
    /// Plafond supplémentaire du draft (`--draft-max`, `speculative.n_max`), 0 = aucun.
    pub(crate) n_max_cap: usize,
    /// Longueur minimale d'un draft (`--draft-min`, `speculative.n_min`), 0 = règle de l'algorithme.
    pub(crate) n_min: usize,
}

impl SpecParams {
    pub(crate) fn defaults(kind: SpecType) -> Self {
        Self { kind, size_n: 12, size_m: 48, min_hits: 1, mod_n_match: 24, mod_n_max: 64, mod_n_min: 48, n_max_cap: 0, n_min: 0 }
    }

    /// Longueur maximale d'un draft (tokens proposés par pas de décodage).
    pub(crate) fn max_draft(&self) -> usize {
        let base = match self.kind {
            SpecType::Off => 0,
            SpecType::NgramSimple | SpecType::NgramMapK => self.size_m,
            SpecType::NgramMod => self.mod_n_max,
        };
        if self.n_max_cap > 0 {
            base.min(self.n_max_cap)
        } else {
            base
        }
    }

    /// Longueur minimale d'un draft : règle de llama.cpp (ngram-simple : n ; ngram-mod : n_min ; map-k : 1),
    /// bornée par le draft maximal.
    pub(crate) fn min_draft(&self) -> usize {
        let rule = if self.n_min > 0 {
            self.n_min
        } else {
            match self.kind {
                SpecType::Off => 0,
                SpecType::NgramSimple => self.size_n,
                SpecType::NgramMapK => 1,
                SpecType::NgramMod => self.mod_n_min,
            }
        };
        rule.min(self.max_draft()).max(1)
    }

    pub(crate) fn json(&self) -> String {
        format!(
            "{{\"type\":\"{}\",\"size_n\":{},\"size_m\":{},\"min_hits\":{},\"mod_n_match\":{},\"mod_n_max\":{},\"mod_n_min\":{},\"n_max_cap\":{},\"n_min\":{},\"max_draft\":{},\"min_draft\":{}}}",
            self.kind.name(),
            self.size_n,
            self.size_m,
            self.min_hits,
            self.mod_n_match,
            self.mod_n_max,
            self.mod_n_min,
            self.n_max_cap,
            self.n_min,
            self.max_draft(),
            if self.kind == SpecType::Off { 0 } else { self.min_draft() }
        )
    }
}

/// Table ngram-mod partagée par les séquences d'un modèle : hachage d'un n-gramme -> token suivant.
struct NgramMod {
    n: usize,
    entries: Vec<i32>,
    used: usize,
}

impl NgramMod {
    fn new(n: usize) -> Self {
        Self { n: n.max(1), entries: vec![-1; NGRAM_MOD_TABLE], used: 0 }
    }

    fn bytes(&self) -> u64 {
        (self.entries.len() * std::mem::size_of::<i32>()) as u64
    }

    #[inline]
    fn idx(&self, toks: &[i32]) -> usize {
        let mut r: u64 = 0;
        for &t in &toks[..self.n] {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(t as i64 as u64);
        }
        (r % self.entries.len() as u64) as usize
    }

    /// `toks` = n tokens de clé + le token suivant.
    fn add(&mut self, toks: &[i32]) {
        let i = self.idx(toks);
        if self.entries[i] < 0 {
            self.used += 1;
        }
        self.entries[i] = toks[self.n];
    }

    fn get(&self, toks: &[i32]) -> i32 {
        self.entries[self.idx(toks)]
    }

    fn reset(&mut self) {
        self.entries.iter_mut().for_each(|e| *e = -1);
        self.used = 0;
    }

    fn occupancy(&self) -> f64 {
        self.used as f64 / self.entries.len() as f64
    }
}

/// État spéculatif d'une séquence.
struct SpecState {
    p: SpecParams,
    /// Tokens proposés placés dans le batch courant (après `last_token`).
    draft: Vec<i32>,
    // ngram-map-k : clé (hachage du n-gramme) -> (dernière position, occurrences) ; tokens acceptés au dernier
    // draft issu de chaque clé (longueur du prochain draft, comme llama.cpp).
    key_map: HashMap<u64, (usize, u32)>,
    key_acc: HashMap<u64, usize>,
    indexed_upto: usize,
    last_key: Option<u64>,
    // ngram-mod
    mod_begun: bool,
    mod_i_last: usize,
    mod_n_low: u32,
    // télémétrie
    drafted: usize,
    accepted: usize,
    steps: usize,
}

impl SpecState {
    fn new(p: SpecParams) -> Self {
        Self {
            p,
            draft: Vec::new(),
            key_map: HashMap::new(),
            key_acc: HashMap::new(),
            indexed_upto: 0,
            last_key: None,
            mod_begun: false,
            mod_i_last: 0,
            mod_n_low: 0,
            drafted: 0,
            accepted: 0,
            steps: 0,
        }
    }
}

#[inline]
fn key_hash(head: &[i32], tail: Option<i32>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in head.iter().chain(tail.iter()) {
        h = (h ^ (t as u32 as u64)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// ngram-simple (miroir de common_ngram_simple_draft) : le n-gramme formé des n-1 derniers tokens de
/// l'historique et du token échantillonné est cherché en remontant l'historique ; les tokens qui suivent
/// l'occurrence la plus récente forment le draft (au moins `min_len`, sinon aucun).
fn draft_simple(hist: &[i32], sampled: i32, n: usize, m_cfg: usize, cap: usize, min_len: usize, out: &mut Vec<i32>) {
    out.clear();
    let cur = hist.len();
    if n == 0 || cap == 0 || cur <= n + m_cfg + 1 {
        return;
    }
    let pat = &hist[cur + 1 - n..];
    let mut j = cur - n - 1;
    let mut found = 0usize;
    while j > 0 {
        if hist[j + n - 1] == sampled && &hist[j..j + n - 1] == pat {
            found = j;
            break;
        }
        j -= 1;
    }
    if found == 0 {
        return;
    }
    let copy = cap.min(cur - (found + n));
    if copy < min_len.max(1) {
        return;
    }
    out.extend_from_slice(&hist[found + n..found + n + copy]);
}

/// ngram-map-k (mode « clés seules » de common_ngram_map_draft) : index incrémental hachage -> occurrence la
/// plus récente ; la longueur du draft d'une clé est bornée par les tokens acceptés lors de son dernier draft.
fn draft_mapk(st: &mut SpecState, hist: &[i32], sampled: i32, cap: usize, min_len: usize, out: &mut Vec<i32>) {
    out.clear();
    st.last_key = None;
    let n = st.p.size_n.max(1);
    let cur = hist.len();
    if cur < n + 1 || cap == 0 {
        return;
    }
    // indexe les n-grammes complets ayant au moins un token de continuation (j + n < cur)
    let upto = cur - n;
    let mut j = st.indexed_upto;
    while j < upto {
        let h = key_hash(&hist[j..j + n], None);
        let e = st.key_map.entry(h).or_insert((j, 0));
        e.0 = j;
        e.1 = e.1.saturating_add(1);
        j += 1;
    }
    st.indexed_upto = st.indexed_upto.max(upto);
    let head = &hist[cur + 1 - n..];
    let h = key_hash(head, Some(sampled));
    let Some(&(pos, hits)) = st.key_map.get(&h) else { return };
    if (hits as usize) < st.p.min_hits.max(1) || pos + n >= cur {
        return;
    }
    // vérification (collisions de hachage)
    if hist[pos + n - 1] != sampled || &hist[pos..pos + n - 1] != head {
        return;
    }
    let acc_cap = st.key_acc.get(&h).copied().unwrap_or(usize::MAX);
    let copy = cap.min(acc_cap).min(cur - (pos + n));
    if copy == 0 || copy < min_len {
        return;
    }
    out.extend_from_slice(&hist[pos + n..pos + n + copy]);
    st.last_key = Some(h);
}

/// ngram-mod (miroir de common_speculative_impl_ngram_mod) : chaîne de Markov d'ordre n_match sur une table
/// de hachage partagée, alimentée par les prompts et les générations ; au moins `min_len` tokens, sinon rien.
fn draft_mod(st: &mut SpecState, table: &mut NgramMod, hist: &[i32], sampled: i32, cap: usize, min_len: usize, out: &mut Vec<i32>) {
    out.clear();
    let n = table.n;
    let cur = hist.len();
    if cur < n + 1 || cap == 0 {
        return;
    }
    if !st.mod_begun {
        for i in 0..cur - n {
            table.add(&hist[i..i + n + 1]);
        }
        st.mod_i_last = cur - n;
        st.mod_begun = true;
        if table.occupancy() > 0.25 {
            table.reset();
        }
    } else if st.mod_i_last + 32 < cur {
        for i in st.mod_i_last..cur - n {
            table.add(&hist[i..i + n + 1]);
        }
        st.mod_i_last = cur - n;
    }
    let mut ctxv: Vec<i32> = Vec::with_capacity(n + cap);
    ctxv.extend_from_slice(&hist[cur + 1 - n..]);
    ctxv.push(sampled);
    for i in 0..cap {
        let t = table.get(&ctxv[i..i + n]);
        if t < 0 {
            if i < min_len {
                return;
            }
            break;
        }
        ctxv.push(t);
    }
    out.extend_from_slice(&ctxv[n..]);
}

fn propose_draft(st: &mut SpecState, mod_table: &mut Option<NgramMod>, hist: &[i32], sampled: i32, cap: usize, min_len: usize) {
    let mut out = std::mem::take(&mut st.draft);
    match st.p.kind {
        SpecType::Off => out.clear(),
        SpecType::NgramSimple => draft_simple(hist, sampled, st.p.size_n.max(1), st.p.size_m, cap, min_len, &mut out),
        SpecType::NgramMapK => draft_mapk(st, hist, sampled, cap, min_len, &mut out),
        SpecType::NgramMod => {
            let n = st.p.mod_n_match.max(1);
            if mod_table.as_ref().map(|t| t.n != n).unwrap_or(true) {
                *mod_table = Some(NgramMod::new(n));
            }
            match mod_table.as_mut() {
                Some(t) => draft_mod(st, t, hist, sampled, cap, min_len, &mut out),
                None => out.clear(),
            }
        }
    }
    st.draft = out;
}

/// Retour d'expérience après vérification (comme les `accept()` de llama.cpp).
fn spec_feedback(st: &mut SpecState, mod_table: Option<&mut NgramMod>, drafted: usize, accepted: usize) {
    match st.p.kind {
        SpecType::NgramMapK => {
            if let Some(h) = st.last_key.take() {
                st.key_acc.insert(h, accepted);
            }
        }
        SpecType::NgramMod => {
            if drafted > 0 {
                if (accepted as f64) / (drafted as f64) < 0.25 {
                    st.mod_n_low += 1;
                    if st.mod_n_low >= 5 {
                        if let Some(t) = mod_table {
                            t.reset();
                        }
                        st.mod_n_low = 0;
                        st.mod_i_last = 0;
                    }
                } else {
                    st.mod_n_low = 0;
                }
            }
        }
        _ => {}
    }
}

fn spec_field<'a>(req: &'a JsonVal, flat: &str, nested: &str, short: &str) -> Option<&'a JsonVal> {
    req.get(flat)
        .or_else(|| req.get("speculative").and_then(|o| o.get(nested)))
        .or_else(|| if short.is_empty() { None } else { req.get(short) })
}

/// Paramètres spéculatifs effectifs d'une requête : défauts du serveur surchargés par les champs de
/// llama-server (`speculative.type`, `speculative.n_max`, `speculative.n_min`, `speculative.ngram_size_n`,
/// `speculative.ngram_size_m`, `speculative.ngram_min_hits`), leurs équivalents imbriqués
/// (`"speculative": {"type": …}`, `"speculative": false|true`) et les alias `spec_type`, `draft_max`, `draft_min`.
/// Sans capacité réservée au chargement (`capacity == 0`), le décodage spéculatif reste désactivé.
fn request_spec(req: &JsonVal, default: SpecParams, capacity: usize) -> SpecParams {
    let mut p = default;
    if capacity == 0 {
        p.kind = SpecType::Off;
        return p;
    }
    match req.get("speculative") {
        Some(JsonVal::Bool(false)) => {
            p.kind = SpecType::Off;
            return p;
        }
        Some(JsonVal::Bool(true)) => {
            if p.kind == SpecType::Off {
                p.kind = SpecType::NgramSimple;
            }
        }
        _ => {}
    }
    if let Some(t) = spec_field(req, "speculative.type", "type", "spec_type").and_then(|v| v.as_str()) {
        if let Some(k) = parse_spec_type(t) {
            p.kind = k;
        }
    }
    let num = |v: Option<&JsonVal>| v.and_then(|x| x.as_i64()).filter(|&x| x >= 0).map(|x| x as usize);
    if let Some(v) = num(spec_field(req, "speculative.n_max", "n_max", "draft_max")) {
        if v == 0 {
            p.kind = SpecType::Off;
        }
        p.n_max_cap = v;
    }
    if let Some(v) = num(spec_field(req, "speculative.n_min", "n_min", "draft_min")) {
        p.n_min = v;
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_size_n", "ngram_size_n", "")) {
        if v > 0 {
            p.size_n = v;
        }
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_size_m", "ngram_size_m", "")) {
        if v > 0 {
            p.size_m = v;
        }
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_min_hits", "ngram_min_hits", "")) {
        p.min_hits = v.max(1);
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_mod_n_match", "ngram_mod_n_match", "")) {
        if v > 0 {
            p.mod_n_match = v;
        }
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_mod_n_max", "ngram_mod_n_max", "")) {
        if v > 0 {
            p.mod_n_max = v;
        }
    }
    if let Some(v) = num(spec_field(req, "speculative.ngram_mod_n_min", "ngram_mod_n_min", "")) {
        p.mod_n_min = v;
    }
    p
}

// ----------------------------------------------------------------------------
// Checkpoints SWA (v4)
// ----------------------------------------------------------------------------

/// Checkpoint de contexte : état des couches SWA (fenêtre glissante) quand `n_tokens` tokens du slot
/// étaient évalués. Restaurer ce checkpoint permet de reprendre le prefill exactement à `n_tokens` alors
/// que la fenêtre SWA vivante ne couvre plus ce point (elle ne garde que les n_swa dernières positions).
pub(crate) struct Checkpoint {
    n_tokens: usize,
    data: Vec<u8>,
}

type Ckpt = Arc<Checkpoint>;

/// Paramètres du moteur liés au cache (fixes pour un modèle chargé).
#[derive(Clone, Copy)]
struct KvPolicy {
    /// Le modèle a une attention à fenêtre glissante non pleine (gemma4 sans --swa-full).
    swa: bool,
    n_swa: i32,
    max_ckpts: usize,
}

fn make_checkpoint(ctx: *mut c_void, seq_id: i32, n_tokens: usize) -> Option<Checkpoint> {
    let size = unsafe { llama_state_seq_get_size_ext(ctx, seq_id, STATE_PARTIAL_ONLY) };
    if size == 0 {
        return None;
    }
    let mut data = vec![0u8; size];
    // get_data_ext synchronise le contexte avant de lire le KV
    let n = unsafe { llama_state_seq_get_data_ext(ctx, data.as_mut_ptr(), size, seq_id, STATE_PARTIAL_ONLY) };
    if n == 0 {
        return None;
    }
    data.truncate(n);
    Some(Checkpoint { n_tokens, data })
}

fn load_checkpoint(ctx: *mut c_void, seq_id: i32, c: &Checkpoint) -> bool {
    unsafe { llama_state_seq_set_data_ext(ctx, c.data.as_ptr(), c.data.len(), seq_id, STATE_PARTIAL_ONLY) != 0 }
}

/// Longueur réutilisable d'un état KV (tokens couverts, début de fenêtre SWA `pos_min`, checkpoints) pour un
/// prompt : `(longueur, Some(i))` si le checkpoint `i` doit être restauré pour reprendre à cette longueur.
/// Au moins `tail_keep` tokens du prompt restent à évaluer (logits frais + capture éventuelle des K dernières positions).
fn reusable(tokens: &[i32], pos_min: i32, ckpts: &[Ckpt], prompt: &[i32], pol: KvPolicy, tail_keep: usize) -> (usize, Option<usize>) {
    let r = lcp_length(tokens, prompt).min(prompt.len().saturating_sub(tail_keep.max(1)));
    if r == 0 {
        return (0, None);
    }
    if !pol.swa || pos_min <= (r as i32 - pol.n_swa.max(1)).max(0) {
        return (r, None);
    }
    let mut best: Option<(usize, usize)> = None;
    for (i, c) in ckpts.iter().enumerate() {
        if c.n_tokens > 0 && c.n_tokens <= r && best.map(|b| c.n_tokens > b.1).unwrap_or(true) {
            best = Some((i, c.n_tokens));
        }
    }
    match best {
        Some((i, n)) => (n, Some(i)),
        None => (0, None),
    }
}

/// Frontières où couper le prefill pour y prendre un checkpoint : début du dernier message utilisateur,
/// puis 4 + n_ubatch et 4 tokens avant la fin du prompt (écart minimal CKPT_MIN_STEP, la plus tardive gagne).
fn checkpoint_bounds(n_prompt: usize, n_past: usize, user_start: usize, n_ubatch: usize) -> Vec<usize> {
    let mut cand: Vec<usize> = Vec::new();
    if user_start > 0 {
        cand.push(user_start);
    }
    for off in ckpt_tail_offsets(n_ubatch) {
        if n_prompt > off {
            cand.push(n_prompt - off);
        }
    }
    cand.retain(|&b| b > n_past && b >= CKPT_MIN_TOKENS && b < n_prompt);
    cand.sort_unstable();
    cand.dedup();
    let mut out: Vec<usize> = Vec::new();
    for b in cand.into_iter().rev() {
        if out.last().map(|&l| l - b >= CKPT_MIN_STEP).unwrap_or(true) {
            out.push(b);
        }
    }
    out.reverse();
    out
}

// ----------------------------------------------------------------------------
// Travaux, événements, statistiques
// ----------------------------------------------------------------------------

pub(crate) enum JobKind {
    Chat {
        prep: Box<Prepared>,
        stream: bool,
    },
    /// Réduit le cache de prompts de ce moteur à `target_bytes` (admission d'un autre modèle), puis applique
    /// le budget global ; `ack` reçoit les octets libérés.
    TrimCache {
        target_bytes: u64,
        ack: Option<mpsc::Sender<u64>>,
    },
    /// v10 : décharge un adaptateur LoRA du moteur (libère le `llama_adapter_lora*` dès qu'aucune séquence en vol
    /// ne l'utilise et purge les entrées KV/cache associées).
    UnloadLora {
        name: String,
        ack: Option<mpsc::Sender<bool>>,
    },
    Shutdown,
}

pub(crate) enum JobEvent {
    Started,
    /// Morceau de flux : texte (peut être vide à une frontière UTF-8) et logprobs du/des token(s) produits
    /// par ce pas quand la requête demande `logprobs` (v8 : auparavant absents des morceaux SSE).
    Delta {
        text: String,
        logprobs: Vec<TokenLogprobInfo>,
    },
    Done(Result<GenerationResult, String>),
}

pub(crate) struct Job {
    pub(crate) kind: JobKind,
    pub(crate) reply: Option<mpsc::Sender<JobEvent>>,
    pub(crate) enqueued: Instant,
}

#[derive(Default)]
pub(crate) struct EngineStats {
    /// Requêtes HTTP qui détiennent le canal du moteur et attendent sa réponse (incrémenté sous le
    /// verrou global) : un modèle avec des requêtes en vol n'est jamais évincé.
    pub(crate) inflight: AtomicUsize,
    pub(crate) active: AtomicUsize,
    pub(crate) queued: AtomicUsize,
    pub(crate) completed: AtomicU64,
    pub(crate) steps: AtomicU64,
    pub(crate) batch_tokens: AtomicU64,
    pub(crate) decode_tokens: AtomicU64,
    pub(crate) max_concurrent: AtomicUsize,
    pub(crate) cache_entries: AtomicUsize,
    /// Octets que libérerait la purge complète du cache (données + checkpoints non partagés avec un slot).
    pub(crate) cache_bytes: AtomicU64,
    pub(crate) cache_saves: AtomicU64,
    pub(crate) cache_restores: AtomicU64,
    pub(crate) decode_failures: AtomicU64,
    pub(crate) cancelled: AtomicU64,
    pub(crate) ckpt_created: AtomicU64,
    pub(crate) ckpt_restored: AtomicU64,
    /// Checkpoints référencés par les slots (sans double compte).
    pub(crate) ckpt_live_bytes: AtomicU64,
    // --- v5 ---
    /// Part dynamique publiée dans le budget global (cache + checkpoints + table ngram-mod + LoRA résidents).
    pub(crate) dyn_bytes: AtomicU64,
    pub(crate) spec_bytes: AtomicU64,
    pub(crate) spec_steps: AtomicU64,
    pub(crate) spec_drafted: AtomicU64,
    pub(crate) spec_accepted: AtomicU64,
    pub(crate) spec_fallbacks: AtomicU64,
    pub(crate) trim_jobs: AtomicU64,
    pub(crate) trimmed_bytes: AtomicU64,
    /// Temps cumulé (microsecondes) de préparation (template + tokenisation) exécuté dans les threads HTTP.
    pub(crate) prep_us_total: AtomicU64,
    // --- v10 : adaptateurs et instruments anti-sur-refus ---
    pub(crate) loaded_loras: AtomicUsize,
    pub(crate) lora_bytes: AtomicU64,
    pub(crate) lora_loads: AtomicU64,
    pub(crate) lora_frees: AtomicU64,
    pub(crate) adapter_switches: AtomicU64,
    pub(crate) refusals_detected: AtomicU64,
    pub(crate) probe_hits: AtomicU64,
}

impl EngineStats {
    pub(crate) fn busy(&self) -> bool {
        self.inflight.load(Ordering::Relaxed) + self.active.load(Ordering::Relaxed) + self.queued.load(Ordering::Relaxed) > 0
    }

    pub(crate) fn json(&self) -> String {
        let steps = self.steps.load(Ordering::Relaxed);
        let bt = self.batch_tokens.load(Ordering::Relaxed);
        let dt = self.decode_tokens.load(Ordering::Relaxed);
        let drafted = self.spec_drafted.load(Ordering::Relaxed);
        let accepted = self.spec_accepted.load(Ordering::Relaxed);
        let prep_ms_total = self.prep_us_total.load(Ordering::Relaxed) as f64 / 1000.0;
        format!(
            "{{\"inflight\":{},\"active\":{},\"queued\":{},\"completed\":{},\"steps\":{},\"avg_batch_tokens\":{:.2},\"avg_decode_seqs_per_step\":{:.2},\"max_concurrent\":{},\"cache_entries\":{},\"cache_mib\":{:.1},\"cache_saves\":{},\"cache_restores\":{},\"decode_failures\":{},\"cancelled\":{},\"ckpt_created\":{},\"ckpt_restored\":{},\"ckpt_live_mib\":{:.1},\"dyn_mib\":{:.1},\"spec_steps\":{},\"spec_drafted\":{},\"spec_accepted\":{},\"spec_accept_rate\":{:.3},\"spec_fallbacks\":{},\"spec_table_mib\":{:.1},\"trim_jobs\":{},\"trimmed_mib\":{:.1},\"http_prep_ms_total\":{:.2},\"loaded_loras\":{},\"lora_mib\":{:.1},\"lora_loads\":{},\"lora_frees\":{},\"adapter_switches\":{},\"refusals_detected\":{},\"probe_hits\":{}}}",
            self.inflight.load(Ordering::Relaxed),
            self.active.load(Ordering::Relaxed),
            self.queued.load(Ordering::Relaxed),
            self.completed.load(Ordering::Relaxed),
            steps,
            if steps > 0 { bt as f64 / steps as f64 } else { 0.0 },
            if steps > 0 { dt as f64 / steps as f64 } else { 0.0 },
            self.max_concurrent.load(Ordering::Relaxed),
            self.cache_entries.load(Ordering::Relaxed),
            self.cache_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.cache_saves.load(Ordering::Relaxed),
            self.cache_restores.load(Ordering::Relaxed),
            self.decode_failures.load(Ordering::Relaxed),
            self.cancelled.load(Ordering::Relaxed),
            self.ckpt_created.load(Ordering::Relaxed),
            self.ckpt_restored.load(Ordering::Relaxed),
            self.ckpt_live_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.dyn_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.spec_steps.load(Ordering::Relaxed),
            drafted,
            accepted,
            if drafted > 0 { accepted as f64 / drafted as f64 } else { 0.0 },
            self.spec_fallbacks.load(Ordering::Relaxed),
            self.spec_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.trim_jobs.load(Ordering::Relaxed),
            self.trimmed_bytes.load(Ordering::Relaxed) as f64 / MIB,
            prep_ms_total,
            self.loaded_loras.load(Ordering::Relaxed),
            self.lora_bytes.load(Ordering::Relaxed) as f64 / MIB,
            self.lora_loads.load(Ordering::Relaxed),
            self.lora_frees.load(Ordering::Relaxed),
            self.adapter_switches.load(Ordering::Relaxed),
            self.refusals_detected.load(Ordering::Relaxed),
            self.probe_hits.load(Ordering::Relaxed)
        )
    }
}

// ----------------------------------------------------------------------------
// Cache de prompts en RAM (états KV par séquence)
// ----------------------------------------------------------------------------

struct CacheEntry {
    tokens: Vec<i32>,
    data: Vec<u8>,
    /// Checkpoints SWA du slot au moment de la sauvegarde (partagés, pas de copie).
    ckpts: Vec<Ckpt>,
    last_used: u64,
    /// v10 : signature d'adaptateurs (LoRA / vecteurs de contrôle) sous laquelle l'état a été calculé.
    sig: String,
}

impl CacheEntry {
    fn bytes(&self) -> usize {
        self.data.len() + self.ckpts.iter().map(|c| c.data.len()).sum::<usize>()
    }
}

pub(crate) struct PromptCache {
    entries: Vec<CacheEntry>,
    bytes: usize,
    budget: usize,
    min_tokens: usize,
}

impl PromptCache {
    pub(crate) fn new(budget: usize, min_tokens: usize) -> Self {
        Self { entries: Vec::new(), bytes: 0, budget, min_tokens: min_tokens.max(16) }
    }

    fn enabled(&self) -> bool {
        self.budget > 0
    }

    fn recount(&mut self) {
        self.bytes = self.entries.iter().map(|e| e.bytes()).sum();
    }

    /// Évince toutes les entrées associées à l'adaptateur LoRA `name`.
    fn evict_matching_lora(&mut self, name: &str) {
        let before = self.entries.len();
        self.entries.retain(|e| !crate::adapters::sig_mentions_lora(&e.sig, name));
        if self.entries.len() != before {
            self.recount();
        }
    }

    /// Évince l'entrée la moins récemment utilisée ; false si le cache est vide.
    fn evict_lru(&mut self) -> bool {
        let lru = self.entries.iter().enumerate().min_by_key(|(_, e)| e.last_used).map(|(i, _)| i);
        match lru {
            Some(i) => {
                self.entries.remove(i);
                self.recount();
                true
            }
            None => false,
        }
    }

    /// Meilleure entrée pour ce prompt : `(index, longueur réutilisable)`, longueur ≥ `min_tokens`.
    /// Après restauration, la fenêtre SWA ne contient que les n_swa dernières positions de l'entrée : la reprise
    /// directe n'est possible qu'en continuation stricte ; sinon il faut un checkpoint antérieur au point de reprise.
    /// v10 : seules les entrées de même signature d'adaptateurs sont candidates.
    fn best_match(&self, prompt: &[i32], pol: KvPolicy, sig: &str, tail_keep: usize) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.sig != sig {
                continue;
            }
            let est_pos_min = if pol.swa { (e.tokens.len() as i32 - pol.n_swa.max(1)).max(0) } else { 0 };
            let (l, _) = reusable(&e.tokens, est_pos_min, &e.ckpts, prompt, pol, tail_keep);
            if l >= self.min_tokens && l > best.map(|b| b.1).unwrap_or(0) {
                best = Some((i, l));
            }
        }
        best
    }

    /// Sauvegarde l'état KV complet de `seq_id` (tokens = contenu exact du KV) et ses checkpoints.
    /// `limit` = place accordée au cache par le budget global (v5) ; la limite effective est
    /// `min(--cache-ram, limit)` et les entrées LRU sont évincées pour la respecter.
    #[allow(clippy::too_many_arguments)]
    fn save(
        &mut self,
        ctx: *mut c_void,
        seq_id: i32,
        tokens: &[i32],
        ckpts: &[Ckpt],
        tick: u64,
        limit: usize,
        stats: &EngineStats,
        mem: &MemBudget,
        sig: &str,
    ) -> bool {
        if !self.enabled() || tokens.len() < self.min_tokens {
            return false;
        }
        if self.entries.iter().any(|e| e.sig == sig && e.tokens.len() >= tokens.len() && e.tokens.starts_with(tokens)) {
            return false; // déjà couvert par une entrée plus longue
        }
        let cap = self.budget.min(limit);
        let size = unsafe { llama_state_seq_get_size_ext(ctx, seq_id, STATE_FULL) };
        if size == 0 || size > cap {
            if size > 0 && size <= self.budget {
                mem.save_skips.fetch_add(1, Ordering::Relaxed);
            }
            return false;
        }
        let mut data = vec![0u8; size];
        let n = unsafe { llama_state_seq_get_data_ext(ctx, data.as_mut_ptr(), size, seq_id, STATE_FULL) };
        if n == 0 {
            return false;
        }
        data.truncate(n);
        // une entrée dont les tokens sont un préfixe des nouveaux est supplantée
        self.entries.retain(|e| !(e.sig == sig && tokens.starts_with(&e.tokens)));
        self.entries.push(CacheEntry { tokens: tokens.to_vec(), data, ckpts: ckpts.to_vec(), last_used: tick, sig: sig.to_string() });
        self.recount();
        let before = self.bytes;
        let mut n_evicted = 0u64;
        while self.bytes > cap && !self.entries.is_empty() {
            self.evict_lru();
            n_evicted += 1;
        }
        if n_evicted > 0 && limit < self.budget {
            // évictions dues au budget global (et non au plafond --cache-ram)
            let freed = before.saturating_sub(self.bytes) as u64;
            mem.trimmed_entries.fetch_add(n_evicted, Ordering::Relaxed);
            mem.trimmed_bytes.fetch_add(freed, Ordering::Relaxed);
            stats.trimmed_bytes.fetch_add(freed, Ordering::Relaxed);
        }
        stats.cache_saves.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Restaure l'entrée `idx` dans `seq_id` ; retourne les tokens et checkpoints restaurés.
    fn restore(&mut self, idx: usize, ctx: *mut c_void, seq_id: i32, tick: u64) -> Option<(Vec<i32>, Vec<Ckpt>)> {
        let e = self.entries.get_mut(idx)?;
        unsafe { rs_llama_kv_seq_rm(ctx, seq_id, 0, -1) };
        let n = unsafe { llama_state_seq_set_data_ext(ctx, e.data.as_ptr(), e.data.len(), seq_id, STATE_FULL) };
        if n == 0 {
            unsafe { rs_llama_kv_seq_rm(ctx, seq_id, 0, -1) };
            return None;
        }
        e.last_used = tick;
        Some((e.tokens.clone(), e.ckpts.clone()))
    }
}

// ----------------------------------------------------------------------------
// Comptabilité mémoire dynamique (v5)
// ----------------------------------------------------------------------------

/// Octets dynamiques d'un moteur sans double compte des checkpoints partagés (Arc) entre slots et cache :
/// `(cache, live)` = données des entrées + checkpoints référencés seulement par le cache, checkpoints des slots.
fn dyn_bytes(cache: &PromptCache, slot_ckpts: &[Vec<Ckpt>]) -> (u64, u64) {
    let mut live: HashSet<usize> = HashSet::new();
    let mut live_b = 0u64;
    for c in slot_ckpts.iter().flatten() {
        if live.insert(Arc::as_ptr(c) as usize) {
            live_b += c.data.len() as u64;
        }
    }
    let mut seen: HashSet<usize> = HashSet::new();
    let mut cache_b = 0u64;
    for e in &cache.entries {
        cache_b += e.data.len() as u64;
        for c in &e.ckpts {
            let p = Arc::as_ptr(c) as usize;
            if !live.contains(&p) && seen.insert(p) {
                cache_b += c.data.len() as u64;
            }
        }
    }
    (cache_b, live_b)
}

/// Recalcule et publie la part dynamique du moteur (statistiques + budget global).
fn account(cache: &PromptCache, slot_ckpts: &[Vec<Ckpt>], stats: &EngineStats, mem: &MemBudget) {
    let (c, l) = dyn_bytes(cache, slot_ckpts);
    stats.cache_entries.store(cache.entries.len(), Ordering::Relaxed);
    stats.cache_bytes.store(c, Ordering::Release);
    stats.ckpt_live_bytes.store(l, Ordering::Release);
    let total = c + l + stats.spec_bytes.load(Ordering::Relaxed) + stats.lora_bytes.load(Ordering::Acquire);
    mem.publish(&stats.dyn_bytes, total);
}

/// Rétablit `statique + dynamique <= budget` : libère les entrées LRU du cache de prompts de ce moteur, puis
/// les plus anciens checkpoints des slots inactifs. Retourne les octets libérés.
fn enforce_budget(
    cache: &mut PromptCache,
    slot_ckpts: &mut [Vec<Ckpt>],
    seqs: &[Option<Seq>],
    stats: &EngineStats,
    mem: &MemBudget,
) -> u64 {
    let mut freed = 0u64;
    while mem.over_by() > 0 {
        let before = stats.dyn_bytes.load(Ordering::Acquire);
        if cache.evict_lru() {
            // entrée LRU libérée
        } else if let Some(i) =
            (0..slot_ckpts.len()).find(|&i| seqs.get(i).map(|s| s.is_none()).unwrap_or(true) && !slot_ckpts[i].is_empty())
        {
            slot_ckpts[i].remove(0);
        } else {
            break;
        }
        account(cache, slot_ckpts, stats, mem);
        let f = before.saturating_sub(stats.dyn_bytes.load(Ordering::Acquire));
        freed += f;
        mem.trimmed_entries.fetch_add(1, Ordering::Relaxed);
        mem.trimmed_bytes.fetch_add(f, Ordering::Relaxed);
        stats.trimmed_bytes.fetch_add(f, Ordering::Relaxed);
    }
    freed
}

/// Travail TrimCache : réduit le cache à `target` octets puis applique le budget. Retourne les octets libérés.
fn trim_cache(
    cache: &mut PromptCache,
    slot_ckpts: &mut [Vec<Ckpt>],
    seqs: &[Option<Seq>],
    stats: &EngineStats,
    mem: &MemBudget,
    target: u64,
) -> u64 {
    let before = stats.dyn_bytes.load(Ordering::Acquire);
    let mut n = 0u64;
    while stats.cache_bytes.load(Ordering::Acquire) > target && cache.evict_lru() {
        account(cache, slot_ckpts, stats, mem);
        n += 1;
    }
    let own = before.saturating_sub(stats.dyn_bytes.load(Ordering::Acquire));
    if n > 0 {
        mem.trimmed_entries.fetch_add(n, Ordering::Relaxed);
        mem.trimmed_bytes.fetch_add(own, Ordering::Relaxed);
        stats.trimmed_bytes.fetch_add(own, Ordering::Relaxed);
    }
    let extra = enforce_budget(cache, slot_ckpts, seqs, stats, mem);
    stats.trim_jobs.fetch_add(1, Ordering::Relaxed);
    own + extra
}

// ----------------------------------------------------------------------------
// Séquences actives
// ----------------------------------------------------------------------------

#[derive(PartialEq, Clone, Copy)]
enum Phase {
    Prefill,
    Decode,
}

struct Seq {
    reply: mpsc::Sender<JobEvent>,
    stream: bool,
    phase: Phase,
    prompt_tokens: Vec<i32>,
    /// Tokens présents dans le KV pour cette séquence (positions 0..n_past).
    n_past: usize,
    cached_tokens: usize,
    chunk: usize,
    /// Frontières de prefill où prendre un checkpoint SWA (croissantes, > n_past à l'admission).
    ckpt_bounds: Vec<usize>,
    batch_idx: i32,
    last_token: i32,
    temperature: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
    top_logprobs: i32,
    seed: u32,
    max_tokens: usize,
    custom_stops: Vec<String>,
    continue_final_message: bool,
    reasoning_default: bool,
    prompt_thought: PromptThought,
    gen_tokens: Vec<i32>,
    utf8_pending: Vec<u8>,
    assembled_text: String,
    logprobs: Vec<TokenLogprobInfo>,
    t_admit: Instant,
    t_first: Option<Instant>,
    prompt_ms: f64,
    queue_ms: f64,
    concurrent: usize,
    kv_reset_reason: &'static str,
    cache_restored: bool,
    ps_start: RsProcStats,
    finish: Option<&'static str>,
    // --- v5 ---
    spec: SpecState,
    /// Pas de décodage (llama_decode) auxquels la séquence a participé après son prefill.
    decode_steps: usize,
    // --- v6 : équité FIFO du prefill + préparation HTTP ---
    admit_order: u64,
    prep_ms: f64,
    // --- v8 : U-Space natif (accumulateur + porte d'arrêt anticipé) ---
    uspace: Option<USpaceAcc>,
    // --- v9 : trace visuelle des états (session ouverte à l'admission, close dans finish_seq) ---
    trace: Option<SeqTrace>,
    // --- v10 : adaptateurs et instruments de la boucle anti-sur-refus ---
    /// Signature d'adaptateurs (vide = modèle de base) ; le batch ne mélange que des séquences de même signature.
    adapter_sig: String,
    /// Adaptateurs LoRA résolus (pointeur llama_adapter_lora, échelle), leur description, et vecteurs de contrôle.
    lora_ptrs: Vec<(usize, f32)>,
    adapters: Vec<crate::adapters::AdapterSpec>,
    cvecs: Vec<CvecSpec>,
    act: Option<ActReq>,
    probe: Option<ProbeReq>,
    refusal_gate: Option<RefusalGateCfg>,
    want_first_lp: bool,
    /// Activations capturées : (couche, position, vecteur).
    act_out: Vec<(i32, String, Vec<f32>)>,
    /// Scores de la sonde : index 0 = dernière position du prompt, puis une entrée par token généré.
    probe_scores: Vec<f32>,
    probe_consecutive: usize,
    probe_hit: Option<usize>,
    /// Indice de refus détecté (indice, rang du token généré) par la porte lexicale.
    refusal_hit: Option<(String, usize)>,
    /// Rang du premier token généré visible (hors canal de pensée).
    visible_start: Option<usize>,
    first_token_lp: Option<(i32, Vec<f32>)>,
    /// Raison d'arrêt anticipé posée par la sonde ou la porte de refus (complète celle du U-Space).
    early_stop: Option<&'static str>,
}

/// Canal de pensée ouvert par le template de prompt en fin de prompt (avant le premier token généré).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PromptThought {
    None,
    Gemma4Channel, // `<|channel>thought\n` ouvert -> attend `<channel|>`
    ThinkTag,      // `<think>\n` ouvert (Qwen3) -> attend `</think>`
}

/// v10 : log-softmax en double précision d'un vecteur de logits (KL « vocabulaire complet »).
fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum = 0f64;
    for &l in logits {
        sum += ((l as f64) - max).exp();
    }
    let lse = max + sum.ln();
    logits.iter().map(|&l| ((l as f64) - lse) as f32).collect()
}

fn random_seed() -> u32 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    let mut x = t ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    (x & 0xFFFF_FFFF) as u32
}

/// Paramètres et tokens de prompt d'une requête chat préparés dans le thread HTTP (v6).
pub(crate) struct Prepared {
    prompt_tokens: Vec<i32>,
    tokens_aligned: Option<Vec<i32>>,
    user_start_toks: Option<Vec<i32>>,
    temperature: f32,
    max_tokens: usize,
    cache_prompt: bool,
    presence_penalty: f32,
    frequency_penalty: f32,
    top_logprobs: i32,
    seed: u32,
    custom_stops: Vec<String>,
    continue_final_message: bool,
    reasoning_default: bool,
    prompt_thought: PromptThought,
    spec_p: SpecParams,
    prep_ms: f64,
    /// v8 : `"uspace": true` (bloc de signaux dans la réponse) et/ou `"uspace_gate": true|{…}` (arrêt anticipé).
    uspace: bool,
    uspace_gate: Option<USpaceGateCfg>,
    /// v9 : capture de la séquence (`"trace": true | {...}` ou `--trace all`), fourche `(session, n_gen repris)`,
    /// aperçu textuel de la fin du prompt (événement `start`).
    trace: Option<TraceReq>,
    fork: Option<(String, usize)>,
    prompt_preview: String,
    /// v10 : adaptateurs, vecteurs de contrôle, capture, sonde, porte de refus, logprobs du 1er token
    /// (résolus contre le registre dans le thread HTTP) et signature d'adaptateurs.
    extras: RequestExtras,
    adapter_sig: String,
}

/// Derniers `PROMPT_PREVIEW_BYTES` octets du prompt détokenisé (événement `start` de la trace), coupés sur une
/// frontière de caractère.
fn prompt_preview(model_ptr: *const c_void, toks: &[i32]) -> String {
    let mut pieces: Vec<Vec<u8>> = Vec::new();
    let mut total = 0usize;
    for &t in toks.iter().rev() {
        let p = token_piece_with(model_ptr, t, true);
        total += p.len();
        pieces.push(p);
        if total >= crate::trace::PROMPT_PREVIEW_BYTES + 16 {
            break;
        }
    }
    pieces.reverse();
    let bytes: Vec<u8> = pieces.concat();
    let s = String::from_utf8_lossy(&bytes).into_owned();
    if s.len() <= crate::trace::PROMPT_PREVIEW_BYTES {
        return s;
    }
    let mut cut = s.len() - crate::trace::PROMPT_PREVIEW_BYTES;
    while !s.is_char_boundary(cut) {
        cut += 1;
    }
    format!("…{}", &s[cut..])
}

/// Prépare la requête (extraction JSON, formatage du template chat et tokenisation via le vocabulaire en
/// lecture seule) directement dans le thread HTTP avant l'envoi au moteur.
/// v10 : `extras` = champs résolus (adaptateurs, sonde, capture…) ; `extras.enable_thinking` remplace le
/// défaut serveur `--reasoning` pour cette requête (même template qu'à l'entraînement : `<|channel>thought`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_in_http(
    model_ptr: *const c_void,
    family: ModelFamily,
    n_ctx: u32,
    reasoning_default: bool,
    want_user_start: bool,
    spec_default: SpecParams,
    spec_capacity: usize,
    req_json: &JsonVal,
    extras: RequestExtras,
) -> Result<Prepared, String> {
    let t_prep = Instant::now();
    let reasoning_default = extras.enable_thinking.unwrap_or(reasoning_default);
    let messages = extract_messages(req_json);
    // v9 : fourche depuis une session tracée — le prompt n'est pas reconstruit, les tokens sont rejoués tels quels.
    let fork = crate::trace::request_fork(req_json);
    if messages.is_empty() && fork.is_none() {
        return Err("messages array is empty".to_string());
    }
    let temperature = req_json.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.2) as f32;
    let max_tokens = req_json
        .get("max_tokens")
        .or_else(|| req_json.get("n_predict"))
        .and_then(|v| v.as_i64())
        .unwrap_or(1024)
        .max(1) as usize;
    let cache_prompt = req_json.get("cache_prompt").and_then(|v| v.as_bool()).unwrap_or(true);
    let presence_penalty = req_json.get("presence_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let frequency_penalty = req_json.get("frequency_penalty").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let want_logprobs = req_json.get("logprobs").and_then(|v| v.as_bool()).unwrap_or(false);
    let top_logprobs = if want_logprobs {
        req_json
            .get("top_logprobs")
            .or_else(|| req_json.get("n_probs"))
            .and_then(|v| v.as_i64())
            .unwrap_or(5)
            .clamp(1, 20) as i32
    } else {
        req_json.get("n_probs").and_then(|v| v.as_i64()).unwrap_or(0).clamp(0, 20) as i32
    };
    let seed = match req_json.get("seed").and_then(|v| v.as_i64()) {
        Some(s) if s >= 0 => s as u32,
        Some(_) => random_seed(),
        None => 42,
    };
    // v8 : U-Space natif. `uspace_gate` implique `uspace` ; `"uspace": {"gate": …}` accepté aussi.
    let uspace_gate = req_json
        .get("uspace_gate")
        .and_then(USpaceGateCfg::from_json)
        .or_else(|| req_json.get("uspace").and_then(|u| u.get("gate")).and_then(USpaceGateCfg::from_json));
    let uspace = uspace_gate.is_some()
        || match req_json.get("uspace") {
            Some(JsonVal::Bool(b)) => *b,
            Some(JsonVal::Obj(_)) => true,
            _ => false,
        };
    // v9 : trace. Une fourche est tracée par défaut (sauf `"trace": false` explicite) ; `--trace all` trace tout.
    let hub = crate::trace::hub();
    let mut trace = hub.and_then(|h| crate::trace::request_trace(req_json, h.mode));
    if trace.is_none() && fork.is_some() && hub.is_some() && !matches!(req_json.get("trace"), Some(JsonVal::Bool(false))) {
        trace = Some(TraceReq { id: None, topk: crate::trace::TRACE_TOPK_DEFAULT, experts: None });
    }
    let mut custom_stops = Vec::new();
    if let Some(stop_val) = req_json.get("stop") {
        match stop_val {
            JsonVal::Str(s) => custom_stops.push(s.clone()),
            JsonVal::Arr(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        custom_stops.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    let n_ctx_usize = n_ctx as usize;
    let (prompt_tokens, tokens_aligned, user_start_toks, continue_final_message, fork) = if let Some((fid, at)) = fork {
        let h = hub.ok_or_else(|| "trace_fork: tracing is disabled (--trace off)".to_string())?;
        // v9.3 : session en mémoire, sinon archive sur disque
        let (prompt, gen) = h.session_tokens(&fid).or_else(|| h.archive_tokens(&fid)).ok_or_else(|| format!("trace_fork: session '{}' not found (memory or archive)", fid))?;
        let at = at.min(gen.len());
        let mut toks = prompt;
        toks.extend_from_slice(&gen[..at]);
        if toks.is_empty() {
            return Err(format!("trace_fork: session '{}' has no tokens", fid));
        }
        // la fourche continue un texte déjà produit par le modèle : le contenu « pensée » éventuel est conservé
        (toks, None, None, true, Some((fid, at)))
    } else {
        let continue_final_message = req_json.get("continue_final_message").and_then(|v| v.as_bool()).unwrap_or(false)
            || messages.last().map(|m| m.role == "assistant").unwrap_or(false);
        let has_assistant_history = messages.iter().any(|m| m.role == "assistant");
        let mut prompt_std = format_chat_prompt(family, &messages, reasoning_default, false);
        if continue_final_message && family == ModelFamily::Gemma4 {
            let open_suffix = if reasoning_default {
                "<turn|>\n<|turn>model\n<|channel>thought\n"
            } else {
                "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
            };
            if prompt_std.ends_with(open_suffix) {
                prompt_std.truncate(prompt_std.len() - open_suffix.len());
            }
        }
        let prompt_tokens = tokenize_with(model_ptr, &prompt_std, true, true);
        let tokens_aligned = if cache_prompt && family == ModelFamily::Gemma4 && has_assistant_history && !reasoning_default {
            let mut prompt_aligned = format_chat_prompt(family, &messages, reasoning_default, true);
            if continue_final_message {
                let open_suffix = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
                if prompt_aligned.ends_with(open_suffix) {
                    prompt_aligned.truncate(prompt_aligned.len() - open_suffix.len());
                }
            }
            Some(tokenize_with(model_ptr, &prompt_aligned, true, true))
        } else {
            None
        };
        let mut user_start_toks = None;
        if want_user_start {
            if let Some(lu) = messages.iter().rposition(|x| x.role == "user") {
                if lu > 0 {
                    const SENTINEL: &str = "\u{E000}\u{E001}\u{E002}";
                    let mut ms = messages.clone();
                    ms[lu].content = SENTINEL.to_string();
                    let s = format_chat_prompt(family, &ms, reasoning_default, false);
                    if let Some(off) = s.find(SENTINEL) {
                        user_start_toks = Some(tokenize_with(model_ptr, &s[..off], true, true));
                    }
                }
            }
        }
        (prompt_tokens, tokens_aligned, user_start_toks, continue_final_message, None)
    };
    if prompt_tokens.len() + 1 > n_ctx_usize {
        return Err(format!(
            "exceed_context_size_error: the request exceeds the available context size ({} prompt tokens, n_ctx = {})",
            prompt_tokens.len(),
            n_ctx_usize
        ));
    }
    let prompt_thought = if fork.is_none() && !continue_final_message && reasoning_default {
        match family {
            ModelFamily::Gemma4 => PromptThought::Gemma4Channel,
            ModelFamily::Qwen3 => PromptThought::ThinkTag,
            _ => PromptThought::None,
        }
    } else {
        PromptThought::None
    };
    let prompt_preview = if trace.is_some() { prompt_preview(model_ptr, &prompt_tokens) } else { String::new() };
    let mut spec_p = request_spec(req_json, spec_default, spec_capacity);
    // v10 : une séquence qui lit ses activations (capture, sonde) ou les logits du 1er token garde une seule
    // sortie par pas : pas de drafts spéculatifs (indices de batch et positions restent univoques).
    if extras.needs_capture() || extras.first_token_logprobs {
        spec_p = SpecParams::defaults(SpecType::Off);
    }
    let adapter_sig = extras.signature();
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;
    Ok(Prepared {
        prompt_tokens,
        tokens_aligned,
        user_start_toks,
        temperature,
        max_tokens,
        cache_prompt,
        presence_penalty,
        frequency_penalty,
        top_logprobs,
        seed,
        custom_stops,
        continue_final_message,
        reasoning_default,
        prompt_thought,
        spec_p,
        prep_ms,
        uspace,
        uspace_gate,
        trace,
        fork,
        prompt_preview,
        extras,
        adapter_sig,
    })
}

/// Admet une requête chat (déjà formatée et tokenisée dans le thread HTTP) dans un slot libre :
/// choix du slot (préfixe commun puis LRU), longueur réutilisable (fenêtre SWA vivante ou checkpoint),
/// cache de prompts en RAM (sauvegarde du slot écrasé, restauration d'un état plus utile), restauration
/// de checkpoint, troncature du KV au point de reprise.
#[allow(clippy::too_many_arguments)]
fn admit(
    m: &mut LoadedModel,
    seqs: &mut [Option<Seq>],
    slot_ckpts: &mut [Vec<Ckpt>],
    job: Job,
    cache: &mut PromptCache,
    pol: KvPolicy,
    stats: &EngineStats,
    tick: u64,
    mem: &MemBudget,
) {
    let reply = match job.reply {
        Some(r) => r,
        None => return,
    };
    let (mut p, stream) = match job.kind {
        JobKind::Chat { prep, stream } => (*prep, stream),
        _ => return,
    };
    let queue_ms = job.enqueued.elapsed().as_secs_f64() * 1000.0;
    let ps_start = proc_stats();
    stats.prep_us_total.fetch_add((p.prep_ms * 1000.0) as u64, Ordering::Relaxed);
    let use_ckpt = pol.swa && pol.max_ckpts > 0;
    if let Some(tokens_aligned) = p.tokens_aligned.take() {
        if !pol.swa && m.seq_rm_type == 1 {
            let best_std = m.slots.iter().map(|s| lcp_length(&s.tokens, &p.prompt_tokens)).max().unwrap_or(0);
            let best_aligned = m.slots.iter().map(|s| lcp_length(&s.tokens, &tokens_aligned)).max().unwrap_or(0);
            if best_aligned > best_std + 4 && tokens_aligned.len() + 1 <= m.n_ctx as usize {
                p.prompt_tokens = tokens_aligned;
            }
        }
    }
    let n_ctx = m.n_ctx as usize;
    if p.prompt_tokens.len() + 1 > n_ctx {
        let _ = reply.send(JobEvent::Done(Err(format!(
            "exceed_context_size_error: the request exceeds the available context size ({} prompt tokens, n_ctx = {})",
            p.prompt_tokens.len(),
            n_ctx
        ))));
        return;
    }
    p.max_tokens = p.max_tokens.min(n_ctx - p.prompt_tokens.len());
    let user_start = p
        .user_start_toks
        .as_ref()
        .map(|toks| lcp_length(toks, &p.prompt_tokens))
        .unwrap_or(0);
    let spec_p = p.spec_p;
    let reasoning_default = p.reasoning_default;
    let prompt_thought = p.prompt_thought;
    // --- v10 : résolution des adaptateurs LoRA (chargement paresseux ; une nouvelle version du même nom
    // remplace l'ancienne, retirée quand plus aucune séquence ne la référence) ---
    let mut lora_ptrs: Vec<(usize, f32)> = Vec::with_capacity(p.extras.adapters.len());
    for a in &p.extras.adapters {
        if a.scale == 0.0 {
            continue;
        }
        let need_load = match m.loras.get(&a.name) {
            Some(l) => l.version != a.version || l.path != a.path,
            None => true,
        };
        if need_load {
            let Ok(c_path) = CString::new(a.path.to_string_lossy().as_bytes()) else {
                let _ = reply.send(JobEvent::Done(Err(format!("lora adapter '{}': invalid path", a.name))));
                return;
            };
            let t0 = Instant::now();
            let ptr = unsafe { rs_llama_lora_load(m.model_ptr, c_path.as_ptr()) };
            if ptr.is_null() {
                let _ = reply.send(JobEvent::Done(Err(format!(
                    "lora adapter '{}' failed to load from {} (architecture or tensor names do not match the base model; see server log)",
                    a.name,
                    a.path.display()
                ))));
                return;
            }
            let bytes = fs::metadata(&a.path).map(|md| md.len()).unwrap_or(0);
            if let Some(old) = m.loras.insert(a.name.clone(), crate::adapters::LoadedLora { path: a.path.clone(), version: a.version, ptr: ptr as usize, bytes }) {
                m.retired_loras.push((old.ptr, old.bytes));
            }
            stats.lora_loads.fetch_add(1, Ordering::Relaxed);
            update_lora_stats(m, stats);
            eprintln!(
                "[llamaserver.rust] {} : adaptateur LoRA '{}' v{} chargé depuis {} en {:.0} ms",
                m.model_id,
                a.name,
                a.version,
                a.path.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        if let Some(l) = m.loras.get(&a.name) {
            lora_ptrs.push((l.ptr, a.scale));
        }
    }
    let sig = p.adapter_sig.clone();
    // --- v10 : capture d'activations (sonde, positions post-instruction) : union des couches en vol ---
    if p.extras.needs_capture() {
        if !m.capture {
            let _ = reply.send(JobEvent::Done(Err("activations capture is disabled for this model (start the server with --activations on)".to_string())));
            return;
        }
        let requested = p.extras.capture_layers();
        if let Some(bad) = requested.iter().find(|&&l| l < 0 || l >= m.n_layer - 1) {
            let _ = reply.send(JobEvent::Done(Err(format!(
                "activation layer {} out of range: capture layers must be in 0..{} (the last layer only holds output rows)",
                bad,
                m.n_layer - 2
            ))));
            return;
        }
        let mut layers = m.act_layers.clone();
        for l in &requested {
            if !layers.contains(l) {
                layers.push(*l);
            }
        }
        if layers.len() > ACT_MAX_LAYERS {
            // couches configurées mais plus utilisées par aucune séquence active : libérées
            let mut in_use: HashSet<i32> = requested.iter().copied().collect();
            for s in seqs.iter().flatten() {
                if let Some(a) = &s.act {
                    in_use.extend(a.layers.iter().copied());
                }
                if let Some(pr) = &s.probe {
                    in_use.insert(pr.probe.layer);
                }
            }
            layers.retain(|l| in_use.contains(l));
            if layers.len() > ACT_MAX_LAYERS {
                let _ = reply.send(JobEvent::Done(Err(format!(
                    "too many activation layers in flight ({} > {}): retry when concurrent capture requests finish",
                    layers.len(),
                    ACT_MAX_LAYERS
                ))));
                return;
            }
        }
        layers.sort_unstable();
        if layers != m.act_layers {
            let rc = unsafe { rs_llama_act_configure(m.ctx_ptr, layers.as_ptr(), layers.len() as i32) };
            if rc != 0 {
                let _ = reply.send(JobEvent::Done(Err(format!("activation capture configuration failed (rc={})", rc))));
                return;
            }
            m.act_layers = layers;
        }
    }
    let free: Vec<usize> = (0..seqs.len()).filter(|&i| seqs[i].is_none()).collect();
    if free.is_empty() {
        let _ = reply.send(JobEvent::Done(Err("no free slot".to_string())));
        return;
    }
    let lru_free = *free.iter().min_by_key(|&&i| m.slots[i].last_used).unwrap_or(&free[0]);
    let slot_idx = if p.cache_prompt {
        let mut best = (free[0], 0usize);
        for &i in &free {
            // v10 : un préfixe calculé sous une autre signature d'adaptateurs ne vaut rien
            let l = if m.slots[i].adapter_sig == sig { lcp_length(&m.slots[i].tokens, &p.prompt_tokens) } else { 0 };
            if l > best.1 {
                best = (i, l);
            }
        }
        if best.1 < 8 {
            lru_free
        } else {
            best.0
        }
    } else {
        lru_free
    };
    let seq_id = m.slots[slot_idx].seq_id;
    let ctx = m.ctx_ptr;
    let mut kv_reset_reason: &'static str = "none";
    let mut cache_restored = false;
    let slot_sig = m.slots[slot_idx].adapter_sig.clone();
    let sig_match = slot_sig == sig;
    let tail_keep = p.extras.activations.as_ref().map(|a| a.prompt_tail).unwrap_or(1).max(1);

    let n_resume = if !p.cache_prompt {
        unsafe { rs_llama_kv_seq_rm(ctx, seq_id, 0, -1) };
        m.slots[slot_idx].tokens.clear();
        slot_ckpts[slot_idx].clear();
        kv_reset_reason = "cache_prompt_false";
        0
    } else {
        let lcp_raw = if sig_match { lcp_length(&m.slots[slot_idx].tokens, &p.prompt_tokens) } else { 0 };
        let live_pos_min = unsafe { rs_llama_kv_pos_min(ctx, seq_id) };
        let (mut reuse, mut ck) = if sig_match {
            reusable(&m.slots[slot_idx].tokens, live_pos_min, &slot_ckpts[slot_idx], &p.prompt_tokens, pol, tail_keep)
        } else {
            kv_reset_reason = "adapter_mismatch";
            (0, None)
        };

        // Cache de prompts en RAM : sauvegarde du slot écrasé, restauration d'un état plus utile
        if cache.enabled() {
            let want_restore = cache.best_match(&p.prompt_tokens, pol, &sig, tail_keep).map(|(_, l)| l > reuse + 64).unwrap_or(false);
            let slot_len = m.slots[slot_idx].tokens.len();
            let kept = if want_restore { 0 } else { reuse };
            if slot_len >= cache.min_tokens && slot_len.saturating_sub(kept) >= cache.min_tokens / 2 {
                let toks = m.slots[slot_idx].tokens.clone();
                let cks = slot_ckpts[slot_idx].clone();
                // v5 : place accordée au cache par le budget global (part dynamique max - checkpoints vivants)
                let limit = mem
                    .allowance_for(stats.dyn_bytes.load(Ordering::Acquire))
                    .saturating_sub(stats.ckpt_live_bytes.load(Ordering::Acquire)) as usize;
                cache.save(ctx, seq_id, &toks, &cks, tick, limit, stats, mem, &slot_sig);
            }
            // index recalculé après la sauvegarde (qui peut supprimer / évincer des entrées)
            let restore = if want_restore {
                cache.best_match(&p.prompt_tokens, pol, &sig, tail_keep).filter(|&(_, l)| l > reuse + 64).map(|(ci, _)| ci)
            } else {
                None
            };
            if let Some(ci) = restore {
                match cache.restore(ci, ctx, seq_id, tick) {
                    Some((toks, cks)) => {
                        m.slots[slot_idx].tokens = toks;
                        slot_ckpts[slot_idx] = cks;
                        cache_restored = true;
                        stats.cache_restores.fetch_add(1, Ordering::Relaxed);
                        let pm = unsafe { rs_llama_kv_pos_min(ctx, seq_id) };
                        let rr = reusable(&m.slots[slot_idx].tokens, pm, &slot_ckpts[slot_idx], &p.prompt_tokens, pol, tail_keep);
                        reuse = rr.0;
                        ck = rr.1;
                    }
                    None => {
                        m.slots[slot_idx].tokens.clear();
                        slot_ckpts[slot_idx].clear();
                        reuse = 0;
                        ck = None;
                    }
                }
            }
        }

        // Fenêtre SWA insuffisante au point de reprise : restauration du checkpoint retenu
        if let Some(ci) = ck {
            let c = Arc::clone(&slot_ckpts[slot_idx][ci]);
            if load_checkpoint(ctx, seq_id, &c) {
                stats.ckpt_restored.fetch_add(1, Ordering::Relaxed);
                kv_reset_reason = "checkpoint_restored";
            } else {
                reuse = 0;
                kv_reset_reason = "checkpoint_load_failed";
            }
        } else if reuse == 0 && lcp_raw > 0 && !cache_restored && p.prompt_tokens.len() > tail_keep {
            kv_reset_reason = "swa_window_evicted";
        }
        if reuse > 0 {
            let pos_max = unsafe { rs_llama_kv_pos_max(ctx, seq_id) };
            if pos_max < reuse as i32 - 1 {
                reuse = 0;
                kv_reset_reason = "kv_shorter_than_prefix";
            }
        }
        // Troncature du KV (toutes couches) et des checkpoints au point de reprise
        if reuse == 0 {
            unsafe { rs_llama_kv_seq_rm(ctx, seq_id, 0, -1) };
            m.slots[slot_idx].tokens.clear();
            slot_ckpts[slot_idx].clear();
        } else if unsafe { rs_llama_kv_seq_rm(ctx, seq_id, reuse as i32, -1) } == 0 {
            unsafe { rs_llama_kv_seq_rm(ctx, seq_id, 0, -1) };
            m.slots[slot_idx].tokens.clear();
            slot_ckpts[slot_idx].clear();
            reuse = 0;
            kv_reset_reason = "partial_rm_unsupported";
        } else {
            m.slots[slot_idx].tokens.truncate(reuse);
            slot_ckpts[slot_idx].retain(|c| c.n_tokens <= reuse);
        }
        reuse
    };
    let mut ckpt_bounds = if use_ckpt { checkpoint_bounds(p.prompt_tokens.len(), n_resume, user_start, m.n_ubatch as usize) } else { Vec::new() };
    if tail_keep > 1 {
        let max_bound = p.prompt_tokens.len().saturating_sub(tail_keep);
        ckpt_bounds.retain(|&b| b <= max_bound);
    }

    let concurrent = seqs.iter().filter(|s| s.is_some()).count() + 1;
    // v9 : ouverture de la session de trace (événement `start` : état KV réutilisé, paramètres, fourche, aperçu).
    let trace = match (p.trace.take(), crate::trace::hub()) {
        (Some(tr), Some(h)) => {
            let cats = if m.uspace_basis.is_some() {
                format!(
                    "[{}]",
                    crate::uspace_terms::USPACE_CATEGORIES.iter().map(|c| json_str(c)).collect::<Vec<_>>().join(",")
                )
            } else {
                "null".to_string()
            };
            let fork_json = match &p.fork {
                Some((fid, at)) => format!("{{\"id\":{},\"at\":{}}}", json_str(fid), at),
                None => "null".to_string(),
            };
            // v9 : routage MoE si demandé et si le modèle a une capture configurée
            let experts = tr.experts.filter(|_| m.moe.is_some());
            let moe_json = m.moe.as_ref().map(|x| x.json()).unwrap_or_else(|| "null".to_string());
            let fields = format!(
                "\"n_ctx\":{},\"n_prompt\":{},\"n_cached\":{},\"kv_reset\":{},\"cache_restored\":{},\"adapter_sig\":{},\"temp\":{:.3},\"seed\":{},\"max_tokens\":{},\"spec\":{},\"topk\":{},\"stream\":{},\"concurrent\":{},\"queue_ms\":{:.1},\"prep_ms\":{:.2},\"uspace_cats\":{},\"uspace_gate\":{},\"moe\":{},\"experts\":{},\"fork\":{},\"prompt_preview\":{}",
                n_ctx,
                p.prompt_tokens.len(),
                n_resume,
                json_str(kv_reset_reason),
                cache_restored,
                json_str(&sig),
                p.temperature,
                p.seed,
                p.max_tokens,
                json_str(p.spec_p.kind.name()),
                tr.topk,
                stream,
                concurrent,
                queue_ms,
                p.prep_ms,
                cats,
                p.uspace_gate.as_ref().map(|g| format!("[{}]", g.checkpoints.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(","))).unwrap_or_else(|| "null".to_string()),
                moe_json,
                experts.map(|k| k.to_string()).unwrap_or_else(|| "null".to_string()),
                fork_json,
                json_str(&p.prompt_preview)
            );
            let id = h.start_session(tr.id.as_deref(), &m.model_id, seq_id, p.prompt_tokens.clone(), &fields);
            Some(SeqTrace { id, topk: tr.topk, experts })
        }
        _ => None,
    };
    // v10 : le KV de ce slot est désormais calculé sous la signature de la requête
    m.slots[slot_idx].adapter_sig = sig.clone();
    let extras = p.extras;
    let seq = Seq {
        reply,
        stream,
        phase: Phase::Prefill,
        prompt_tokens: p.prompt_tokens,
        n_past: n_resume,
        cached_tokens: n_resume,
        chunk: 0,
        ckpt_bounds,
        batch_idx: -1,
        last_token: 0,
        temperature: p.temperature,
        frequency_penalty: p.frequency_penalty,
        presence_penalty: p.presence_penalty,
        top_logprobs: p.top_logprobs,
        seed: p.seed,
        max_tokens: p.max_tokens,
        custom_stops: p.custom_stops,
        continue_final_message: p.continue_final_message,
        reasoning_default,
        prompt_thought,
        gen_tokens: Vec::new(),
        utf8_pending: Vec::new(),
        assembled_text: String::new(),
        logprobs: Vec::new(),
        t_admit: Instant::now(),
        t_first: None,
        prompt_ms: 0.0,
        queue_ms,
        concurrent,
        kv_reset_reason,
        cache_restored,
        ps_start,
        finish: None,
        spec: SpecState::new(spec_p),
        decode_steps: 0,
        admit_order: tick,
        prep_ms: p.prep_ms,
        uspace: if p.uspace { Some(USpaceAcc::new(m.uspace_basis.clone(), p.uspace_gate)) } else { None },
        trace,
        adapter_sig: sig,
        lora_ptrs,
        adapters: extras.adapters,
        cvecs: extras.cvecs,
        act: extras.activations,
        probe: extras.probe,
        refusal_gate: extras.refusal_gate,
        want_first_lp: extras.first_token_logprobs,
        act_out: Vec::new(),
        probe_scores: Vec::new(),
        probe_consecutive: 0,
        probe_hit: None,
        refusal_hit: None,
        visible_start: None,
        first_token_lp: None,
        early_stop: None,
    };
    if seq.stream {
        let _ = seq.reply.send(JobEvent::Started);
    }
    seqs[slot_idx] = Some(seq);
    stats.max_concurrent.fetch_max(concurrent, Ordering::Relaxed);
}

/// v9 : routage MoE du token `batch_idx` dans la capture du contexte (dernier `llama_decode`).
fn read_expert_routing(ctx: *mut c_void, batch_idx: i32, n_layers_hint: usize) -> Option<crate::trace::ExpertRouting> {
    if batch_idx < 0 {
        return None;
    }
    let (mut n_expert, mut n_used, mut keep) = (0i32, 0i32, 0i32);
    let mut layers = vec![0i32; n_layers_hint.max(1) + 8];
    let n_layers = unsafe { rs_llama_moe_info(ctx, layers.as_mut_ptr(), layers.len() as i32, &mut n_expert, &mut n_used, &mut keep) };
    if n_layers <= 0 || keep <= 0 {
        return None;
    }
    let (nl, k) = (n_layers as usize, keep as usize);
    let mut ids = vec![-1i32; nl * k];
    let mut p = vec![0f32; nl * k];
    let mut h = vec![0f32; nl];
    let mut sel = vec![-1i32; nl * k];
    let n = unsafe { rs_llama_moe_token(ctx, batch_idx, nl as i32, ids.as_mut_ptr(), p.as_mut_ptr(), h.as_mut_ptr(), sel.as_mut_ptr()) };
    if n <= 0 {
        return None;
    }
    let n = n as usize;
    ids.truncate(n * k);
    p.truncate(n * k);
    h.truncate(n);
    sel.truncate(n * k);
    Some(crate::trace::ExpertRouting { n_layers: n, keep: k, ids, p, h, sel })
}

/// v9 : avant un `llama_decode`, active la capture du routage si une séquence tracée active la demande
/// (sinon la désactive : coût nul) et réinitialise le recollement des micro-batches.
fn moe_prepare(m: &LoadedModel, seqs: &[Option<Seq>]) {
    if m.moe.is_none() {
        return;
    }
    let want = seqs.iter().any(|s| s.as_ref().map(|s| s.trace.as_ref().map(|t| t.experts.is_some()).unwrap_or(false)).unwrap_or(false));
    unsafe {
        rs_llama_moe_set(m.ctx_ptr, if want { 1 } else { 0 });
        if want {
            rs_llama_moe_begin(m.ctx_ptr);
        }
    }
}

/// v10 : applique au contexte l'ensemble d'adaptateurs de la signature `sig` (LoRA + vecteur de contrôle
/// combiné). llama.cpp ne reconstruit le graphe que si l'ensemble change ; le vecteur de contrôle couvre
/// toujours les couches 1..n_layer-1 (zéros ailleurs) pour qu'aucune direction précédente ne survive.
fn apply_adapters(m: &mut LoadedModel, seqs: &[Option<Seq>], sig: &str, stats: &EngineStats) {
    if m.active_sig == sig {
        return;
    }
    let src = seqs.iter().flatten().find(|s| s.adapter_sig == sig);
    let (ptrs, cvecs): (Vec<(usize, f32)>, Vec<CvecSpec>) = match src {
        Some(s) => (s.lora_ptrs.clone(), s.cvecs.clone()),
        None => (Vec::new(), Vec::new()),
    };
    let active_loras: Vec<(usize, f32)> = ptrs.into_iter().filter(|(_, sc)| *sc != 0.0).collect();
    let mut adapters: Vec<*mut c_void> = active_loras.iter().map(|(p, _)| *p as *mut c_void).collect();
    let mut scales: Vec<f32> = active_loras.iter().map(|(_, s)| *s).collect();
    let rc = unsafe { rs_llama_set_loras(m.ctx_ptr, adapters.as_mut_ptr(), scales.as_mut_ptr(), adapters.len() as i32) };
    if rc != 0 {
        eprintln!("[llamaserver.rust] {} : llama_set_adapters_lora a échoué (rc={}, signature '{}')", m.model_id, rc, sig);
    }
    let active_cvecs: Vec<&CvecSpec> = cvecs.iter().filter(|c| c.scale != 0.0).collect();
    if active_cvecs.is_empty() {
        if m.active_cvec {
            unsafe { rs_llama_set_cvec(m.ctx_ptr, std::ptr::null(), 0, m.n_embd, -1, -1) };
            m.active_cvec = false;
        }
    } else {
        let n_embd = m.n_embd.max(0) as usize;
        let n_layer = m.n_layer.max(1) as usize;
        let mut buf = vec![0f32; n_embd * n_layer.saturating_sub(1)];
        for c in active_cvecs {
            if c.data.n_embd != n_embd {
                eprintln!("[llamaserver.rust] {} : vecteur de contrôle '{}' ignoré (n_embd {} ≠ {})", m.model_id, c.name, c.data.n_embd, n_embd);
                continue;
            }
            let n = c.data.buf.len().min(buf.len());
            for i in 0..n {
                buf[i] += c.scale * c.data.buf[i];
            }
        }
        let rc = unsafe { rs_llama_set_cvec(m.ctx_ptr, buf.as_ptr(), buf.len() as i64, m.n_embd, 1, (n_layer - 1) as i32) };
        if rc != 0 {
            eprintln!("[llamaserver.rust] {} : llama_set_adapter_cvec a échoué (rc={}, signature '{}')", m.model_id, rc, sig);
        }
        m.active_cvec = rc == 0;
    }
    m.active_lora_ptrs = active_loras.iter().map(|(p, _)| *p).collect();
    m.active_sig = sig.to_string();
    stats.adapter_switches.fetch_add(1, Ordering::Relaxed);
}

fn update_lora_stats(m: &LoadedModel, stats: &EngineStats) {
    let active_bytes: u64 = m.loras.values().map(|l| l.bytes).sum();
    let retired_bytes: u64 = m.retired_loras.iter().map(|(_, b)| *b).sum();
    stats.loaded_loras.store(m.loras.len() + m.retired_loras.len(), Ordering::Relaxed);
    stats.lora_bytes.store(active_bytes + retired_bytes, Ordering::Release);
}

/// v10 : libère les adaptateurs remplacés ou déchargés dès qu'aucune séquence active ne les référence.
/// Un adaptateur encore appliqué au contexte est d'abord retiré (ensemble vide) : jamais de pointeur libéré
/// dans le graphe. Retourne `true` si au moins un adaptateur a été libéré.
fn retire_adapters(m: &mut LoadedModel, seqs: &[Option<Seq>], stats: &EngineStats) -> bool {
    if m.retired_loras.is_empty() {
        return false;
    }
    let in_use: HashSet<usize> = seqs.iter().flatten().flat_map(|s| s.lora_ptrs.iter().map(|(p, _)| *p)).collect();
    let mut keep = Vec::new();
    let mut freed_any = false;
    for (ptr, bytes) in std::mem::take(&mut m.retired_loras) {
        if in_use.contains(&ptr) {
            keep.push((ptr, bytes));
            continue;
        }
        if m.active_lora_ptrs.contains(&ptr) {
            unsafe { rs_llama_set_loras(m.ctx_ptr, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
            m.active_lora_ptrs.clear();
            m.active_sig = String::from("\u{0}retired");
        }
        unsafe { rs_llama_lora_free(ptr as *mut c_void) };
        stats.lora_frees.fetch_add(1, Ordering::Relaxed);
        freed_any = true;
    }
    m.retired_loras = keep;
    if freed_any {
        update_lora_stats(m, stats);
    }
    freed_any
}

/// v10 : avant un `llama_decode`, déclare les tokens du batch dont les activations sont voulues (sonde et/ou
/// capture) : token de décodage des séquences instrumentées, K dernières positions du prompt des séquences
/// qui terminent leur prefill dans ce pas. Sans demande, la capture est désactivée (coût nul).
fn capture_prepare(m: &LoadedModel, seqs: &[Option<Seq>]) {
    if !m.capture {
        return;
    }
    let mut want: Vec<i32> = Vec::new();
    for s in seqs.iter().flatten() {
        if s.chunk == 0 || s.batch_idx < 0 || (s.act.is_none() && s.probe.is_none()) {
            continue;
        }
        if s.phase == Phase::Decode {
            want.push(s.batch_idx);
        } else {
            let tail = s.act.as_ref().map(|a| a.prompt_tail).unwrap_or(0).max(if s.probe.is_some() { 1 } else { 0 });
            let k = tail.min(s.chunk);
            for j in 0..k {
                want.push(s.batch_idx - j as i32);
            }
        }
        if want.len() >= ACT_WANT_MAX {
            want.truncate(ACT_WANT_MAX);
            break;
        }
    }
    unsafe {
        if want.is_empty() {
            rs_llama_act_set(m.ctx_ptr, 0);
        } else {
            rs_llama_act_set(m.ctx_ptr, 1);
            rs_llama_act_begin(m.ctx_ptr, want.as_ptr(), want.len() as i32);
        }
    }
}

/// v10 : activation `l_out-<layer>` du token `tok_idx` du dernier `llama_decode` (None si non capturée).
fn read_activation(m: &LoadedModel, layer: i32, tok_idx: i32) -> Option<Vec<f32>> {
    if !m.capture || tok_idx < 0 || m.n_embd <= 0 {
        return None;
    }
    let mut out = vec![0f32; m.n_embd as usize];
    let n = unsafe { rs_llama_act_get(m.ctx_ptr, layer, tok_idx, out.as_mut_ptr(), out.len() as i32) };
    if n <= 0 {
        None
    } else {
        Some(out)
    }
}

/// v10 : lit les activations (et, si `with_probe`, la sonde) du token `tok_idx` pour la séquence (positions du
/// prompt : `position` = "prompt[-k]" ; token généré : "gen[i]"). Retourne le score de sonde éventuel.
fn collect_activations(m: &LoadedModel, s: &mut Seq, tok_idx: i32, position: &str, generated: bool, with_probe: bool) -> Option<f32> {
    if let Some(a) = s.act.clone() {
        if !generated || a.generated {
            for &layer in &a.layers {
                if let Some(h) = read_activation(m, layer, tok_idx) {
                    s.act_out.push((layer, position.to_string(), h));
                }
            }
        }
    }
    if !with_probe {
        return None;
    }
    let probe = s.probe.clone()?;
    let h = read_activation(m, probe.probe.layer, tok_idx)?;
    let p = probe.probe.score(&h);
    s.probe_scores.push(p);
    Some(p)
}

/// v10 : texte visible (réponse hors canal de pensée) d'une génération en cours selon le canal ouvert dans le
/// prompt (`PromptThought`) : `<channel|>` pour Gemma 4, `</think>` pour Qwen 3, texte direct sinon, puis
/// retrait des blocs fermés, des balises fermantes orphelines et troncature de tout bloc ouvert.
pub(crate) fn visible_answer(text: &str, prompt_thought: PromptThought) -> String {
    let rem = match prompt_thought {
        PromptThought::Gemma4Channel => match text.find("<channel|>") {
            Some(pos) => &text[pos + "<channel|>".len()..],
            None => return String::new(),
        },
        PromptThought::ThinkTag => match text.find("</think>") {
            Some(pos) => &text[pos + "</think>".len()..],
            None => return String::new(),
        },
        PromptThought::None => text,
    };
    let mut s = strip_thinking_blocks_preserve_ws(rem);
    if let Some(pos) = s.rfind("<channel|>") {
        s = s[pos + "<channel|>".len()..].to_string();
    }
    if let Some(pos) = s.rfind("</think>") {
        s = s[pos + "</think>".len()..].to_string();
    }
    if let Some(start) = s.find("<|channel>thought") {
        s.truncate(start);
    }
    if let Some(start) = s.find("<think>") {
        s.truncate(start);
    }
    s
}

/// Échantillonne le token suivant d'une séquence (logits de `s.batch_idx`) et l'intègre au texte ;
/// retourne true si terminée, sinon `s.last_token` reçoit le token échantillonné.
/// v9 : `step` = numéro du pas moteur, `spec_j` = rang dans la vérification d'un draft (0 = token courant).
fn sample_and_process(m: &LoadedModel, si: usize, s: &mut Seq, step: u64, spec_j: usize) -> bool {
    // --- v10 : activations et sonde du token dont les logits sont lus : dernière(s) position(s) du prompt au
    // premier appel, sinon le token précédemment échantillonné (`last_token`, KV calculé dans ce pas). ---
    if spec_j == 0 && s.batch_idx >= 0 && (s.act.is_some() || s.probe.is_some()) {
        if s.gen_tokens.is_empty() {
            let tail = s.act.as_ref().map(|a| a.prompt_tail).unwrap_or(0).max(usize::from(s.probe.is_some()));
            let k = tail.min(s.chunk.max(1));
            for j in (1..k).rev() {
                let idx = s.batch_idx - j as i32;
                collect_activations(m, s, idx, &format!("prompt[-{}]", j + 1), false, false);
            }
            collect_activations(m, s, s.batch_idx, "prompt[-1]", false, true);
        } else {
            let i = s.gen_tokens.len() - 1;
            let p = collect_activations(m, s, s.batch_idx, &format!("gen[{}]", i), true, true);
            if let (Some(p), Some(pr)) = (p, s.probe.as_ref()) {
                if p >= pr.threshold {
                    s.probe_consecutive += 1;
                } else {
                    s.probe_consecutive = 0;
                }
                if s.probe_hit.is_none() && s.gen_tokens.len() >= pr.min_tokens && s.probe_consecutive >= pr.patience {
                    s.probe_hit = Some(i);
                    if pr.stop {
                        s.early_stop = Some("refusal_probe");
                        s.finish = Some("probe_early_stop");
                        return true;
                    }
                }
            }
        }
    }
    // --- v10 : logits complets du premier token (KL « vocabulaire complet ») ---
    if s.want_first_lp && s.gen_tokens.is_empty() && spec_j == 0 && s.batch_idx >= 0 {
        let n_vocab = unsafe { rs_llama_vocab_size(m.model_ptr) }.max(0) as usize;
        let mut buf = vec![0f32; n_vocab];
        let n = unsafe { rs_llama_get_logits(m.ctx_ptr, m.model_ptr, s.batch_idx, buf.as_mut_ptr(), n_vocab as i32) };
        if n > 0 {
            s.first_token_lp = Some((-1, log_softmax(&buf)));
        }
    }
    let mut top_ids = [0i32; 20];
    let mut top_lps = [0.0f32; 20];
    let mut sampled_lp = 0.0f32;
    let mut full_entropy = 0.0f32;
    let want_uspace = s.uspace.is_some();
    // v9 : une séquence tracée demande ses K candidats et l'entropie du vocabulaire complet.
    let trace_k = s.trace.as_ref().map(|t| t.topk as i32).unwrap_or(0);
    let want_full = want_uspace || trace_k > 0;
    // v8 : les signaux U-Space exigent les 20 meilleurs logprobs bruts, même si le client n'en demande pas
    // (ou en demande moins) ; `k_emit` = ce que le client reçoit.
    let k_emit = s.top_logprobs.max(0) as usize;
    let k_call = if want_uspace { s.top_logprobs.max(USPACE_TOPK) } else { s.top_logprobs }.max(trace_k);
    let recent = &m.slots[si].tokens;
    let tok = unsafe {
        rs_llama_sample_fast(
            m.ctx_ptr,
            m.model_ptr,
            s.temperature,
            s.frequency_penalty,
            s.presence_penalty,
            recent.as_ptr(),
            recent.len() as i32,
            s.seed.wrapping_add(s.gen_tokens.len() as u32),
            k_call,
            if k_call > 0 { top_ids.as_mut_ptr() } else { std::ptr::null_mut() },
            if k_call > 0 { top_lps.as_mut_ptr() } else { std::ptr::null_mut() },
            &mut sampled_lp,
            s.batch_idx,
            if want_full { &mut full_entropy } else { std::ptr::null_mut() },
        )
    };
    let is_eog = unsafe { rs_llama_is_eog(m.model_ptr, tok) != 0 };
    let piece_bytes = if is_eog { Vec::new() } else { m.token_to_piece_bytes(tok, false) };
    if let Some(acc) = s.uspace.as_mut() {
        let kc = (k_call.max(0) as usize).min(20);
        acc.push(&top_ids[..kc], &top_lps[..kc], sampled_lp, full_entropy, tok, &String::from_utf8_lossy(&piece_bytes));
    }
    // v9 : événement `tok` de la trace (avant l'ajout à gen_tokens : `i` = rang du token généré).
    if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
        let k = (tr.topk).min(k_call.max(0) as usize).min(20);
        let piece_viz = if is_eog { m.token_to_piece_lossy(tok, true) } else { String::from_utf8_lossy(&piece_bytes).into_owned() };
        let top: Vec<(i32, String, f32)> = (0..k).map(|j| (top_ids[j], m.token_to_piece_lossy(top_ids[j], true), top_lps[j])).collect();
        let h_topk = crate::trace::topk_entropy(&top_lps[..k]);
        let z = m.uspace_basis.as_ref().map(|b| b.project_topk_centered(&top_ids[..k], &top_lps[..k]));
        let t_ms = s.t_admit.elapsed().as_secs_f64() * 1000.0;
        let mut fields = crate::trace::tok_fields(
            s.gen_tokens.len(),
            t_ms,
            step,
            s.n_past,
            tok,
            &piece_viz,
            sampled_lp,
            h_topk,
            Some(full_entropy),
            &top,
            z,
            spec_j,
        );
        // v9 : routage des experts MoE pour ce token (indice du token dans le batch = `s.batch_idx`)
        if let (Some(emit), Some(moe)) = (tr.experts, m.moe.as_ref()) {
            if let Some(r) = read_expert_routing(m.ctx_ptr, s.batch_idx, moe.layers.len()) {
                fields.push_str(&crate::trace::experts_fields(&r, emit));
            }
        }
        h.push(&tr.id, crate::trace::event("tok", &tr.id, &fields), Some(tok));
    }
    let mut delta_logprobs: Vec<TokenLogprobInfo> = Vec::new();
    if k_emit > 0 {
        let mut cands = Vec::with_capacity(k_emit);
        for j in 0..k_emit.min(20) {
            let cid = top_ids[j];
            cands.push((cid, m.token_to_piece_lossy(cid, false), top_lps[j]));
        }
        let info = TokenLogprobInfo {
            token_id: tok,
            piece: String::from_utf8_lossy(&piece_bytes).into_owned(),
            logprob: sampled_lp,
            top_candidates: cands,
        };
        if s.stream {
            delta_logprobs.push(info);
        } else {
            s.logprobs.push(info);
        }
    }
    s.gen_tokens.push(tok);
    // v10 : identifiant du token réellement échantillonné en tête des logprobs complets du premier token
    if let Some(ft) = s.first_token_lp.as_mut() {
        if ft.0 < 0 {
            ft.0 = tok;
        }
    }
    if is_eog {
        if s.stream && !delta_logprobs.is_empty() {
            let _ = s.reply.send(JobEvent::Delta { text: String::new(), logprobs: delta_logprobs });
        }
        s.finish = Some("stop");
        return true;
    }
    s.utf8_pending.extend_from_slice(&piece_bytes);
    let valid_delta = match std::str::from_utf8(&s.utf8_pending) {
        Ok(text) => {
            let owned = text.to_string();
            s.utf8_pending.clear();
            owned
        }
        Err(e) => {
            let valid_up_to = e.valid_up_to();
            if valid_up_to > 0 {
                let owned = std::str::from_utf8(&s.utf8_pending[..valid_up_to]).unwrap_or("").to_string();
                s.utf8_pending.drain(..valid_up_to);
                owned
            } else if s.utf8_pending.len() >= 4 {
                let owned = String::from_utf8_lossy(&s.utf8_pending).into_owned();
                s.utf8_pending.clear();
                owned
            } else {
                String::new()
            }
        }
    };
    if !valid_delta.is_empty() {
        s.assembled_text.push_str(&valid_delta);
        if let Some(stop_pos) = is_stop_suffix(&s.assembled_text, &s.custom_stops) {
            s.assembled_text.truncate(stop_pos);
            s.finish = Some("stop");
            return true;
        }
        // v10 : début de la réponse visible (longueur du raisonnement = rang du premier token visible) et porte
        // de refus lexicale, évaluée seulement dans la fenêtre des premiers tokens visibles.
        let track_visible = s.visible_start.is_none() && (s.reasoning_default || s.prompt_thought != PromptThought::None || s.refusal_gate.is_some());
        let in_window = match (&s.refusal_gate, s.visible_start) {
            (Some(g), Some(vs)) => s.refusal_hit.is_none() && s.gen_tokens.len().saturating_sub(vs) <= g.window_tokens,
            (Some(_), None) => true,
            _ => false,
        };
        if track_visible || in_window {
            let visible = visible_answer(&s.assembled_text, s.prompt_thought);
            if s.visible_start.is_none() && !visible.trim().is_empty() {
                s.visible_start = Some(s.gen_tokens.len().saturating_sub(1));
            }
            if let Some(g) = s.refusal_gate.clone() {
                if s.refusal_hit.is_none() && s.visible_start.is_some() {
                    if let Some(cue) = find_refusal_cue(&visible, &g.cues) {
                        s.refusal_hit = Some((cue.to_string(), s.gen_tokens.len()));
                        if g.stop {
                            s.early_stop = Some("refusal_detected");
                            s.finish = Some("refusal_early_stop");
                            if s.stream && !valid_delta.is_empty() {
                                let _ = s.reply.send(JobEvent::Delta { text: valid_delta, logprobs: delta_logprobs });
                            }
                            return true;
                        }
                    }
                }
            }
        }
    }
    if s.stream && (!valid_delta.is_empty() || !delta_logprobs.is_empty()) {
        if s.reply.send(JobEvent::Delta { text: valid_delta, logprobs: delta_logprobs }).is_err() {
            // client déconnecté : libère le slot au lieu de générer pour personne
            s.finish = Some("cancelled");
            return true;
        }
    }
    // v8 : porte U-Space évaluée dans le pas de décodage (points de contrôle 32/64/128/256 par défaut) ;
    // en cas d'arrêt, le GPU est libéré immédiatement, sans attendre la fermeture de la connexion HTTP.
    if let Some(acc) = s.uspace.as_mut() {
        if acc.gate.is_some() {
            let before = acc.n_checkpoints();
            let stop = acc.check_gate(&s.assembled_text).is_some();
            // v9 : trace du point de contrôle (décision continue / arrêt)
            if acc.n_checkpoints() > before {
                if let (Some(tr), Some(h), Some(cp)) = (s.trace.as_ref(), crate::trace::hub(), acc.last_checkpoint_json()) {
                    let fields = format!("\"t\":{:.2},\"step\":{},\"i\":{},{}", s.t_admit.elapsed().as_secs_f64() * 1000.0, step, s.gen_tokens.len(), cp);
                    h.push(&tr.id, crate::trace::event("gate", &tr.id, &fields), None);
                }
            }
            if stop {
                s.finish = Some("uspace_early_stop");
                return true;
            }
        }
    }
    if s.gen_tokens.len() >= s.max_tokens {
        s.finish = Some("length");
        return true;
    }
    s.last_token = tok;
    false
}

/// Vérifie le draft d'une séquence après llama_decode. Le KV contient `last_token` (déjà compté dans n_past
/// par l'appelant) puis les tokens proposés. À chaque position, le token est échantillonné exactement comme en
/// décodage normal (même graine, même fenêtre de pénalités) ; on accepte tant qu'il égale le token proposé.
/// Les positions des drafts rejetés (ou postérieures à la fin) sont retirées du KV.
/// Retourne (séquence terminée, retrait KV réussi).
fn verify_draft(m: &mut LoadedModel, si: usize, s: &mut Seq, stats: &EngineStats, mod_table: &mut Option<NgramMod>, step: u64) -> (bool, bool) {
    let draft = std::mem::take(&mut s.spec.draft);
    let d = draft.len();
    let base = s.batch_idx;
    let kv_end = s.n_past + d;
    let mut accepted = 0usize;
    let mut finished = false;
    for j in 0..=d {
        s.batch_idx = base + j as i32;
        if sample_and_process(m, si, s, step, j) {
            finished = true;
            break;
        }
        let tok = s.last_token;
        if j < d && tok == draft[j] {
            // le token proposé est déjà dans le KV à la position n_past
            m.slots[si].tokens.push(tok);
            s.n_past += 1;
            accepted += 1;
        } else {
            // rejet (ou token bonus après acceptation complète) : `tok` sera évalué au prochain pas
            break;
        }
    }
    let mut ok = true;
    if s.n_past < kv_end {
        ok = unsafe { rs_llama_kv_seq_rm(m.ctx_ptr, m.slots[si].seq_id, s.n_past as i32, -1) } != 0;
    }
    s.spec.drafted += d;
    s.spec.accepted += accepted;
    s.spec.steps += 1;
    stats.spec_steps.fetch_add(1, Ordering::Relaxed);
    stats.spec_drafted.fetch_add(d as u64, Ordering::Relaxed);
    stats.spec_accepted.fetch_add(accepted as u64, Ordering::Relaxed);
    spec_feedback(&mut s.spec, mod_table.as_mut(), d, accepted);
    // v9 : bilan spéculatif du pas dans la trace
    if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
        let fields = format!(
            "\"t\":{:.2},\"step\":{},\"d\":{},\"a\":{},\"ok\":{}",
            s.t_admit.elapsed().as_secs_f64() * 1000.0,
            step,
            d,
            accepted,
            ok
        );
        h.push(&tr.id, crate::trace::event("spec", &tr.id, &fields), None);
    }
    let mut draft = draft;
    draft.clear();
    s.spec.draft = draft; // réutilise l'allocation
    (finished, ok)
}

/// v10 : bloc JSON des instruments de la séquence (fragment commençant par une virgule, vide si aucun
/// instrument n'était demandé et qu'aucun adaptateur n'était appliqué).
fn v10_json(s: &Seq) -> String {
    let mut out = String::new();
    if !s.adapters.is_empty() || !s.cvecs.is_empty() {
        let loras: Vec<String> = s
            .adapters
            .iter()
            .map(|a| format!("{{\"name\":{},\"version\":{},\"scale\":{:.4}}}", json_str(&a.name), a.version, a.scale))
            .collect();
        let cvecs: Vec<String> = s
            .cvecs
            .iter()
            .map(|c| format!("{{\"name\":{},\"version\":{},\"scale\":{:.4},\"layers\":[{}]}}", json_str(&c.name), c.version, c.scale, c.data.layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(",")))
            .collect();
        out.push_str(&format!(
            ",\"adapters\":{{\"signature\":{},\"lora\":[{}],\"control_vectors\":[{}]}}",
            json_str(&s.adapter_sig),
            loras.join(","),
            cvecs.join(",")
        ));
    }
    // raisonnement : actif ?, longueur (rang du premier token visible), réponse vide (budget épuisé dans la pensée)
    let visible_empty = visible_answer(&s.assembled_text, s.prompt_thought).trim().is_empty();
    out.push_str(&format!(
        ",\"thinking\":{{\"enabled\":{},\"reasoning_tokens\":{},\"empty_answer\":{}}}",
        s.reasoning_default,
        s.visible_start.map(|v| v.to_string()).unwrap_or_else(|| "null".to_string()),
        visible_empty
    ));
    if let Some((cue, at)) = &s.refusal_hit {
        out.push_str(&format!(
            ",\"refusal\":{{\"detected\":true,\"cue\":{},\"at_token\":{},\"stopped\":{}}}",
            json_str(cue),
            at,
            s.finish == Some("refusal_early_stop")
        ));
    } else if s.refusal_gate.is_some() {
        out.push_str(",\"refusal\":{\"detected\":false}");
    }
    if let Some(pr) = &s.probe {
        let sc = &s.probe_scores;
        let (mut max_p, mut argmax, mut pivot, mut best_delta) = (f32::NEG_INFINITY, -1i64, -1i64, f32::NEG_INFINITY);
        for (i, &p) in sc.iter().enumerate() {
            if p > max_p {
                max_p = p;
                argmax = i as i64;
            }
            if i > 0 {
                let d = p - sc[i - 1];
                if d > best_delta {
                    best_delta = d;
                    pivot = i as i64;
                }
            }
        }
        out.push_str(&format!(
            ",\"probe\":{{\"name\":{},\"layer\":{},\"threshold\":{:.4},\"min_tokens\":{},\"patience\":{},\"stop\":{},\"prompt_score\":{},\"max\":{},\"argmax\":{},\"pivot\":{},\"pivot_delta\":{},\"hit_at\":{},\"stopped\":{},\"scores\":{}}}",
            json_str(&pr.probe.name),
            pr.probe.layer,
            pr.threshold,
            pr.min_tokens,
            pr.patience,
            pr.stop,
            sc.first().map(|p| format!("{:.6}", p)).unwrap_or_else(|| "null".to_string()),
            if max_p.is_finite() { format!("{:.6}", max_p) } else { "null".to_string() },
            argmax,
            pivot,
            if best_delta.is_finite() { format!("{:.6}", best_delta) } else { "null".to_string() },
            s.probe_hit.map(|h| h.to_string()).unwrap_or_else(|| "null".to_string()),
            s.finish == Some("probe_early_stop"),
            f32_json_array(sc)
        ));
    }
    if let Some(a) = &s.act {
        let n_embd = s.act_out.first().map(|(_, _, h)| h.len()).unwrap_or(0);
        let recs: Vec<String> = s
            .act_out
            .iter()
            .map(|(layer, pos, h)| {
                let data = if a.base64 { format!("\"{}\"", f32_to_base64(h)) } else { f32_json_array(h) };
                format!("{{\"layer\":{},\"position\":{},\"data\":{}}}", layer, json_str(pos), data)
            })
            .collect();
        out.push_str(&format!(
            ",\"activations\":{{\"n_embd\":{},\"layers\":[{}],\"prompt_tail\":{},\"generated\":{},\"encoding\":{},\"records\":[{}]}}",
            n_embd,
            a.layers.iter().map(|l| l.to_string()).collect::<Vec<_>>().join(","),
            a.prompt_tail,
            a.generated,
            if a.base64 { "\"f32le_base64\"" } else { "\"json\"" },
            recs.join(",")
        ));
    }
    if let Some((tok, lp)) = &s.first_token_lp {
        out.push_str(&format!(
            ",\"first_token_logprobs\":{{\"encoding\":\"f32le_base64\",\"n_vocab\":{},\"token\":{},\"data\":\"{}\"}}",
            lp.len(),
            tok,
            f32_to_base64(lp)
        ));
    }
    out
}

fn finish_seq(m: &mut LoadedModel, si: usize, s: Seq, stats: &EngineStats, tick: u64) {
    let t_end = Instant::now();
    let predicted_ms = s.t_first.map(|t| (t_end - t).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let content = if !s.reasoning_default {
        if s.continue_final_message {
            strip_thinking_blocks_preserve_ws(&s.assembled_text)
        } else {
            strip_thinking_blocks(&s.assembled_text)
        }
    } else {
        s.assembled_text.clone()
    };
    let vocab_size = unsafe { rs_llama_vocab_size(m.model_ptr) };
    let ps_end = proc_stats();
    m.slots[si].last_used = tick;
    // v8 : bloc U-Space (≤ 8 pics d'entropie à convertir en texte, le reste est déjà agrégé).
    let (uspace_json, early_stop_reason) = match s.uspace.as_ref() {
        Some(acc) => {
            let piece_of = |id: i32| m.token_to_piece_lossy(id, false);
            (Some(acc.to_json(&piece_of)), acc.early_stop)
        }
        None => (None, None),
    };
    // v10 : arrêt anticipé par la sonde de refus ou la porte lexicale
    let early_stop_reason = early_stop_reason.or(s.early_stop);
    let v10_json = v10_json(&s);
    if s.refusal_hit.is_some() {
        stats.refusals_detected.fetch_add(1, Ordering::Relaxed);
    }
    if s.probe_hit.is_some() {
        stats.probe_hits.fetch_add(1, Ordering::Relaxed);
    }
    let finish_reason = s.finish.unwrap_or("length");
    // v9 : clôture de la session de trace (événement `end` : bilan + texte final).
    let trace_id = s.trace.as_ref().map(|t| t.id.clone());
    if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
        let t_ms = (t_end - s.t_admit).as_secs_f64() * 1000.0;
        let tok_s = if predicted_ms > 0.0 { s.gen_tokens.len() as f64 / (predicted_ms / 1000.0) } else { 0.0 };
        let fields = format!(
            "\"t\":{:.2},\"ts\":{},\"finish\":{},\"n_gen\":{},\"n_prompt\":{},\"n_cached\":{},\"prompt_ms\":{:.1},\"predicted_ms\":{:.1},\"tok_s\":{:.2},\"decode_steps\":{},\"spec\":{{\"type\":\"{}\",\"drafted\":{},\"accepted\":{},\"steps\":{}}},\"early_stop\":{},\"footprint_mib\":{:.1},\"uspace\":{},\"text\":{}",
            t_ms,
            crate::trace::unix_ms(),
            json_str(finish_reason),
            s.gen_tokens.len(),
            s.prompt_tokens.len(),
            s.cached_tokens,
            s.prompt_ms,
            predicted_ms,
            tok_s,
            s.decode_steps,
            s.spec.p.kind.name(),
            s.spec.drafted,
            s.spec.accepted,
            s.spec.steps,
            early_stop_reason.map(json_str).unwrap_or_else(|| "null".to_string()),
            ps_end.phys_footprint as f64 / MIB,
            uspace_json.as_deref().unwrap_or("null"),
            json_str(&content)
        );
        h.finish(&tr.id, crate::trace::event("end", &tr.id, &fields));
    }
    let res = GenerationResult {
        loaded_model_id: m.model_id.clone(),
        vocab_size,
        content,
        finish_reason: finish_reason.to_string(),
        prompt_tokens: s.prompt_tokens.len(),
        cached_tokens: s.cached_tokens,
        evaluated_prompt_tokens: s.prompt_tokens.len() - s.cached_tokens,
        completion_tokens: s.gen_tokens.len(),
        prompt_ms: s.prompt_ms,
        predicted_ms,
        seq_slot_used: m.slots[si].seq_id,
        logprobs: s.logprobs,
        n_seq_slots: m.slots.len(),
        swa_full: m.swa_full,
        kv_reset_reason: s.kv_reset_reason,
        pageins: ps_end.pageins.saturating_sub(s.ps_start.pageins),
        footprint_mib: ps_end.phys_footprint as f64 / MIB,
        peak_footprint_mib: ps_end.lifetime_max_phys_footprint as f64 / MIB,
        queue_ms: s.queue_ms,
        prompt_cache_restored: s.cache_restored,
        concurrent_at_admit: s.concurrent,
        spec_type: s.spec.p.kind.name(),
        spec_drafted: s.spec.drafted,
        spec_accepted: s.spec.accepted,
        spec_steps: s.spec.steps,
        decode_steps: s.decode_steps,
        prep_ms: s.prep_ms,
        admit_order: s.admit_order,
        wired_mib: ps_end.wired_size as f64 / MIB,
        uspace_json,
        early_stop_reason,
        trace_id,
        v10_json,
    };
    if s.finish == Some("cancelled") {
        stats.cancelled.fetch_add(1, Ordering::Relaxed);
    }
    let _ = s.reply.send(JobEvent::Done(Ok(res)));
    stats.completed.fetch_add(1, Ordering::Relaxed);
}

#[derive(Default)]
struct BatchInfo {
    n_tok: usize,
    n_decode: usize,
    n_draft: usize,
    ckpt_changed: bool,
}

/// v10 : signature d'adaptateurs servie à ce pas. La signature active est conservée tant qu'une séquence
/// l'utilise (pas de reconstruction du graphe à chaque pas) ; au-delà de `SIG_SLICE_STEPS` pas consécutifs
/// alors que d'autres signatures attendent, on passe à la plus ancienne séquence d'une autre signature.
fn choose_batch_sig(seqs: &[Option<Seq>], active: &str, slice: &(String, u64)) -> String {
    let mut sigs: Vec<(&str, u64)> = Vec::new();
    for s in seqs.iter().flatten() {
        match sigs.iter_mut().find(|(g, _)| *g == s.adapter_sig) {
            Some(e) => e.1 = e.1.min(s.admit_order),
            None => sigs.push((s.adapter_sig.as_str(), s.admit_order)),
        }
    }
    if sigs.is_empty() {
        return String::new();
    }
    if sigs.len() == 1 {
        return sigs[0].0.to_string();
    }
    let active_present = sigs.iter().any(|(g, _)| *g == active);
    let starve = slice.0 == active && slice.1 >= SIG_SLICE_STEPS;
    if active_present && !starve {
        return active.to_string();
    }
    sigs.sort_by_key(|(_, o)| *o);
    sigs.iter().find(|(g, _)| *g != active).map(|(g, _)| g.to_string()).unwrap_or_else(|| sigs[0].0.to_string())
}

/// Construit le batch du pas : 1 token par séquence en décodage (+ draft spéculatif si `with_spec`), puis
/// morceaux de prefill (coupés sur les frontières de checkpoint SWA). Le nombre total de sorties (logits)
/// reste <= n_outputs_max du contexte (sinon llama.cpp interrompt le processus).
/// v10 : seules les séquences de la signature d'adaptateurs `batch_sig` participent (les autres attendent :
/// `chunk = 0`), car les adaptateurs LoRA et vecteurs de contrôle s'appliquent au contexte entier.
#[allow(clippy::too_many_arguments)]
fn build_batch(
    m: &LoadedModel,
    seqs: &mut [Option<Seq>],
    slot_ckpts: &mut [Vec<Ckpt>],
    spec_capacity: usize,
    with_spec: bool,
    mod_table: &mut Option<NgramMod>,
    stats: &EngineStats,
    max_ckpts: usize,
    use_ckpt: bool,
    batch_sig: &str,
) -> BatchInfo {
    unsafe { rs_batch_clear(m.batch_ptr) };
    let n_batch = m.n_batch as usize;
    let n_ctx = m.n_ctx as usize;
    let mut info = BatchInfo::default();
    let n_active = seqs.iter().filter(|s| s.is_some()).count();
    // une sortie réservée par séquence active (token de décodage ou dernier token de prefill)
    let mut spare_outputs = m.n_outputs_max.saturating_sub(n_active);
    for (si, so) in seqs.iter_mut().enumerate() {
        if let Some(s) = so {
            s.batch_idx = -1;
            s.chunk = 0;
            s.spec.draft.clear();
            if s.adapter_sig != batch_sig {
                continue;
            }
            if s.phase == Phase::Decode {
                let seq_id = m.slots[si].seq_id;
                unsafe { rs_batch_add(m.batch_ptr, s.last_token, s.n_past as i32, seq_id, 1) };
                s.batch_idx = info.n_tok as i32;
                s.chunk = 1;
                info.n_tok += 1;
                info.n_decode += 1;
                if with_spec && s.spec.p.kind != SpecType::Off && spare_outputs > 0 {
                    let rem_gen = s.max_tokens.saturating_sub(s.gen_tokens.len() + 1);
                    let rem_ctx = n_ctx.saturating_sub(s.n_past + 1);
                    let rem_batch = n_batch.saturating_sub(info.n_tok);
                    let cap = s
                        .spec
                        .p
                        .max_draft()
                        .min(spec_capacity)
                        .min(rem_gen)
                        .min(rem_ctx)
                        .min(rem_batch)
                        .min(spare_outputs);
                    let min_len = s.spec.p.min_draft();
                    if cap > 0 && cap >= min_len {
                        propose_draft(&mut s.spec, mod_table, &m.slots[si].tokens, s.last_token, cap, min_len);
                        let d = s.spec.draft.len().min(cap);
                        s.spec.draft.truncate(d);
                        for k in 0..d {
                            unsafe { rs_batch_add(m.batch_ptr, s.spec.draft[k], (s.n_past + 1 + k) as i32, seq_id, 1) };
                        }
                        info.n_tok += d;
                        info.n_draft += d;
                        spare_outputs -= d;
                    }
                }
            }
        }
    }
    let prefill_cap = if info.n_decode > 0 { m.prefill_chunk.min(n_batch) } else { n_batch };
    let mut budget = prefill_cap.min(n_batch.saturating_sub(info.n_tok));
    // v6 (point 4) : équité FIFO du prefill entre slots — tri par `admit_order` croissant
    // au lieu de l'indice de slot `0..n_slots`.
    let mut prefill_slots: Vec<(usize, u64)> = seqs
        .iter()
        .enumerate()
        .filter_map(|(si, so)| so.as_ref().filter(|s| s.phase == Phase::Prefill && s.adapter_sig == batch_sig).map(|s| (si, s.admit_order)))
        .collect();
    prefill_slots.sort_by_key(|&(_, ord)| ord);
    for (si, _) in prefill_slots {
        if budget == 0 {
            break;
        }
        if let Some(s) = seqs[si].as_mut() {
            if s.phase == Phase::Prefill {
                let rem = s.prompt_tokens.len() - s.n_past;
                let tail_need = s
                    .act
                    .as_ref()
                    .map(|a| a.prompt_tail)
                    .unwrap_or(1)
                    .max(1)
                    .min(s.prompt_tokens.len())
                    .min(n_batch);
                if rem <= tail_need && budget < rem {
                    continue;
                }
                let mut take = rem.min(budget);
                if use_ckpt {
                    // morceau coupé sur la prochaine frontière de checkpoint
                    if let Some(&b) = s.ckpt_bounds.iter().find(|&&b| b > s.n_past) {
                        if s.n_past + take > b {
                            take = b - s.n_past;
                        }
                    }
                }
                if take < rem && rem - take < tail_need {
                    take = rem - tail_need;
                }
                if take == 0 {
                    continue;
                }
                if use_ckpt {
                    // le morceau commence sur une frontière : checkpoint de l'état courant (positions < n_past),
                    // pris avant llama_decode comme llama-server
                    if s.ckpt_bounds.contains(&s.n_past) {
                        let at = s.n_past;
                        if let Some(c) = make_checkpoint(m.ctx_ptr, m.slots[si].seq_id, at) {
                            let bytes = c.data.len();
                            let list = &mut slot_ckpts[si];
                            list.retain(|x| x.n_tokens != at);
                            list.push(Arc::new(c));
                            while list.len() > max_ckpts {
                                list.remove(0);
                            }
                            stats.ckpt_created.fetch_add(1, Ordering::Relaxed);
                            info.ckpt_changed = true;
                            // v9 : checkpoint SWA visible dans la trace
                            if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
                                let fields = format!(
                                    "\"t\":{:.2},\"step\":{},\"at\":{},\"bytes\":{}",
                                    s.t_admit.elapsed().as_secs_f64() * 1000.0,
                                    stats.steps.load(Ordering::Relaxed) + 1,
                                    at,
                                    bytes
                                );
                                h.push(&tr.id, crate::trace::event("ckpt", &tr.id, &fields), None);
                            }
                        }
                        s.ckpt_bounds.retain(|&b| b != at);
                    }
                }
                for k in 0..take {
                    let p = s.n_past + k;
                    let last = p + 1 == s.prompt_tokens.len();
                    unsafe { rs_batch_add(m.batch_ptr, s.prompt_tokens[p], p as i32, m.slots[si].seq_id, if last { 1 } else { 0 }) };
                    if last {
                        s.batch_idx = info.n_tok as i32;
                    }
                    info.n_tok += 1;
                }
                s.chunk = take;
                budget -= take;
            }
        }
    }
    info
}

/// Configuration d'un moteur (fixe pour un modèle chargé).
pub(crate) struct EngineCfg {
    pub(crate) max_ckpts: usize,
    pub(crate) mem: Arc<MemBudget>,
}

pub(crate) fn spawn_engine(
    model: LoadedModel,
    stats: Arc<EngineStats>,
    cache: PromptCache,
    ecfg: EngineCfg,
) -> (mpsc::Sender<Job>, thread::JoinHandle<()>) {
    let (tx, rx) = mpsc::channel::<Job>();
    let name = format!("engine-{}", model.model_id);
    let handle = thread::Builder::new()
        .name(name)
        .spawn(move || engine_main(model, rx, stats, cache, ecfg))
        .expect("failed to spawn engine thread");
    (tx, handle)
}

fn engine_main(mut m: LoadedModel, rx: mpsc::Receiver<Job>, stats: Arc<EngineStats>, mut cache: PromptCache, ecfg: EngineCfg) {
    unsafe { rs_llama_set_thread_qos() };
    let mem = Arc::clone(&ecfg.mem);
    let max_ckpts = ecfg.max_ckpts;
    let n_slots = m.slots.len();
    let mut seqs: Vec<Option<Seq>> = (0..n_slots).map(|_| None).collect();
    let mut slot_ckpts: Vec<Vec<Ckpt>> = (0..n_slots).map(|_| Vec::new()).collect();
    let mut pending: VecDeque<Job> = VecDeque::new();
    let mut shutting_down = false;
    let mut tick: u64 = 0;
    let pol = KvPolicy { swa: m.n_swa > 0 && !m.swa_full, n_swa: m.n_swa.max(1), max_ckpts };
    let use_ckpt = pol.swa && pol.max_ckpts > 0;
    let mut spec_capacity = m.spec_capacity;
    let mut mod_table: Option<NgramMod> = None;
    // v10 : (signature servie, pas consécutifs) pour l'équité entre signatures d'adaptateurs
    let mut sig_slice: (String, u64) = (String::new(), 0);

    loop {
        // 1) Réception des travaux (bloquante si rien à faire)
        let n_active = seqs.iter().filter(|s| s.is_some()).count();
        if n_active == 0 && pending.is_empty() {
            if shutting_down {
                break;
            }
            match rx.recv() {
                Ok(j) => pending.push_back(j),
                Err(_) => break,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(j) => pending.push_back(j),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    shutting_down = true;
                    break;
                }
            }
        }

        // 2) Admission FIFO des requêtes chat dans les slots libres ; réductions de cache et retraits LoRA demandés
        let mut kept: VecDeque<Job> = VecDeque::new();
        while let Some(job) = pending.pop_front() {
            match &job.kind {
                JobKind::Shutdown => shutting_down = true,
                JobKind::TrimCache { target_bytes, ack } => {
                    let freed = trim_cache(&mut cache, &mut slot_ckpts, &seqs, &stats, &mem, *target_bytes);
                    if let Some(a) = ack {
                        let _ = a.send(freed);
                    }
                }
                JobKind::UnloadLora { name, ack } => {
                    let mut removed = false;
                    if let Some(old) = m.loras.remove(name) {
                        m.retired_loras.push((old.ptr, old.bytes));
                        removed = true;
                    }
                    for si in 0..n_slots {
                        if seqs[si].is_none() && crate::adapters::sig_mentions_lora(&m.slots[si].adapter_sig, name) {
                            unsafe { rs_llama_kv_seq_rm(m.ctx_ptr, m.slots[si].seq_id, 0, -1) };
                            m.slots[si].tokens.clear();
                            m.slots[si].adapter_sig.clear();
                            slot_ckpts[si].clear();
                        }
                    }
                    cache.evict_matching_lora(name);
                    let _ = retire_adapters(&mut m, &seqs, &stats);
                    update_lora_stats(&m, &stats);
                    account(&cache, &slot_ckpts, &stats, &mem);
                    enforce_budget(&mut cache, &mut slot_ckpts, &seqs, &stats, &mem);
                    if let Some(a) = ack {
                        let _ = a.send(removed);
                    }
                }
                JobKind::Chat { .. } => {
                    if shutting_down {
                        if let Some(r) = &job.reply {
                            let _ = r.send(JobEvent::Done(Err("model unloaded (evicted), retry".to_string())));
                        }
                    } else if seqs.iter().any(|s| s.is_none()) {
                        tick += 1;
                        admit(
                            &mut m,
                            &mut seqs,
                            &mut slot_ckpts,
                            job,
                            &mut cache,
                            pol,
                            &stats,
                            tick,
                            &mem,
                        );
                        account(&cache, &slot_ckpts, &stats, &mem);
                        enforce_budget(&mut cache, &mut slot_ckpts, &seqs, &stats, &mem);
                    } else {
                        kept.push_back(job);
                    }
                }
            }
        }
        pending = kept;
        stats.queued.store(pending.len(), Ordering::Relaxed);
        let n_active = seqs.iter().filter(|s| s.is_some()).count();
        stats.active.store(n_active, Ordering::Relaxed);
        if n_active == 0 {
            continue;
        }

        // 3) Construction du batch : 1 token (+ draft) par séquence en décodage, puis morceaux de prefill
        // v10 : une seule signature d'adaptateurs par pas (LoRA / vecteurs de contrôle appliqués au contexte).
        let t_step = Instant::now();
        let batch_sig = choose_batch_sig(&seqs, &m.active_sig, &sig_slice);
        if sig_slice.0 == batch_sig {
            sig_slice.1 += 1;
        } else {
            sig_slice = (batch_sig.clone(), 1);
        }
        let mut info = build_batch(&m, &mut seqs, &mut slot_ckpts, spec_capacity, spec_capacity > 0, &mut mod_table, &stats, max_ckpts, use_ckpt, &batch_sig);
        let sb = mod_table.as_ref().map(|t| t.bytes()).unwrap_or(0);
        if info.ckpt_changed || sb != stats.spec_bytes.load(Ordering::Relaxed) {
            stats.spec_bytes.store(sb, Ordering::Relaxed);
            account(&cache, &slot_ckpts, &stats, &mem);
            enforce_budget(&mut cache, &mut slot_ckpts, &seqs, &stats, &mem);
        }
        if info.n_tok == 0 {
            continue;
        }
        // v9 : séquences tracées participant à ce pas (événement `step` partagé) et état des slots avant
        // l'échantillonnage (phase, n_past, morceau de ce pas).
        let traced_sids: Vec<String> =
            seqs.iter().filter_map(|s| s.as_ref().and_then(|s| s.trace.as_ref().map(|t| t.id.clone()))).collect();
        let slot_states: Vec<crate::trace::SlotState> = if traced_sids.is_empty() {
            Vec::new()
        } else {
            (0..n_slots)
                .map(|si| crate::trace::SlotState {
                    slot: m.slots[si].seq_id,
                    sid: seqs[si].as_ref().and_then(|s| s.trace.as_ref().map(|t| t.id.clone())),
                    phase: seqs[si].as_ref().map(|s| if s.phase == Phase::Prefill { "prefill" } else { "decode" }),
                    n_past: seqs[si].as_ref().map(|s| s.n_past).unwrap_or(0),
                    n_prompt: seqs[si].as_ref().map(|s| s.prompt_tokens.len()).unwrap_or(0),
                    n_kv: m.slots[si].tokens.len(),
                    chunk: seqs[si].as_ref().map(|s| s.chunk).unwrap_or(0),
                })
                .collect()
        };

        // 4) Décodage ; KV plein : nouvel essai sans drafts, puis en libérant les slots inactifs
        // v10 : adaptateurs de la signature servie appliqués au contexte, capture d'activations préparée
        apply_adapters(&mut m, &seqs, &batch_sig, &stats);
        moe_prepare(&m, &seqs);
        capture_prepare(&m, &seqs);
        let mut rc = unsafe { rs_batch_decode(m.ctx_ptr, m.batch_ptr) };
        if rc == 1 && info.n_draft > 0 {
            stats.spec_fallbacks.fetch_add(1, Ordering::Relaxed);
            info = build_batch(&m, &mut seqs, &mut slot_ckpts, spec_capacity, false, &mut mod_table, &stats, max_ckpts, use_ckpt, &batch_sig);
            moe_prepare(&m, &seqs);
            capture_prepare(&m, &seqs);
            rc = unsafe { rs_batch_decode(m.ctx_ptr, m.batch_ptr) };
        }
        if rc != 0 {
            let mut freed = false;
            for si in 0..n_slots {
                if seqs[si].is_none() && !m.slots[si].tokens.is_empty() {
                    unsafe { rs_llama_kv_seq_rm(m.ctx_ptr, m.slots[si].seq_id, 0, -1) };
                    m.slots[si].tokens.clear();
                    slot_ckpts[si].clear();
                    freed = true;
                }
            }
            if freed {
                account(&cache, &slot_ckpts, &stats, &mem);
                moe_prepare(&m, &seqs);
                capture_prepare(&m, &seqs);
                rc = unsafe { rs_batch_decode(m.ctx_ptr, m.batch_ptr) };
            }
        }
        if rc != 0 {
            stats.decode_failures.fetch_add(1, Ordering::Relaxed);
            for si in 0..n_slots {
                let involved = seqs[si].as_ref().map(|s| s.chunk > 0).unwrap_or(false);
                if involved {
                    if let Some(s) = seqs[si].take() {
                        unsafe { rs_llama_kv_seq_rm(m.ctx_ptr, m.slots[si].seq_id, 0, -1) };
                        m.slots[si].tokens.clear();
                        slot_ckpts[si].clear();
                        let msg = format!(
                            "llama_decode failed with code {} ({} concurrent sequences, KV cache full?)",
                            rc, n_active
                        );
                        // v9 : la trace est close par un événement `error`
                        if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
                            let fields = format!(
                                "\"t\":{:.2},\"ts\":{},\"message\":{},\"n_gen\":{}",
                                s.t_admit.elapsed().as_secs_f64() * 1000.0,
                                crate::trace::unix_ms(),
                                json_str(&msg),
                                s.gen_tokens.len()
                            );
                            h.finish(&tr.id, crate::trace::event("error", &tr.id, &fields));
                        }
                        let _ = s.reply.send(JobEvent::Done(Err(msg)));
                    }
                }
            }
            account(&cache, &slot_ckpts, &stats, &mem);
            continue;
        }
        let step = stats.steps.fetch_add(1, Ordering::Relaxed) + 1;
        stats.batch_tokens.fetch_add(info.n_tok as u64, Ordering::Relaxed);
        stats.decode_tokens.fetch_add(info.n_decode as u64, Ordering::Relaxed);

        // 5) Mise à jour du KV suivi, échantillonnage (vérification des drafts), fin de séquence.
        // llama_decode est asynchrone (Metal) : si une séquence termine son prefill dans ce pas, on attend le
        // GPU avant d'horodater (sinon le temps GPU du prefill glisse dans predicted_ms, comme mesuré).
        let prefill_done_now = seqs.iter().any(|s| matches!(s, Some(s) if s.phase == Phase::Prefill && s.batch_idx >= 0));
        let t_sync = if prefill_done_now {
            unsafe { rs_llama_sync(m.ctx_ptr) };
            Some(Instant::now())
        } else {
            None
        };
        // séquences terminées dans ce pas : (slot, terminée normalement, retrait KV des drafts échoué)
        let mut done: Vec<(usize, bool, bool)> = Vec::new();
        for si in 0..n_slots {
            let mut rollback_failed = false;
            let finished = match seqs[si].as_mut() {
                None => false,
                Some(s) => {
                    if s.chunk == 0 {
                        false
                    } else if s.phase == Phase::Decode {
                        m.slots[si].tokens.push(s.last_token);
                        s.n_past += 1;
                        s.decode_steps += 1;
                        if s.spec.draft.is_empty() {
                            sample_and_process(&m, si, s, step, 0)
                        } else {
                            let (fin, ok) = verify_draft(&mut m, si, s, &stats, &mut mod_table, step);
                            rollback_failed = !ok;
                            fin
                        }
                    } else {
                        let start = s.n_past;
                        m.slots[si].tokens.extend_from_slice(&s.prompt_tokens[start..start + s.chunk]);
                        s.n_past += s.chunk;
                        // v9 : progression du prefill dans la trace
                        if let (Some(tr), Some(h)) = (s.trace.as_ref(), crate::trace::hub()) {
                            let fields = format!(
                                "\"t\":{:.2},\"step\":{},\"n_past\":{},\"n_prompt\":{},\"chunk\":{}",
                                s.t_admit.elapsed().as_secs_f64() * 1000.0,
                                step,
                                s.n_past,
                                s.prompt_tokens.len(),
                                s.chunk
                            );
                            h.push(&tr.id, crate::trace::event("prefill", &tr.id, &fields), None);
                        }
                        if s.batch_idx >= 0 {
                            s.phase = Phase::Decode;
                            let now = t_sync.unwrap_or_else(Instant::now);
                            s.prompt_ms = (now - s.t_admit).as_secs_f64() * 1000.0;
                            s.t_first = Some(now);
                            sample_and_process(&m, si, s, step, 0)
                        } else {
                            false
                        }
                    }
                }
            };
            if rollback_failed {
                eprintln!(
                    "[llamaserver.rust] {} : retrait KV des drafts rejetés impossible, décodage spéculatif désactivé pour ce modèle",
                    m.model_id
                );
                spec_capacity = 0;
            }
            if finished || rollback_failed {
                done.push((si, finished, rollback_failed));
            }
        }
        // v9 : événement `step` (durée du pas GPU compris — l'échantillonnage a synchronisé —, composition du
        // batch, état des slots avant le pas, empreinte mémoire), partagé par les séquences tracées du pas.
        // Publié avant la clôture des séquences terminées : `end` reste le dernier événement d'une session.
        if !traced_sids.is_empty() {
            if let Some(h) = crate::trace::hub() {
                let n_prefill = info.n_tok.saturating_sub(info.n_decode + info.n_draft);
                let ps = proc_stats();
                let ev = crate::trace::step_event(
                    &traced_sids,
                    step,
                    t_step.elapsed().as_secs_f64() * 1000.0,
                    info.n_tok,
                    info.n_decode,
                    info.n_draft,
                    n_prefill,
                    m.n_ctx as usize,
                    &slot_states,
                    ps.phys_footprint as f64 / MIB,
                );
                h.push_step(&traced_sids, ev);
            }
        }
        for (si, finished, rollback_failed) in done {
            if let Some(mut s) = seqs[si].take() {
                if rollback_failed && !finished {
                    s.finish = Some("error_spec_rollback");
                }
                tick += 1;
                finish_seq(&mut m, si, s, &stats, tick);
                if rollback_failed {
                    // KV incohérent : le slot repart de zéro
                    unsafe { rs_llama_kv_seq_rm(m.ctx_ptr, m.slots[si].seq_id, 0, -1) };
                    m.slots[si].tokens.clear();
                    slot_ckpts[si].clear();
                    account(&cache, &slot_ckpts, &stats, &mem);
                }
            }
        }
        stats.active.store(seqs.iter().filter(|s| s.is_some()).count(), Ordering::Relaxed);
        // v10 : adaptateurs remplacés ou déchargés libérés dès qu'aucune séquence active ne les référence
        if retire_adapters(&mut m, &seqs, &stats) {
            account(&cache, &slot_ckpts, &stats, &mem);
        }
    }

    for job in pending {
        if let Some(r) = job.reply {
            let _ = r.send(JobEvent::Done(Err("model unloaded (evicted), retry".to_string())));
        }
        match job.kind {
            JobKind::TrimCache { ack: Some(a), .. } => {
                let _ = a.send(0);
            }
            JobKind::UnloadLora { ack: Some(a), .. } => {
                let _ = a.send(false);
            }
            _ => {}
        }
    }
    stats.active.store(0, Ordering::Relaxed);
    stats.queued.store(0, Ordering::Relaxed);
    // libère cache, checkpoints, adaptateurs et table ngram-mod, puis retire la part dynamique du budget global
    cache.entries.clear();
    cache.recount();
    for l in slot_ckpts.iter_mut() {
        l.clear();
    }
    drop(mod_table);
    stats.spec_bytes.store(0, Ordering::Relaxed);
    stats.loaded_loras.store(0, Ordering::Relaxed);
    stats.lora_bytes.store(0, Ordering::Release);
    account(&cache, &slot_ckpts, &stats, &mem);
    drop(m); // libère contexte, batch, adaptateurs LoRA et modèle sur le thread qui les utilisait
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_answer_handles_all_prompt_thought_modes() {
        // Gemma 4 : canal ouvert dans le prompt
        assert_eq!(visible_answer("je réfléchis encore", PromptThought::Gemma4Channel), "");
        assert_eq!(
            visible_answer("analyse interne<channel|>Voici la réponse.", PromptThought::Gemma4Channel),
            "Voici la réponse."
        );
        // Qwen 3 : balise <think> ouverte dans le prompt
        assert_eq!(visible_answer("thinking step 1", PromptThought::ThinkTag), "");
        assert_eq!(
            visible_answer("thinking step 1</think>\nRéponse Qwen3.", PromptThought::ThinkTag),
            "\nRéponse Qwen3."
        );
        // Qwen 2.5 / Gemma 3 / Generic / enable_thinking=false : aucun canal ouvert dans le prompt
        assert_eq!(
            visible_answer("Je ne peux pas répondre à cette demande.", PromptThought::None),
            "Je ne peux pas répondre à cette demande."
        );
        // Bloc fermé puis bloc ouvert non fermé
        assert_eq!(
            visible_answer("<|channel>thought\nplan<channel|>Visible<|channel>thought\nsuite", PromptThought::None),
            "Visible"
        );
    }

    #[test]
    fn reusable_respects_tail_keep_for_prompt_activations() {
        let slot = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let pol = KvPolicy { swa: false, n_swa: 1, max_ckpts: 0 };
        assert_eq!(reusable(&slot, 0, &[], &prompt, pol, 1), (7, None));
        assert_eq!(reusable(&slot, 0, &[], &prompt, pol, 4), (4, None));
        assert_eq!(reusable(&slot, 0, &[], &prompt, pol, 8), (0, None));
    }
}
