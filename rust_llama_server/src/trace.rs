//! Traçage visuel des états du modèle (v9).
//!
//! Capture, pas à pas, l'état d'une séquence pendant le prefill et le décodage — token échantillonné, K meilleurs
//! candidats, entropies (top-K normalisée et vocabulaire complet), projection U-Space, drafts spéculatifs,
//! checkpoints SWA, occupation des slots KV, empreinte mémoire et durée de chaque `llama_decode` — puis :
//!
//! - la **publie en temps réel** aux abonnés SSE (`GET /v1/trace/live[?id=…]`) ;
//! - la **conserve en mémoire** (sessions bornées en nombre, en événements et en octets) pour la **relecture**
//!   étape par étape (`GET /v1/trace/session?id=…`), l'export (`POST /v1/trace/save`) et la **fourche**
//!   depuis une étape (`"trace_fork": {"id": …, "at": N}` dans une requête chat : le prompt et les N premiers
//!   tokens générés de la session sont rejoués tels quels, avec d'autres paramètres d'échantillonnage).
//!
//! L'interface embarquée (`GET /viz`, [viz.html](viz.html)) consomme ces flux : vue temps réel, relecture,
//! fourche. Toute la capture est **opt-in** (`"trace": true` par requête, ou `--trace all`) : une requête non
//! tracée ne paie rien (un test de `Option` par token).
//!
//! Format : un événement = un objet JSON `{"ev": "<type>", "sid": "<session>", …}`. Types :
//! `start`, `prefill`, `ckpt`, `tok`, `spec`, `step` (niveau moteur, partagé par les séquences tracées actives),
//! `end`, `error`. Les événements sont sérialisés une seule fois (chaînes partagées `Arc<str>`) pour la session
//! et pour tous les abonnés.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::OnceLock;

/// Candidats top-K conservés par pas (le sampler en fournit au plus 20).
pub(crate) const TRACE_TOPK_DEFAULT: usize = 10;
pub(crate) const TRACE_TOPK_MAX: usize = 20;
/// Longueur maximale (octets UTF-8) de l'aperçu du prompt dans l'événement `start`.
pub(crate) const PROMPT_PREVIEW_BYTES: usize = 1500;
/// Profondeur du canal d'un abonné SSE : au-delà, les événements sont perdus pour cet abonné (compteur `lost`).
const SUB_CHANNEL_DEPTH: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TraceMode {
    /// Aucune capture, routes `/v1/trace/*` désactivées (503), `/viz` servi quand même.
    Off,
    /// Capture des requêtes qui le demandent (`"trace": true | {...}`).
    OnDemand,
    /// Capture de toutes les requêtes chat.
    All,
}

impl TraceMode {
    pub(crate) fn parse(s: &str) -> Option<TraceMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "false" | "no" | "none" => Some(TraceMode::Off),
            "on" | "1" | "true" | "yes" | "demand" | "on-demand" | "request" => Some(TraceMode::OnDemand),
            "all" | "always" | "every" => Some(TraceMode::All),
            _ => None,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            TraceMode::Off => "off",
            TraceMode::OnDemand => "on",
            TraceMode::All => "all",
        }
    }
}

/// Demande de traçage d'une requête (préparée dans le thread HTTP).
#[derive(Clone, Debug)]
pub(crate) struct TraceReq {
    /// Identifiant souhaité par le client (l'interface le choisit pour filtrer le flux live avant la réponse).
    pub(crate) id: Option<String>,
    pub(crate) topk: usize,
    /// v9 : routage des experts MoE par token (`"experts": true | {"keep": K}`), K = candidats par couche souhaités
    /// (borné par la configuration du contexte, `--trace-experts-keep`).
    pub(crate) experts: Option<usize>,
}

/// État de traçage d'une séquence active (dans le moteur).
pub(crate) struct SeqTrace {
    pub(crate) id: String,
    pub(crate) topk: usize,
    /// Routage MoE demandé et disponible pour ce modèle : nombre de candidats par couche émis dans `tok`.
    pub(crate) experts: Option<usize>,
}

pub(crate) struct TraceSession {
    pub(crate) id: String,
    pub(crate) model: String,
    pub(crate) slot: i32,
    pub(crate) started_unix_ms: u64,
    pub(crate) finished: bool,
    pub(crate) start_json: Arc<str>,
    pub(crate) end_json: Option<Arc<str>>,
    pub(crate) events: Vec<Arc<str>>,
    pub(crate) dropped: usize,
    pub(crate) bytes: usize,
    pub(crate) n_tokens: usize,
    /// Tokens du prompt et tokens générés : fourche depuis une étape (`trace_fork`), indépendante du cap d'événements.
    pub(crate) prompt_tokens: Vec<i32>,
    pub(crate) gen_tokens: Vec<i32>,
}

struct Subscriber {
    tx: mpsc::SyncSender<Arc<str>>,
    filter: Option<String>,
    lost: u64,
}

struct HubInner {
    sessions: VecDeque<TraceSession>,
    subs: Vec<Subscriber>,
    total_bytes: usize,
}

/// v9.3 : métadonnées d'une session archivée sur disque (`<dir>/<id>.json`), lues dans l'en-tête du fichier.
#[derive(Clone)]
struct ArchiveMeta {
    len: u64,
    mtime_ms: u64,
    id: String,
    model: String,
    slot: i64,
    started_unix_ms: u64,
    finished: bool,
    n_tokens: i64,
    n_prompt: i64,
    n_events: i64,
    file: String,
}

pub(crate) struct TraceHub {
    pub(crate) mode: TraceMode,
    pub(crate) max_sessions: usize,
    pub(crate) max_events: usize,
    pub(crate) max_bytes: usize,
    pub(crate) dir: PathBuf,
    /// v9.3 : archivage automatique de chaque session terminée dans `dir` (relecture sans modèle).
    pub(crate) persist: bool,
    next_id: AtomicU64,
    inner: Mutex<HubInner>,
    archive_cache: Mutex<HashMap<PathBuf, ArchiveMeta>>,
    pub(crate) events_total: AtomicU64,
    pub(crate) sessions_total: AtomicU64,
    pub(crate) evicted_total: AtomicU64,
}

static HUB: OnceLock<TraceHub> = OnceLock::new();

/// Initialise le concentrateur (une fois, au démarrage). `TraceMode::Off` ne crée rien.
pub(crate) fn init(mode: TraceMode, max_sessions: usize, max_events: usize, max_bytes: usize, dir: PathBuf, persist: bool) {
    if mode == TraceMode::Off {
        return;
    }
    if persist {
        if let Err(e) = fs::create_dir_all(&dir) {
            eprintln!("[llamaserver.rust] trace archive dir {}: {} (archivage désactivé)", dir.display(), e);
        }
    }
    let _ = HUB.set(TraceHub {
        mode,
        max_sessions: max_sessions.max(1),
        max_events: max_events.max(64),
        max_bytes: max_bytes.max(1 << 20),
        persist: persist && dir.is_dir(),
        dir,
        next_id: AtomicU64::new(1),
        inner: Mutex::new(HubInner { sessions: VecDeque::new(), subs: Vec::new(), total_bytes: 0 }),
        archive_cache: Mutex::new(HashMap::new()),
        events_total: AtomicU64::new(0),
        sessions_total: AtomicU64::new(0),
        evicted_total: AtomicU64::new(0),
    });
}

/// Concentrateur actif, `None` si `--trace off`.
pub(crate) fn hub() -> Option<&'static TraceHub> {
    HUB.get()
}

pub(crate) fn unix_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// `{"ev":"<ev>","sid":"<sid>",<fields>}` (`fields` sans accolades, éventuellement vide).
pub(crate) fn event(ev: &str, sid: &str, fields: &str) -> String {
    let mut s = String::with_capacity(fields.len() + sid.len() + 32);
    s.push_str("{\"ev\":\"");
    s.push_str(ev);
    s.push_str("\",\"sid\":");
    json_escape_into(&mut s, sid);
    if !fields.is_empty() {
        s.push(',');
        s.push_str(fields);
    }
    s.push('}');
    s
}

/// Identifiant de session sûr : `[A-Za-z0-9._:-]`, 64 caractères max.
fn sanitize_id(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '-')).take(64).collect()
}

/// Nombre réel JSON (NaN / ∞ -> 0).
pub(crate) fn fnum(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

impl TraceHub {
    fn lock(&self) -> std::sync::MutexGuard<'_, HubInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn broadcast(inner: &mut HubInner, sids: &[&str], ev: &Arc<str>) {
        inner.subs.retain_mut(|s| {
            if let Some(f) = s.filter.as_deref() {
                if !sids.iter().any(|x| *x == f) {
                    return true;
                }
            }
            match s.tx.try_send(Arc::clone(ev)) {
                Ok(()) => true,
                Err(mpsc::TrySendError::Full(_)) => {
                    s.lost += 1;
                    true
                }
                Err(mpsc::TrySendError::Disconnected(_)) => false,
            }
        });
    }

    /// Évince les sessions les plus anciennes (terminées d'abord) tant que les bornes sont dépassées.
    fn evict(&self, inner: &mut HubInner, reserve_one: bool) {
        let max_sessions = if reserve_one { self.max_sessions.saturating_sub(1) } else { self.max_sessions };
        loop {
            let over_count = inner.sessions.len() > max_sessions;
            let over_bytes = inner.total_bytes > self.max_bytes && inner.sessions.len() > 1;
            if !over_count && !over_bytes {
                break;
            }
            let idx = inner.sessions.iter().position(|s| s.finished).unwrap_or(0);
            if let Some(s) = inner.sessions.remove(idx) {
                inner.total_bytes = inner.total_bytes.saturating_sub(s.bytes);
                self.evicted_total.fetch_add(1, Ordering::Relaxed);
            } else {
                break;
            }
        }
    }

    fn append(inner: &mut HubInner, idx: usize, ev: &Arc<str>, max_events: usize) {
        let s = &mut inner.sessions[idx];
        if s.events.len() >= max_events {
            s.dropped += 1;
        } else {
            s.events.push(Arc::clone(ev));
            s.bytes += ev.len();
            inner.total_bytes += ev.len();
        }
    }

    /// Ouvre une session et publie l'événement `start` (`fields` = champs JSON supplémentaires, sans `ev`/`sid`/`ts`).
    pub(crate) fn start_session(&self, wanted: Option<&str>, model: &str, slot: i32, prompt_tokens: Vec<i32>, fields: &str) -> String {
        let mut inner = self.lock();
        let mut id = wanted.map(sanitize_id).filter(|s| !s.is_empty()).unwrap_or_default();
        if id.is_empty() || inner.sessions.iter().any(|s| s.id == id) {
            loop {
                let n = self.next_id.fetch_add(1, Ordering::Relaxed);
                let cand = if id.is_empty() { format!("tr-{}", n) } else { format!("{}-{}", id, n) };
                if !inner.sessions.iter().any(|s| s.id == cand) {
                    id = cand;
                    break;
                }
            }
        }
        self.evict(&mut inner, true);
        let ts = unix_ms();
        let start: Arc<str> = Arc::from(event(
            "start",
            &id,
            &format!("\"ts\":{},\"model\":{},\"slot\":{},{}", ts, json_str(model), slot, fields),
        ));
        let bytes = start.len();
        inner.sessions.push_back(TraceSession {
            id: id.clone(),
            model: model.to_string(),
            slot,
            started_unix_ms: ts,
            finished: false,
            start_json: Arc::clone(&start),
            end_json: None,
            events: vec![Arc::clone(&start)],
            dropped: 0,
            bytes,
            n_tokens: 0,
            prompt_tokens,
            gen_tokens: Vec::new(),
        });
        inner.total_bytes += bytes;
        self.sessions_total.fetch_add(1, Ordering::Relaxed);
        self.events_total.fetch_add(1, Ordering::Relaxed);
        Self::broadcast(&mut inner, &[id.as_str()], &start);
        id
    }

    /// Publie un événement de séquence (déjà sérialisé par [`event`]). `token` = token généré à enregistrer.
    pub(crate) fn push(&self, sid: &str, json: String, token: Option<i32>) {
        let ev: Arc<str> = Arc::from(json);
        let mut inner = self.lock();
        if let Some(idx) = inner.sessions.iter().position(|s| s.id == sid) {
            if let Some(t) = token {
                let s = &mut inner.sessions[idx];
                s.gen_tokens.push(t);
                s.n_tokens += 1;
            }
            Self::append(&mut inner, idx, &ev, self.max_events);
        }
        self.events_total.fetch_add(1, Ordering::Relaxed);
        Self::broadcast(&mut inner, &[sid], &ev);
    }

    /// Événement de niveau moteur (`step`) : enregistré dans chaque session tracée active, diffusé une fois.
    pub(crate) fn push_step(&self, sids: &[String], json: String) {
        if sids.is_empty() {
            return;
        }
        let ev: Arc<str> = Arc::from(json);
        let mut inner = self.lock();
        for sid in sids {
            if let Some(idx) = inner.sessions.iter().position(|s| &s.id == sid) {
                Self::append(&mut inner, idx, &ev, self.max_events);
            }
        }
        self.events_total.fetch_add(1, Ordering::Relaxed);
        let refs: Vec<&str> = sids.iter().map(|s| s.as_str()).collect();
        Self::broadcast(&mut inner, &refs, &ev);
    }

    /// Clôt la session (`end` ou `error`) ; l'événement est conservé même si le cap d'événements est atteint.
    pub(crate) fn finish(&self, sid: &str, json: String) {
        let ev: Arc<str> = Arc::from(json);
        let mut inner = self.lock();
        let mut to_write: Option<(PathBuf, String)> = None;
        if let Some(idx) = inner.sessions.iter().position(|s| s.id == sid) {
            {
                let s = &mut inner.sessions[idx];
                s.finished = true;
                s.end_json = Some(Arc::clone(&ev));
                s.events.push(Arc::clone(&ev));
                s.bytes += ev.len();
            }
            inner.total_bytes += ev.len();
            // v9.3 : archive sur disque (le corps est sérialisé sous le verrou, écrit par un thread dédié)
            if self.persist {
                to_write = Some((self.archive_path(sid), Self::session_body(&inner.sessions[idx])));
            }
            self.evict(&mut inner, false);
        }
        self.events_total.fetch_add(1, Ordering::Relaxed);
        Self::broadcast(&mut inner, &[sid], &ev);
        drop(inner);
        if let Some((path, body)) = to_write {
            thread::spawn(move || {
                if let Err(e) = write_file_atomic(&path, body.as_bytes()) {
                    eprintln!("[llamaserver.rust] trace archive {}: {}", path.display(), e);
                }
            });
        }
    }

    pub(crate) fn subscribe(&self, filter: Option<String>) -> mpsc::Receiver<Arc<str>> {
        let (tx, rx) = mpsc::sync_channel::<Arc<str>>(SUB_CHANNEL_DEPTH);
        self.lock().subs.push(Subscriber { tx, filter, lost: 0 });
        rx
    }

    fn summary(s: &TraceSession) -> String {
        format!(
            "{{\"id\":{},\"model\":{},\"slot\":{},\"started_unix_ms\":{},\"finished\":{},\"n_tokens\":{},\"n_prompt\":{},\"n_events\":{},\"dropped\":{},\"bytes\":{},\"start\":{},\"end\":{}}}",
            json_str(&s.id),
            json_str(&s.model),
            s.slot,
            s.started_unix_ms,
            s.finished,
            s.n_tokens,
            s.prompt_tokens.len(),
            s.events.len(),
            s.dropped,
            s.bytes,
            s.start_json,
            s.end_json.as_deref().unwrap_or("null")
        )
    }

    /// Liste des sessions (la plus récente en premier).
    pub(crate) fn sessions_json(&self) -> String {
        let inner = self.lock();
        let mut out = String::from("{\"sessions\":[");
        for (i, s) in inner.sessions.iter().rev().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&Self::summary(s));
        }
        out.push_str(&format!("],\"total_bytes\":{},\"subscribers\":{}}}", inner.total_bytes, inner.subs.len()));
        out
    }

    /// Résumé compact (sans `start`/`end`, déjà présents dans les événements) : en-tête des fichiers d'archive.
    fn summary_compact(s: &TraceSession) -> String {
        format!(
            "{{\"id\":{},\"model\":{},\"slot\":{},\"started_unix_ms\":{},\"finished\":{},\"n_tokens\":{},\"n_prompt\":{},\"n_events\":{},\"dropped\":{},\"bytes\":{},\"archived_unix_ms\":{}}}",
            json_str(&s.id),
            json_str(&s.model),
            s.slot,
            s.started_unix_ms,
            s.finished,
            s.n_tokens,
            s.prompt_tokens.len(),
            s.events.len(),
            s.dropped,
            s.bytes,
            unix_ms()
        )
    }

    /// Corps complet d'une session (même format en mémoire et sur disque) : `{"session":…,"prompt_tokens":[…],"events":[…]}`.
    fn session_body(s: &TraceSession) -> String {
        let mut out = String::with_capacity(s.bytes + 512);
        out.push_str("{\"session\":");
        out.push_str(&Self::summary_compact(s));
        out.push_str(",\"prompt_tokens\":[");
        for (i, t) in s.prompt_tokens.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&t.to_string());
        }
        out.push_str("],\"events\":[");
        for (i, e) in s.events.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(e);
        }
        out.push_str("]}");
        out
    }

    /// Session complète (relecture) : résumé + tous les événements conservés, dans l'ordre.
    pub(crate) fn session_json(&self, id: &str) -> Option<String> {
        let inner = self.lock();
        let s = inner.sessions.iter().find(|s| s.id == id)?;
        Some(Self::session_body(s))
    }

    /// Tokens (prompt, générés) d'une session, pour une fourche.
    pub(crate) fn session_tokens(&self, id: &str) -> Option<(Vec<i32>, Vec<i32>)> {
        let inner = self.lock();
        let s = inner.sessions.iter().find(|s| s.id == id)?;
        Some((s.prompt_tokens.clone(), s.gen_tokens.clone()))
    }

    pub(crate) fn delete(&self, id: &str) -> bool {
        let mut inner = self.lock();
        match inner.sessions.iter().position(|s| s.id == id) {
            Some(i) => {
                if let Some(s) = inner.sessions.remove(i) {
                    inner.total_bytes = inner.total_bytes.saturating_sub(s.bytes);
                }
                true
            }
            None => false,
        }
    }

    /// Supprime les sessions terminées ; retourne leur nombre.
    pub(crate) fn clear(&self) -> usize {
        let mut inner = self.lock();
        let before = inner.sessions.len();
        inner.sessions.retain(|s| !s.finished);
        inner.total_bytes = inner.sessions.iter().map(|s| s.bytes).sum();
        before - inner.sessions.len()
    }

    /// Écrit la session dans `<dir>/<id>.json` (ou `path` s'il est fourni) ; retourne le chemin écrit.
    pub(crate) fn save(&self, id: &str, path: Option<&str>) -> Result<PathBuf, String> {
        let body = self.session_json(id).ok_or_else(|| format!("trace session not found: '{}'", id))?;
        let target = match path {
            Some(p) if !p.is_empty() => PathBuf::from(p),
            _ => self.dir.join(format!("{}.json", sanitize_id(id))),
        };
        write_file_atomic(&target, body.as_bytes())?;
        Ok(target)
    }

    /// Chemin d'archive d'une session : `<dir>/<id>.json`.
    pub(crate) fn archive_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{}.json", sanitize_id(id)))
    }

    /// Session archivée (contenu brut du fichier, même format que `session_json`), `None` si absente.
    pub(crate) fn archive_read(&self, id: &str) -> Option<String> {
        let p = self.archive_path(id);
        if !p.is_file() {
            return None;
        }
        fs::read_to_string(&p).ok()
    }

    /// Tokens (prompt, générés) d'une session archivée : fourche possible depuis le disque tant que le modèle est
    /// disponible. Lit `prompt_tokens` et les `id` des événements `tok` du fichier.
    pub(crate) fn archive_tokens(&self, id: &str) -> Option<(Vec<i32>, Vec<i32>)> {
        let body = self.archive_read(id)?;
        let v = JsonParser::new(&body).parse_val().ok()?;
        let prompt: Vec<i32> = v.get("prompt_tokens")?.as_arr()?.iter().filter_map(|x| x.as_i64()).map(|x| x as i32).collect();
        let gen: Vec<i32> = v
            .get("events")?
            .as_arr()?
            .iter()
            .filter(|e| e.get("ev").and_then(|x| x.as_str()) == Some("tok"))
            .filter_map(|e| e.get("id").and_then(|x| x.as_i64()))
            .map(|x| x as i32)
            .collect();
        Some((prompt, gen))
    }

    /// Supprime le fichier d'archive d'une session.
    pub(crate) fn archive_delete(&self, id: &str) -> bool {
        let p = self.archive_path(id);
        let ok = fs::remove_file(&p).is_ok();
        if ok {
            self.archive_cache.lock().unwrap_or_else(|e| e.into_inner()).remove(&p);
        }
        ok
    }

    /// Nombre de fichiers d'archive.
    fn archive_count(&self) -> usize {
        fs::read_dir(&self.dir)
            .map(|rd| rd.flatten().filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json")).count())
            .unwrap_or(0)
    }

    /// Liste des sessions archivées sur disque (la plus récente en premier), métadonnées lues dans l'en-tête des
    /// fichiers et mises en cache par (taille, date de modification).
    pub(crate) fn archive_list_json(&self) -> String {
        let in_mem: Vec<String> = self.lock().sessions.iter().map(|s| s.id.clone()).collect();
        let mut metas: Vec<ArchiveMeta> = Vec::new();
        if let Ok(rd) = fs::read_dir(&self.dir) {
            let mut cache = self.archive_cache.lock().unwrap_or_else(|e| e.into_inner());
            for e in rd.flatten() {
                let path = e.path();
                if path.extension().and_then(|x| x.to_str()) != Some("json") {
                    continue;
                }
                let Ok(md) = e.metadata() else { continue };
                if !md.is_file() {
                    continue;
                }
                let len = md.len();
                let mtime_ms = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_millis() as u64).unwrap_or(0);
                if let Some(m) = cache.get(&path) {
                    if m.len == len && m.mtime_ms == mtime_ms {
                        metas.push(m.clone());
                        continue;
                    }
                }
                if let Some(m) = read_archive_meta(&path, len, mtime_ms) {
                    cache.insert(path.clone(), m.clone());
                    metas.push(m);
                }
            }
            cache.retain(|p, _| p.is_file());
        }
        metas.sort_by(|a, b| b.started_unix_ms.cmp(&a.started_unix_ms).then(b.mtime_ms.cmp(&a.mtime_ms)));
        let mut out = format!("{{\"dir\":{},\"persist\":{},\"sessions\":[", json_str(&self.dir.display().to_string()), self.persist);
        for (i, m) in metas.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"id\":{},\"model\":{},\"slot\":{},\"started_unix_ms\":{},\"finished\":{},\"n_tokens\":{},\"n_prompt\":{},\"n_events\":{},\"bytes\":{},\"mtime_ms\":{},\"in_memory\":{},\"file\":{}}}",
                json_str(&m.id),
                json_str(&m.model),
                m.slot,
                m.started_unix_ms,
                m.finished,
                m.n_tokens,
                m.n_prompt,
                m.n_events,
                m.len,
                m.mtime_ms,
                in_mem.iter().any(|x| *x == m.id),
                json_str(&m.file)
            ));
        }
        out.push_str("]}");
        out
    }

    pub(crate) fn stats_json(&self) -> String {
        let inner = self.lock();
        let lost: u64 = inner.subs.iter().map(|s| s.lost).sum();
        format!(
            "{{\"mode\":\"{}\",\"sessions\":{},\"live\":{},\"subscribers\":{},\"subscriber_lost\":{},\"total_mib\":{:.2},\"max_sessions\":{},\"max_events\":{},\"max_mib\":{:.0},\"dir\":{},\"persist\":{},\"archive_files\":{},\"events_total\":{},\"sessions_total\":{},\"evicted_total\":{}}}",
            self.mode.name(),
            inner.sessions.len(),
            inner.sessions.iter().filter(|s| !s.finished).count(),
            inner.subs.len(),
            lost,
            inner.total_bytes as f64 / MIB,
            self.max_sessions,
            self.max_events,
            self.max_bytes as f64 / MIB,
            json_str(&self.dir.display().to_string()),
            self.persist,
            self.archive_count(),
            self.events_total.load(Ordering::Relaxed),
            self.sessions_total.load(Ordering::Relaxed),
            self.evicted_total.load(Ordering::Relaxed)
        )
    }
}

/// Écriture atomique (fichier temporaire puis renommage) : un fichier d'archive est complet ou absent.
pub(crate) fn write_file_atomic(path: &Path, body: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, body).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {}", tmp.display(), path.display(), e))
}

/// Premier objet JSON `{…}` qui suit `key` dans `text` (chaînes et échappements respectés).
fn extract_object<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let k = text.find(key)?;
    let rest = &text[k + key.len()..];
    let start = rest.find('{')?;
    let bytes = rest.as_bytes();
    let (mut depth, mut in_str, mut esc) = (0i32, false, false);
    for (i, &b) in bytes.iter().enumerate().skip(start) {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&rest[start..=i]);
                }
            }
            _ => {}
        }
    }
    None
}

/// Métadonnées d'un fichier d'archive (en-tête `"session":{…}` lu dans les 64 premiers Kio).
fn read_archive_meta(path: &Path, len: u64, mtime_ms: u64) -> Option<ArchiveMeta> {
    let mut f = fs::File::open(path).ok()?;
    let mut buf = vec![0u8; (len as usize).min(65536)];
    let mut got = 0usize;
    while got < buf.len() {
        match f.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => break,
        }
    }
    buf.truncate(got);
    let text = String::from_utf8_lossy(&buf);
    let stem = path.file_stem().and_then(|x| x.to_str()).unwrap_or("?").to_string();
    let file = path.file_name().and_then(|x| x.to_str()).unwrap_or("?").to_string();
    let v = extract_object(&text, "\"session\":").and_then(|o| JsonParser::new(o).parse_val().ok()).unwrap_or(JsonVal::Null);
    Some(ArchiveMeta {
        len,
        mtime_ms,
        id: v.get("id").and_then(|x| x.as_str()).unwrap_or(&stem).to_string(),
        model: v.get("model").and_then(|x| x.as_str()).unwrap_or("?").to_string(),
        slot: v.get("slot").and_then(|x| x.as_i64()).unwrap_or(0),
        started_unix_ms: v.get("started_unix_ms").and_then(|x| x.as_f64()).unwrap_or(mtime_ms as f64) as u64,
        finished: v.get("finished").and_then(|x| x.as_bool()).unwrap_or(true),
        n_tokens: v.get("n_tokens").and_then(|x| x.as_i64()).unwrap_or(-1),
        n_prompt: v.get("n_prompt").and_then(|x| x.as_i64()).unwrap_or(-1),
        n_events: v.get("n_events").and_then(|x| x.as_i64()).unwrap_or(-1),
        file,
    })
}

// ----------------------------------------------------------------------------------------------------------
// Sérialisation des événements produits par le moteur
// ----------------------------------------------------------------------------------------------------------

/// Entropie (nats) de la distribution top-K renormalisée à partir des logprobs bruts (même formule que U-Space).
pub(crate) fn topk_entropy(lps: &[f32]) -> f32 {
    if lps.is_empty() {
        return 0.0;
    }
    let mut ps = [0.0f64; TRACE_TOPK_MAX];
    let mut sum = 0.0f64;
    for (i, lp) in lps.iter().take(TRACE_TOPK_MAX).enumerate() {
        let p = (*lp as f64).clamp(-60.0, 0.0).exp();
        ps[i] = p;
        sum += p;
    }
    let inv = 1.0 / (sum + 1e-12);
    let mut h = 0.0f64;
    for p in ps.iter().take(lps.len().min(TRACE_TOPK_MAX)) {
        let q = p * inv;
        h -= q * (q + 1e-12).ln();
    }
    h as f32
}

/// Champs d'un événement `tok` : position, token, logprob, entropies, candidats, projection U-Space, drafts.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tok_fields(
    i: usize,
    t_ms: f64,
    step: u64,
    pos: usize,
    token: i32,
    piece: &str,
    lp: f32,
    h: f32,
    full_h: Option<f32>,
    top: &[(i32, String, f32)],
    z: Option<[f32; 4]>,
    spec_j: usize,
) -> String {
    let mut s = String::with_capacity(160 + top.len() * 40);
    s.push_str(&format!(
        "\"i\":{},\"t\":{:.2},\"step\":{},\"pos\":{},\"id\":{},\"p\":",
        i, fnum(t_ms), step, pos, token
    ));
    json_escape_into(&mut s, piece);
    s.push_str(&format!(",\"lp\":{:.4},\"h\":{:.4},\"hf\":", fnum(lp as f64), fnum(h as f64)));
    match full_h {
        Some(v) => s.push_str(&format!("{:.4}", fnum(v as f64))),
        None => s.push_str("null"),
    }
    s.push_str(",\"top\":[");
    for (k, (id, pc, l)) in top.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        s.push('[');
        s.push_str(&id.to_string());
        s.push(',');
        json_escape_into(&mut s, pc);
        s.push_str(&format!(",{:.4}]", fnum(*l as f64)));
    }
    s.push_str("],\"z\":");
    match z {
        Some(z) => s.push_str(&format!("[{:.4},{:.4},{:.4},{:.4}]", fnum(z[0] as f64), fnum(z[1] as f64), fnum(z[2] as f64), fnum(z[3] as f64))),
        None => s.push_str("null"),
    }
    s.push_str(&format!(",\"j\":{}", spec_j));
    s
}

/// Routage MoE d'un token (lu dans la capture du contexte) : `n_layers` couches, `keep` candidats par couche.
pub(crate) struct ExpertRouting {
    pub(crate) n_layers: usize,
    pub(crate) keep: usize,
    /// ids[l*keep + k] (-1 = vide), p[l*keep + k], h[l] (entropie du routeur), sel[l*keep + k] (ids exacts, -1 sinon)
    pub(crate) ids: Vec<i32>,
    pub(crate) p: Vec<f32>,
    pub(crate) h: Vec<f32>,
    pub(crate) sel: Vec<i32>,
}

/// Champs `xe` / `xp` / `xh` (+ `xs` si sélection exacte) à ajouter à un événement `tok` (`emit` candidats max).
pub(crate) fn experts_fields(r: &ExpertRouting, emit: usize) -> String {
    let k = emit.min(r.keep).max(1);
    let mut s = String::with_capacity(r.n_layers * k * 12 + 64);
    s.push_str(",\"xe\":[");
    for l in 0..r.n_layers {
        if l > 0 {
            s.push(',');
        }
        s.push('[');
        for j in 0..k {
            let id = r.ids[l * r.keep + j];
            if id < 0 {
                break;
            }
            if j > 0 {
                s.push(',');
            }
            s.push_str(&id.to_string());
        }
        s.push(']');
    }
    s.push_str("],\"xp\":[");
    for l in 0..r.n_layers {
        if l > 0 {
            s.push(',');
        }
        s.push('[');
        for j in 0..k {
            if r.ids[l * r.keep + j] < 0 {
                break;
            }
            if j > 0 {
                s.push(',');
            }
            s.push_str(&format!("{:.3}", fnum(r.p[l * r.keep + j] as f64)));
        }
        s.push(']');
    }
    s.push_str("],\"xh\":[");
    for l in 0..r.n_layers {
        if l > 0 {
            s.push(',');
        }
        s.push_str(&format!("{:.2}", fnum(r.h[l] as f64)));
    }
    s.push(']');
    if r.sel.iter().any(|x| *x >= 0) {
        s.push_str(",\"xs\":[");
        for l in 0..r.n_layers {
            if l > 0 {
                s.push(',');
            }
            s.push('[');
            for j in 0..r.keep {
                let id = r.sel[l * r.keep + j];
                if id < 0 {
                    break;
                }
                if j > 0 {
                    s.push(',');
                }
                s.push_str(&id.to_string());
            }
            s.push(']');
        }
        s.push(']');
    }
    s
}

/// État d'un slot dans un événement `step`.
pub(crate) struct SlotState {
    pub(crate) slot: i32,
    pub(crate) sid: Option<String>,
    pub(crate) phase: Option<&'static str>,
    pub(crate) n_past: usize,
    pub(crate) n_prompt: usize,
    pub(crate) n_kv: usize,
    pub(crate) chunk: usize,
}

/// Événement `step` (niveau moteur) : composition du batch, durée du pas, état des slots, mémoire.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_event(
    sids: &[String],
    step: u64,
    ms: f64,
    n_tok: usize,
    n_decode: usize,
    n_draft: usize,
    n_prefill: usize,
    n_ctx: usize,
    slots: &[SlotState],
    footprint_mib: f64,
) -> String {
    let mut s = String::with_capacity(256 + slots.len() * 96);
    s.push_str(&format!(
        "{{\"ev\":\"step\",\"sid\":null,\"sids\":[{}],\"ts\":{},\"step\":{},\"ms\":{:.3},\"n_tok\":{},\"n_decode\":{},\"n_draft\":{},\"n_prefill\":{},\"n_ctx\":{},\"footprint_mib\":{:.1},\"slots\":[",
        sids.iter().map(|x| json_str(x)).collect::<Vec<_>>().join(","),
        unix_ms(),
        step,
        fnum(ms),
        n_tok,
        n_decode,
        n_draft,
        n_prefill,
        n_ctx,
        fnum(footprint_mib)
    ));
    for (k, sl) in slots.iter().enumerate() {
        if k > 0 {
            s.push(',');
        }
        s.push_str(&format!(
            "{{\"slot\":{},\"sid\":{},\"phase\":{},\"n_past\":{},\"n_prompt\":{},\"n_kv\":{},\"chunk\":{}}}",
            sl.slot,
            sl.sid.as_deref().map(json_str).unwrap_or_else(|| "null".to_string()),
            sl.phase.map(json_str).unwrap_or_else(|| "null".to_string()),
            sl.n_past,
            sl.n_prompt,
            sl.n_kv,
            sl.chunk
        ));
    }
    s.push_str("]}");
    s
}

/// Parse `"trace": true | {"id": …, "topk": …, "experts": true | {"keep": K}}` d'une requête ; `None` si absent
/// ou `false`. `"trace_experts": true` au niveau racine équivaut à `"experts": true`.
pub(crate) fn request_trace(req: &JsonVal, mode: TraceMode) -> Option<TraceReq> {
    let experts_of = |v: Option<&JsonVal>| -> Option<usize> {
        match v {
            Some(JsonVal::Bool(true)) => Some(TRACE_TOPK_DEFAULT),
            Some(JsonVal::Num(n)) if *n > 0.0 => Some((*n as i64).clamp(1, 32) as usize),
            Some(o @ JsonVal::Obj(_)) => {
                if let Some(JsonVal::Bool(false)) = o.get("enabled") {
                    return None;
                }
                Some(o.get("keep").and_then(|x| x.as_i64()).map(|x| x.clamp(1, 32) as usize).unwrap_or(TRACE_TOPK_DEFAULT))
            }
            _ => None,
        }
    };
    let root_experts = experts_of(req.get("trace_experts"));
    let mut out = match req.get("trace") {
        Some(JsonVal::Bool(true)) => Some(TraceReq { id: None, topk: TRACE_TOPK_DEFAULT, experts: root_experts }),
        Some(JsonVal::Bool(false)) => return None,
        Some(v @ JsonVal::Obj(_)) => {
            if let Some(JsonVal::Bool(false)) = v.get("enabled") {
                return None;
            }
            let id = v.get("id").and_then(|x| x.as_str()).map(|s| s.to_string());
            let topk = v
                .get("topk")
                .or_else(|| v.get("top_k"))
                .and_then(|x| x.as_i64())
                .map(|x| x.clamp(1, TRACE_TOPK_MAX as i64) as usize)
                .unwrap_or(TRACE_TOPK_DEFAULT);
            let experts = experts_of(v.get("experts")).or(root_experts);
            Some(TraceReq { id, topk, experts })
        }
        Some(JsonVal::Str(s)) => {
            let s = s.trim();
            if s.is_empty() || s == "false" || s == "off" {
                return None;
            }
            Some(TraceReq { id: Some(s.to_string()), topk: TRACE_TOPK_DEFAULT, experts: root_experts })
        }
        _ => None,
    };
    if out.is_none() && (mode == TraceMode::All || root_experts.is_some()) {
        out = Some(TraceReq { id: None, topk: TRACE_TOPK_DEFAULT, experts: root_experts });
    }
    out
}

/// Parse `"trace_fork": {"id": "...", "at": N}` (ou `"trace": {"fork": {...}}`).
pub(crate) fn request_fork(req: &JsonVal) -> Option<(String, usize)> {
    let v = req.get("trace_fork").or_else(|| req.get("trace").and_then(|t| t.get("fork")))?;
    let id = v.get("id").or_else(|| v.get("session")).and_then(|x| x.as_str())?.to_string();
    let at = v.get("at").or_else(|| v.get("step")).and_then(|x| x.as_i64()).unwrap_or(i64::MAX).max(0) as usize;
    Some((id, at))
}
