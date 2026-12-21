#ifdef __APPLE__
#define _DARWIN_C_SOURCE 1
typedef char rs_mincore_vec_t;
#else
#define _GNU_SOURCE 1
typedef unsigned char rs_mincore_vec_t;
#endif
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>

#ifdef __APPLE__
#include <pthread/qos.h>
#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#endif

static void rs_quiet_log_callback(enum ggml_log_level level, const char * text, void * user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

void rs_llama_set_thread_qos(void) {
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

// v7 : contrôle de la résidence Metal (option 1). Les deux variables sont lues une seule fois par
// ggml_metal_device_init (premier accès au registre des backends, dans llama_backend_init) : elles doivent
// donc être posées AVANT. metal_residency : 1 = jeux de résidence MTLResidencySet (défaut llama.cpp : poids
// épinglés pendant l'usage et 180 s après), 0 = GGML_METAL_NO_RESIDENCY (pages de poids évincables).
// residency_keep_alive_s > 0 : durée d'inactivité avant d'arrêter d'épingler (GGML_METAL_RESIDENCY_KEEP_ALIVE_S).
void rs_llama_init_backend(int32_t quiet, int32_t metal_residency, int32_t residency_keep_alive_s) {
    rs_llama_set_thread_qos();
#ifdef __APPLE__
    if (metal_residency == 0) {
        setenv("GGML_METAL_NO_RESIDENCY", "1", 1);
    }
    if (residency_keep_alive_s > 0) {
        char buf[16];
        snprintf(buf, sizeof(buf), "%d", residency_keep_alive_s);
        setenv("GGML_METAL_RESIDENCY_KEEP_ALIVE_S", buf, 1);
    }
#else
    (void)metal_residency;
    (void)residency_keep_alive_s;
#endif
    if (quiet) {
        llama_log_set(rs_quiet_log_callback, NULL);
    }
    llama_backend_init();
}

struct llama_model * rs_llama_load_model(const char * path, int32_t n_gpu_layers) {
    rs_llama_set_thread_qos();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.use_mmap = true;
    mparams.use_mlock = false;
    return llama_model_load_from_file(path, mparams);
}

// ---------------------------------------------------------------------------
// Phase 0 : options de chargement transmises à libllama
//   overrides_spec = "regex=BUFT[,regex2=BUFT2...]" (sémantique de --override-tensor de llama.cpp ;
//   BUFT = nom d'un type de tampon de device, ex. "CPU", "MTL0"). Les motifs ne servent qu'au
//   chargement (llama_model_loader) : ils sont libérés au retour.
// ---------------------------------------------------------------------------
struct llama_model * rs_llama_load_model_ex(
    const char * path,
    int32_t n_gpu_layers,
    int32_t use_mmap,
    int32_t use_mlock,
    int32_t use_direct_io,
    int32_t use_extra_bufts,
    const char * overrides_spec
) {
    rs_llama_set_thread_qos();
    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.use_mmap = use_mmap != 0;
    mparams.use_mlock = use_mlock != 0;
    mparams.use_direct_io = use_direct_io != 0;
    mparams.use_extra_bufts = use_extra_bufts != 0;

    struct llama_model_tensor_buft_override * ov = NULL;
    char * spec = NULL;
    if (overrides_spec && overrides_spec[0]) {
        spec = strdup(overrides_spec);
        size_t n_items = 1;
        for (const char * p = overrides_spec; *p; ++p) {
            if (*p == ',') n_items++;
        }
        ov = (struct llama_model_tensor_buft_override *)calloc(n_items + 1, sizeof(*ov));
        size_t k = 0;
        char * save = NULL;
        for (char * tok = strtok_r(spec, ",", &save); tok && ov; tok = strtok_r(NULL, ",", &save)) {
            char * eq = strrchr(tok, '=');
            if (!eq || eq == tok) {
                fprintf(stderr, "[llamaserver.rust] --override-tensor: entrée invalide '%s' (attendu regex=BUFT)\n", tok);
                continue;
            }
            *eq = 0;
            const char * bname = eq + 1;
            ggml_backend_buffer_type_t buft = NULL;
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(i));
                if (b && strcmp(ggml_backend_buft_name(b), bname) == 0) {
                    buft = b;
                    break;
                }
            }
            if (!buft) {
                fprintf(stderr, "[llamaserver.rust] --override-tensor: type de tampon inconnu '%s'. Disponibles :", bname);
                for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                    ggml_backend_buffer_type_t b = ggml_backend_dev_buffer_type(ggml_backend_dev_get(i));
                    if (b) fprintf(stderr, " %s", ggml_backend_buft_name(b));
                }
                fprintf(stderr, "\n");
                continue;
            }
            ov[k].pattern = tok;
            ov[k].buft = buft;
            k++;
        }
        if (ov && k > 0) {
            ov[k].pattern = NULL;
            ov[k].buft = NULL;
            mparams.tensor_buft_overrides = ov;
        }
    }
    struct llama_model * model = llama_model_load_from_file(path, mparams);
    free(ov);
    free(spec);
    return model;
}

int32_t rs_llama_model_n_swa(const struct llama_model * model) {
    return model ? llama_model_n_swa(model) : 0;
}

// Télémétrie processus (proc_pid_rusage RUSAGE_INFO_V4) : page-ins, empreinte physique, pic, résident, wired.
typedef struct {
    uint64_t pageins;
    uint64_t phys_footprint;
    uint64_t lifetime_max_phys_footprint;
    uint64_t resident_size;
    uint64_t wired_size;
    uint64_t diskio_bytesread;
} rs_proc_stats_t;

int32_t rs_proc_stats(rs_proc_stats_t * out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));
#ifdef __APPLE__
    struct rusage_info_v4 ri;
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *)&ri) != 0) {
        return -1;
    }
    out->pageins = ri.ri_pageins;
    out->phys_footprint = ri.ri_phys_footprint;
    out->lifetime_max_phys_footprint = ri.ri_lifetime_max_phys_footprint;
    out->resident_size = ri.ri_resident_size;
    out->wired_size = ri.ri_wired_size;
    out->diskio_bytesread = ri.ri_diskio_bytesread;
    return 0;
#elif defined(__linux__)
    FILE * f = fopen("/proc/self/statm", "r");
    if (f) {
        unsigned long size_p = 0, rss_p = 0;
        if (fscanf(f, "%lu %lu", &size_p, &rss_p) == 2) {
            long ps = sysconf(_SC_PAGESIZE);
            uint64_t rss = (uint64_t)rss_p * (uint64_t)(ps > 0 ? ps : 4096);
            out->resident_size = rss;
            out->phys_footprint = rss;
        }
        fclose(f);
    }
    FILE * st = fopen("/proc/self/status", "r");
    if (st) {
        char line[256];
        while (fgets(line, sizeof(line), st)) {
            unsigned long kb = 0;
            if (sscanf(line, "VmHWM: %lu kB", &kb) == 1) {
                out->lifetime_max_phys_footprint = (uint64_t)kb * 1024ull;
                break;
            }
        }
        fclose(st);
    }
    if (out->lifetime_max_phys_footprint < out->phys_footprint) {
        out->lifetime_max_phys_footprint = out->phys_footprint;
    }
    return 0;
#else
    return -1;
#endif
}

uint64_t rs_hw_memsize(void) {
#ifdef __APPLE__
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, NULL, 0) == 0) {
        return mem;
    }
#elif defined(__linux__)
    // Respect container cgroup v2 memory limit (e.g. Cloud Run 32 GiB) when present
    FILE * cg = fopen("/sys/fs/cgroup/memory.max", "r");
    if (cg) {
        char buf[64] = {0};
        if (fgets(buf, sizeof(buf), cg)) {
            char * end = NULL;
            unsigned long long lim = strtoull(buf, &end, 10);
            if (end != buf && lim > 0 && lim < (1ull << 50)) {
                fclose(cg);
                return (uint64_t)lim;
            }
        }
        fclose(cg);
    }
    long pages = sysconf(_SC_PHYS_PAGES);
    long ps = sysconf(_SC_PAGESIZE);
    if (pages > 0 && ps > 0) {
        return (uint64_t)pages * (uint64_t)ps;
    }
#endif
    return 0;
}

// Mémoire du device GPU (Metal : total = recommendedMaxWorkingSetSize).
int32_t rs_gpu_memory(uint64_t * free_bytes, uint64_t * total_bytes) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(dev, &f, &t);
            if (free_bytes) *free_bytes = (uint64_t)f;
            if (total_bytes) *total_bytes = (uint64_t)t;
            return 0;
        }
    }
    return -1;
}

// Projection lecture seule d'un fichier (MAP_SHARED : mêmes pages physiques que le mmap de libllama).
void * rs_map_file_ro(const char * path, uint64_t * out_size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return NULL;
    }
    void * base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) return NULL;
    if (out_size) *out_size = (uint64_t)st.st_size;
    return base;
}

static uint64_t rs_page_size(void) {
    long ps = sysconf(_SC_PAGESIZE);
    return ps > 0 ? (uint64_t)ps : 16384u;
}

// mlock d'une plage [off, off+len) alignée sur les pages. Retourne 0 ou errno.
int32_t rs_mlock_range(void * base, uint64_t file_size, uint64_t off, uint64_t len) {
    if (!base || len == 0 || off >= file_size) return EINVAL;
    const uint64_t ps = rs_page_size();
    uint64_t start = off & ~(ps - 1);
    uint64_t end = off + len;
    if (end > file_size) end = file_size;
    end = (end + ps - 1) & ~(ps - 1);
    if (mlock((char *)base + start, (size_t)(end - start)) != 0) {
        return errno ? errno : -1;
    }
    return 0;
}

int32_t rs_madvise_willneed(void * base, uint64_t file_size, uint64_t off, uint64_t len) {
    if (!base || len == 0 || off >= file_size) return EINVAL;
    const uint64_t ps = rs_page_size();
    uint64_t start = off & ~(ps - 1);
    uint64_t end = off + len;
    if (end > file_size) end = file_size;
    end = (end + ps - 1) & ~(ps - 1);
    return madvise((char *)base + start, (size_t)(end - start), MADV_WILLNEED) == 0 ? 0 : errno;
}

void rs_unmap_file(void * base, uint64_t size, int32_t unlock) {
    if (!base || size == 0) return;
    if (unlock) {
        munlock(base, (size_t)size);
    }
    munmap(base, (size_t)size);
}

// Résidence d'un fichier dans le cache de pages unifié (mincore sur une projection temporaire).
// sample_stride > 0 : n'interroge que des fenêtres de sample_window octets tous les sample_stride octets
// (un mincore complet d'un GGUF de 16 GiB coûte ~0.2 s, ce qui pèse sur le chemin de chargement).
int32_t rs_file_resident_pages(const char * path, uint64_t * out_resident, uint64_t * out_total) {
    uint64_t size = 0;
    void * base = rs_map_file_ro(path, &size);
    if (!base) return -1;
    const uint64_t ps = rs_page_size();
    const uint64_t sample_window = 1ull << 20;
    const uint64_t sample_stride = size > (1ull << 30) ? (64ull << 20) : 0;
    const uint64_t vec_pages = sample_stride ? (sample_window + ps - 1) / ps : (size + ps - 1) / ps;
    rs_mincore_vec_t * vec = (rs_mincore_vec_t *)malloc((size_t)vec_pages);
    if (!vec) {
        munmap(base, (size_t)size);
        return -1;
    }
    int32_t rc = 0;
    uint64_t res = 0, total = 0;
    const uint64_t step = sample_stride ? sample_stride : size;
    for (uint64_t off = 0; off < size; off += step) {
        uint64_t len = sample_stride ? sample_window : size;
        if (off + len > size) len = size - off;
        const uint64_t n_pages = (len + ps - 1) / ps;
        if (mincore((char *)base + off, (size_t)len, vec) != 0) {
            rc = -1;
            break;
        }
        for (uint64_t i = 0; i < n_pages; ++i) {
            if (vec[i] & 1) res++;
        }
        total += n_pages;
    }
    if (rc == 0) {
        if (out_resident) *out_resident = res;
        if (out_total) *out_total = total;
    }
    free(vec);
    munmap(base, (size_t)size);
    return rc;
}

// v9 : carte de résidence complète d'un fichier : out[i] = 1 si la page i est dans le cache unifié (mincore sur une
// projection temporaire, un octet par page). Retourne le nombre de pages du fichier (ou -1), *out_page_size = taille
// de page ; si `cap` est insuffisant, seules les `cap` premières pages sont écrites (le total reste renvoyé).
int64_t rs_file_resident_map(const char * path, uint8_t * out, int64_t cap, uint64_t * out_page_size) {
    uint64_t size = 0;
    void * base = rs_map_file_ro(path, &size);
    if (!base) return -1;
    const uint64_t ps = rs_page_size();
    const uint64_t n_pages = (size + ps - 1) / ps;
    if (out_page_size) *out_page_size = ps;
    rs_mincore_vec_t * vec = (rs_mincore_vec_t *)malloc((size_t)(n_pages ? n_pages : 1));
    if (!vec) {
        munmap(base, (size_t)size);
        return -1;
    }
    int64_t rc = (int64_t)n_pages;
    if (size > 0 && mincore(base, (size_t)size, vec) != 0) {
        rc = -1;
    } else {
        const uint64_t n = (uint64_t)cap < n_pages ? (uint64_t)cap : n_pages;
        for (uint64_t i = 0; i < n; ++i) out[i] = (uint8_t)(vec[i] & 1);
    }
    free(vec);
    munmap(base, (size_t)size);
    return rc;
}

void rs_llama_free_model(struct llama_model * model) {
    if (model) {
        llama_model_free(model);
    }
}

// ============================================================================
// v9 : capture du routage MoE (callback d'évaluation du scheduler ggml)
// ============================================================================
//
// Le scheduler appelle `cb(t, ask=true)` pour chaque nœud du graphe ; répondre true force le calcul jusqu'à ce
// nœud, une synchronisation du backend et un second appel `cb(t, ask=false)` pendant lequel les données sont
// lisibles. On n'observe que `ffn_moe_probs-<il>` (distribution softmax/sigmoïde du routeur sur tous les
// experts, [n_expert, n_tokens]) et, en mode exact, `ffn_moe_topk-<il>` (ids sélectionnés, [n_used, n_tokens]).
// Par token et par couche : les `keep` meilleurs experts (id, probabilité) et l'entropie du routeur. Les indices
// de tokens sont ceux du batch complet (les micro-batches successifs sont recollés : la couche MoE la plus
// basse réapparaît au début de chaque micro-batch). Capture désactivée : un test d'entier par nœud.

#define RS_MOE_MAX_CTX 16
#define RS_MOE_KEEP_MAX 32
// v10 : capture du flux résiduel (`l_out-<il>`) : au plus RS_ACT_MAX_LAYERS couches et RS_ACT_WANT_MAX tokens
// voulus par llama_decode (indices du batch complet) — mémoire bornée à 8 × 64 × n_embd floats.
#define RS_ACT_MAX_LAYERS 8
#define RS_ACT_WANT_MAX 64

typedef struct {
    struct llama_context * ctx;
    int in_use;
    int enabled;
    int mode;           // 1 = probs seules (sélection = top-k des probs), 2 = probs + ids exacts (ffn_moe_topk)
    int n_layer;
    int n_tok_cap;
    int n_expert;       // appris (ne[0] de ffn_moe_probs)
    int n_used;         // appris (ne[0] de ffn_moe_topk) en mode 2, 0 sinon
    int keep;
    int tok_base, cur_n, last_il;
    uint32_t gen;
    uint8_t * is_moe;   // [n_layer]
    int32_t * ids;      // [n_layer][n_tok_cap][keep]
    float   * p;        // [n_layer][n_tok_cap][keep]
    float   * hr;       // [n_layer][n_tok_cap]
    int32_t * sel;      // [n_layer][n_tok_cap][keep] (mode 2)
    uint32_t * stamp;   // [n_layer][n_tok_cap] = gen quand écrit
    float * tmp;
    size_t tmp_cap;
    // --- v10 : activations du flux résiduel (sorties de couche `l_out-<il>`, après vecteur de contrôle) ---
    int act_enabled;
    int act_n_layers;
    int32_t act_layers[RS_ACT_MAX_LAYERS];
    int act_n_embd;
    int act_n_want;
    int32_t act_want[RS_ACT_WANT_MAX];     // indices (batch complet) des tokens à conserver
    float * act_buf;                       // [RS_ACT_MAX_LAYERS][RS_ACT_WANT_MAX][n_embd]
    uint32_t * act_stamp;                  // [RS_ACT_MAX_LAYERS][RS_ACT_WANT_MAX] = act_gen quand écrit
    uint32_t act_gen;
    int act_tok_base, act_cur_n, act_last_il;
} rs_moe_cap_t;

static rs_moe_cap_t rs_moe_caps[RS_MOE_MAX_CTX];
static pthread_mutex_t rs_moe_mu = PTHREAD_MUTEX_INITIALIZER;

static rs_moe_cap_t * rs_moe_find_nolock(struct llama_context * ctx) {
    for (int i = 0; i < RS_MOE_MAX_CTX; ++i) {
        if (rs_moe_caps[i].in_use && rs_moe_caps[i].ctx == ctx) return &rs_moe_caps[i];
    }
    return NULL;
}

// Le registre n'est modifié qu'à la création / libération d'un contexte ; les accès du thread moteur
// (set / begin / token) prennent le verrou le temps de résoudre le slot (non contendu).
static rs_moe_cap_t * rs_moe_find(struct llama_context * ctx) {
    pthread_mutex_lock(&rs_moe_mu);
    rs_moe_cap_t * c = rs_moe_find_nolock(ctx);
    pthread_mutex_unlock(&rs_moe_mu);
    return c;
}

static int rs_moe_alloc(rs_moe_cap_t * c) {
    if (c->ids) return 0;
    size_t cells = (size_t) c->n_layer * (size_t) c->n_tok_cap;
    c->is_moe = (uint8_t *) calloc((size_t) c->n_layer, 1);
    c->ids = (int32_t *) malloc(cells * c->keep * sizeof(int32_t));
    c->p = (float *) malloc(cells * c->keep * sizeof(float));
    c->sel = (int32_t *) malloc(cells * c->keep * sizeof(int32_t));
    c->hr = (float *) calloc(cells, sizeof(float));
    c->stamp = (uint32_t *) calloc(cells, sizeof(uint32_t));
    if (!c->is_moe || !c->ids || !c->p || !c->sel || !c->hr || !c->stamp) {
        free(c->is_moe); free(c->ids); free(c->p); free(c->sel); free(c->hr); free(c->stamp);
        c->is_moe = NULL; c->ids = NULL; c->p = NULL; c->sel = NULL; c->hr = NULL; c->stamp = NULL;
        return -1;
    }
    return 0;
}

static void rs_moe_release(rs_moe_cap_t * c) {
    free(c->is_moe); free(c->ids); free(c->p); free(c->sel); free(c->hr); free(c->stamp); free(c->tmp);
    free(c->act_buf); free(c->act_stamp);
    memset(c, 0, sizeof(*c));
}

// v10 : indice (0..act_n_layers) d'une couche dans la sélection de capture d'activations, -1 sinon.
static int rs_act_layer_slot(const rs_moe_cap_t * c, int il) {
    for (int i = 0; i < c->act_n_layers; ++i) {
        if (c->act_layers[i] == il) return i;
    }
    return -1;
}

// v10 : capture du flux résiduel `l_out-<il>` ([n_embd, n_tokens] F32) pour les tokens voulus du batch.
// Les micro-batches sont recollés comme pour le routage MoE (une couche capturée d'indice <= la précédente
// ouvre un nouveau micro-batch). Retourne true (le nœud a été traité).
static bool rs_act_capture(rs_moe_cap_t * c, struct ggml_tensor * t, int il, int li) {
    if (t->type != GGML_TYPE_F32 || t->ne[1] <= 0 || (int) t->ne[0] != c->act_n_embd) return true;
    const int ntok = (int) t->ne[1];
    if (il <= c->act_last_il) {
        c->act_tok_base += c->act_cur_n;
    }
    c->act_last_il = il;
    c->act_cur_n = ntok;
    const size_t row_bytes = (size_t) c->act_n_embd * sizeof(float);
    for (int k = 0; k < c->act_n_want; ++k) {
        const int gt = c->act_want[k];
        const int tok = gt - c->act_tok_base;
        if (tok < 0 || tok >= ntok) continue;
        float * dst = c->act_buf + ((size_t) li * RS_ACT_WANT_MAX + (size_t) k) * (size_t) c->act_n_embd;
        // lecture directe de la ligne voulue (nb[1] = foulée d'un token)
        ggml_backend_tensor_get(t, dst, (size_t) tok * t->nb[1], row_bytes);
        c->act_stamp[(size_t) li * RS_ACT_WANT_MAX + (size_t) k] = c->act_gen;
    }
    return true;
}

static bool rs_moe_cb(struct ggml_tensor * t, bool ask, void * ud) {
    rs_moe_cap_t * c = (rs_moe_cap_t *) ud;
    if (!c) return false;
    const int moe_on = c->enabled && c->ids;
    const int act_on = c->act_enabled && c->act_buf && c->act_n_want > 0;
    if (!moe_on && !act_on) return false;
    const char * n = t->name;
    int kind = 0;
    const char * suffix = NULL;
    if (moe_on && strncmp(n, "ffn_moe_probs-", 14) == 0) {
        kind = 1;
        suffix = n + 14;
    } else if (moe_on && c->mode >= 2 && strncmp(n, "ffn_moe_topk-", 13) == 0) {
        kind = 2;
        suffix = n + 13;
    } else if (act_on && strncmp(n, "l_out-", 6) == 0) {
        kind = 3;
        suffix = n + 6;
    }
    if (!kind) return false;
    // nom exact `<prefixe>-<il>` : les vues dérivées (« ffn_moe_probs-3 (reshaped) ») ne sont pas des captures
    char * end = NULL;
    long il_l = strtol(suffix, &end, 10);
    if (end == suffix || *end != '\0') return false;
    int il = (int) il_l;
    if (kind == 3) {
        const int li = rs_act_layer_slot(c, il);
        if (li < 0) return false;
        if (ask) return true;
        return rs_act_capture(c, t, il, li);
    }
    if (ask) return true;
    if (il < 0 || il >= c->n_layer) return true;
    size_t nbytes = ggml_nbytes(t);
    if (nbytes > c->tmp_cap) {
        float * nt = (float *) realloc(c->tmp, nbytes + 64);
        if (!nt) return true;
        c->tmp = nt;
        c->tmp_cap = nbytes + 64;
    }
    ggml_backend_tensor_get(t, c->tmp, 0, nbytes);
    const int keep = c->keep;
    if (kind == 1) {
        if (t->type != GGML_TYPE_F32 || t->ne[1] <= 0) return true;
        const int ne = (int) t->ne[0];
        const int ntok = (int) t->ne[1];
        if (il <= c->last_il) {
            c->tok_base += c->cur_n; // nouveau micro-batch
        }
        c->last_il = il;
        c->cur_n = ntok;
        c->n_expert = ne;
        c->is_moe[il] = 1;
        const int k = keep < ne ? keep : ne;
        for (int tok = 0; tok < ntok; ++tok) {
            const int gt = c->tok_base + tok;
            if (gt >= c->n_tok_cap) break;
            const float * row = (const float *) ((const char *) c->tmp + (size_t) tok * t->nb[1]);
            const size_t cell = (size_t) il * c->n_tok_cap + gt;
            int32_t * oid = c->ids + cell * keep;
            float * op = c->p + cell * keep;
            for (int j = 0; j < keep; ++j) { oid[j] = -1; op[j] = -1.0f; }
            double h = 0.0;
            for (int e = 0; e < ne; ++e) {
                const float v = row[e];
                if (v > 1e-12f) h -= (double) v * log((double) v);
                if (v > op[k - 1]) {
                    int pos = k - 1;
                    while (pos > 0 && v > op[pos - 1]) {
                        op[pos] = op[pos - 1];
                        oid[pos] = oid[pos - 1];
                        pos--;
                    }
                    op[pos] = v;
                    oid[pos] = e;
                }
            }
            c->hr[cell] = (float) h;
            c->stamp[cell] = c->gen;
            if (c->mode < 2) {
                for (int j = 0; j < keep; ++j) c->sel[cell * keep + j] = -1;
            }
        }
    } else {
        if (t->type != GGML_TYPE_I32 || t->ne[1] <= 0) return true;
        const int nu = (int) t->ne[0];
        const int ntok = (int) t->ne[1];
        c->n_used = nu;
        const int k = nu < keep ? nu : keep;
        for (int tok = 0; tok < ntok; ++tok) {
            const int gt = c->tok_base + tok;
            if (gt >= c->n_tok_cap) break;
            const size_t cell = (size_t) il * c->n_tok_cap + gt;
            int32_t * os = c->sel + cell * keep;
            for (int j = 0; j < keep; ++j) os[j] = -1;
            for (int j = 0; j < k; ++j) {
                os[j] = *(const int32_t *) ((const char *) c->tmp + (size_t) tok * t->nb[1] + (size_t) j * t->nb[0]);
            }
        }
    }
    return true;
}

/// Configure la capture d'un contexte créé avec `moe_capture != 0` : mode (1 probs, 2 probs + ids exacts) et
/// nombre de candidats conservés par couche (<= RS_MOE_KEEP_MAX). Retourne 0, -1 si le contexte n'a pas de capture.
int32_t rs_llama_moe_configure(struct llama_context * ctx, int32_t mode, int32_t keep) {
    pthread_mutex_lock(&rs_moe_mu);
    rs_moe_cap_t * c = rs_moe_find_nolock(ctx);
    int32_t rc = -1;
    if (c) {
        if (keep < 1) keep = 1;
        if (keep > RS_MOE_KEEP_MAX) keep = RS_MOE_KEEP_MAX;
        if (c->ids && keep != c->keep) {
            // réallocation (changement de K) : on repart de zéro
            int n_layer = c->n_layer, n_tok_cap = c->n_tok_cap;
            struct llama_context * cc = c->ctx;
            free(c->is_moe); free(c->ids); free(c->p); free(c->sel); free(c->hr); free(c->stamp);
            c->is_moe = NULL; c->ids = NULL; c->p = NULL; c->sel = NULL; c->hr = NULL; c->stamp = NULL;
            c->n_layer = n_layer; c->n_tok_cap = n_tok_cap; c->ctx = cc;
        }
        c->keep = keep;
        c->mode = mode >= 2 ? 2 : 1;
        rc = rs_moe_alloc(c);
    }
    pthread_mutex_unlock(&rs_moe_mu);
    return rc;
}

/// Active/désactive la capture pour les prochains llama_decode (appelé par le thread moteur).
int32_t rs_llama_moe_set(struct llama_context * ctx, int32_t enabled) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->ids) return -1;
    c->enabled = enabled ? 1 : 0;
    return 0;
}

/// Début d'un llama_decode : réinitialise le recollement des micro-batches et invalide les cellules.
void rs_llama_moe_begin(struct llama_context * ctx) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c) return;
    c->tok_base = 0;
    c->cur_n = 0;
    c->last_il = -1;
    c->gen++;
}

/// Métadonnées apprises : couches MoE (indices croissants dans `layers`, capacité `layers_cap`), n_expert,
/// n_used (0 si mode 1), keep. Retourne le nombre de couches MoE connues (0 avant la première capture).
int32_t rs_llama_moe_info(struct llama_context * ctx, int32_t * layers, int32_t layers_cap, int32_t * n_expert, int32_t * n_used, int32_t * keep) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->ids) return 0;
    int32_t n = 0;
    for (int il = 0; il < c->n_layer; ++il) {
        if (c->is_moe[il]) {
            if (layers && n < layers_cap) layers[n] = il;
            n++;
        }
    }
    if (n_expert) *n_expert = c->n_expert;
    if (n_used) *n_used = c->n_used;
    if (keep) *keep = c->keep;
    return n;
}

/// Routage du token `tok_idx` (indice dans le batch du dernier llama_decode) : pour chaque couche MoE (ordre
/// croissant), `keep` ids + probabilités, l'entropie du routeur et les ids exacts (mode 2, -1 sinon).
/// `out_*` doivent contenir layers_cap × keep éléments (`out_h` : layers_cap). Retourne le nombre de couches
/// écrites, 0 si aucune donnée valide pour ce token.
int32_t rs_llama_moe_token(struct llama_context * ctx, int32_t tok_idx, int32_t layers_cap, int32_t * out_ids, float * out_p, float * out_h, int32_t * out_sel) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->ids || tok_idx < 0 || tok_idx >= c->n_tok_cap) return 0;
    const int keep = c->keep;
    int32_t n = 0;
    for (int il = 0; il < c->n_layer && n < layers_cap; ++il) {
        if (!c->is_moe[il]) continue;
        const size_t cell = (size_t) il * c->n_tok_cap + tok_idx;
        if (c->stamp[cell] != c->gen) continue;
        memcpy(out_ids + (size_t) n * keep, c->ids + cell * keep, keep * sizeof(int32_t));
        memcpy(out_p + (size_t) n * keep, c->p + cell * keep, keep * sizeof(float));
        memcpy(out_sel + (size_t) n * keep, c->sel + cell * keep, keep * sizeof(int32_t));
        out_h[n] = c->hr[cell];
        n++;
    }
    return n;
}

// ============================================================================
// v10 : activations du flux résiduel (`l_out-<il>`) — configuration et lecture par token
// ============================================================================

/// Configure les couches capturées (0 <= il < n_layer - 1 : la dernière couche ne contient que les lignes de
/// sortie et ne s'indexe plus par token). Retourne 0, -1 si le contexte n'a pas de capture, -2 si une couche
/// est hors bornes ou si n > RS_ACT_MAX_LAYERS, -3 allocation impossible.
int32_t rs_llama_act_configure(struct llama_context * ctx, const int32_t * layers, int32_t n) {
    pthread_mutex_lock(&rs_moe_mu);
    rs_moe_cap_t * c = rs_moe_find_nolock(ctx);
    int32_t rc = -1;
    if (c) {
        rc = 0;
        if (n < 0 || n > RS_ACT_MAX_LAYERS) rc = -2;
        for (int i = 0; rc == 0 && i < n; ++i) {
            if (layers[i] < 0 || layers[i] >= c->n_layer - 1) rc = -2;
        }
        if (rc == 0 && !c->act_buf) {
            size_t cells = (size_t) RS_ACT_MAX_LAYERS * (size_t) RS_ACT_WANT_MAX;
            c->act_buf = (float *) calloc(cells * (size_t) c->act_n_embd, sizeof(float));
            c->act_stamp = (uint32_t *) calloc(cells, sizeof(uint32_t));
            if (!c->act_buf || !c->act_stamp) {
                free(c->act_buf); free(c->act_stamp);
                c->act_buf = NULL; c->act_stamp = NULL;
                rc = -3;
            }
        }
        if (rc == 0) {
            c->act_n_layers = n;
            for (int i = 0; i < n; ++i) c->act_layers[i] = layers[i];
            c->act_last_il = -1;
        }
    }
    pthread_mutex_unlock(&rs_moe_mu);
    return rc;
}

/// Active/désactive la capture d'activations pour les prochains llama_decode (thread moteur).
int32_t rs_llama_act_set(struct llama_context * ctx, int32_t enabled) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->act_buf) return -1;
    c->act_enabled = enabled ? 1 : 0;
    return 0;
}

/// Début d'un llama_decode : tokens voulus (indices du batch complet, <= RS_ACT_WANT_MAX), recollement remis
/// à zéro, cellules précédentes invalidées. Retourne le nombre de tokens retenus.
int32_t rs_llama_act_begin(struct llama_context * ctx, const int32_t * want, int32_t n_want) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->act_buf) return 0;
    if (n_want < 0) n_want = 0;
    if (n_want > RS_ACT_WANT_MAX) n_want = RS_ACT_WANT_MAX;
    c->act_n_want = n_want;
    for (int i = 0; i < n_want; ++i) c->act_want[i] = want[i];
    c->act_tok_base = 0;
    c->act_cur_n = 0;
    c->act_last_il = -1;
    c->act_gen++;
    return n_want;
}

/// Activation du token `tok_idx` (indice dans le batch du dernier llama_decode) à la couche `layer` :
/// copie n_embd floats dans `out` (cap >= n_embd). Retourne n_embd, 0 si aucune donnée valide.
int32_t rs_llama_act_get(struct llama_context * ctx, int32_t layer, int32_t tok_idx, float * out, int32_t cap) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    if (!c || !c->act_buf || cap < c->act_n_embd) return 0;
    const int li = rs_act_layer_slot(c, layer);
    if (li < 0) return 0;
    for (int k = 0; k < c->act_n_want; ++k) {
        if (c->act_want[k] != tok_idx) continue;
        const size_t cell = (size_t) li * RS_ACT_WANT_MAX + (size_t) k;
        if (c->act_stamp[cell] != c->act_gen) return 0;
        memcpy(out, c->act_buf + cell * (size_t) c->act_n_embd, (size_t) c->act_n_embd * sizeof(float));
        return c->act_n_embd;
    }
    return 0;
}

/// Dimension du flux résiduel capturé (0 si le contexte n'a pas de capture).
int32_t rs_llama_act_n_embd(struct llama_context * ctx) {
    rs_moe_cap_t * c = rs_moe_find(ctx);
    return c ? c->act_n_embd : 0;
}

// ============================================================================
// v10 : adaptateurs LoRA, vecteurs de contrôle, dimensions du modèle, logits bruts
// ============================================================================

/// Charge un adaptateur LoRA GGUF pour `model` (valide tant que le modèle vit). NULL en cas d'échec.
void * rs_llama_lora_load(struct llama_model * model, const char * path) {
    return (void *) llama_adapter_lora_init(model, path);
}

void rs_llama_lora_free(void * adapter) {
    if (adapter) llama_adapter_lora_free((struct llama_adapter_lora *) adapter);
}

/// Applique l'ensemble d'adaptateurs (n = 0 : aucun) au contexte ; llama.cpp ne reconstruit le graphe que si
/// l'ensemble change. Retourne 0 en cas de succès.
int32_t rs_llama_set_loras(struct llama_context * ctx, void ** adapters, float * scales, int32_t n) {
    return llama_set_adapters_lora(ctx, (struct llama_adapter_lora **) adapters, (size_t) (n < 0 ? 0 : n), scales);
}

int32_t rs_llama_lora_meta_count(void * adapter) {
    return adapter ? llama_adapter_meta_count((const struct llama_adapter_lora *) adapter) : 0;
}

int32_t rs_llama_lora_meta_key(void * adapter, int32_t i, char * buf, int32_t cap) {
    if (!adapter || cap <= 0) return -1;
    return llama_adapter_meta_key_by_index((const struct llama_adapter_lora *) adapter, i, buf, (size_t) cap);
}

int32_t rs_llama_lora_meta_val(void * adapter, int32_t i, char * buf, int32_t cap) {
    if (!adapter || cap <= 0) return -1;
    return llama_adapter_meta_val_str_by_index((const struct llama_adapter_lora *) adapter, i, buf, (size_t) cap);
}

/// Vecteur de contrôle : `data` = n_embd × n_layer floats (couche 1 en tête, cf. llama.h), NULL pour retirer.
int32_t rs_llama_set_cvec(struct llama_context * ctx, const float * data, int64_t len, int32_t n_embd, int32_t il_start, int32_t il_end) {
    return llama_set_adapter_cvec(ctx, data, (size_t) (len < 0 ? 0 : len), n_embd, il_start, il_end);
}

int32_t rs_llama_model_n_embd(const struct llama_model * model) {
    return llama_model_n_embd(model);
}

int32_t rs_llama_model_n_layer(const struct llama_model * model) {
    return llama_model_n_layer(model);
}

/// Copie les logits bruts (vocabulaire complet) de la sortie `idx` du dernier llama_decode. Retourne n_vocab,
/// 0 si indisponibles ou si `cap` est insuffisant.
int32_t rs_llama_get_logits(struct llama_context * ctx, const struct llama_model * model, int32_t idx, float * out, int32_t cap) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    if (n_vocab <= 0 || cap < n_vocab) return 0;
    const float * logits = llama_get_logits_ith(ctx, idx);
    if (!logits) return 0;
    memcpy(out, logits, (size_t) n_vocab * sizeof(float));
    return n_vocab;
}

struct llama_context * rs_llama_create_context(
    struct llama_model * model,
    uint32_t n_ctx,
    uint32_t n_batch,
    uint32_t n_ubatch,
    uint32_t n_seq_max,
    int32_t n_threads,
    int32_t n_threads_batch,
    int32_t flash_attn,
    int32_t kv_q8,
    int32_t swa_full,
    uint32_t n_outputs_max,
    int32_t moe_capture
) {
    rs_llama_set_thread_qos();
    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_ubatch;
    cparams.n_seq_max = n_seq_max;
    // Sorties (logits) par llama_decode : 1 par séquence sans décodage spéculatif, 1 + draft_max par séquence
    // avec (même règle que server_n_outputs_max de llama-server). llama.cpp interrompt le processus
    // (GGML_ASSERT dans output_reserve) si un batch en demande davantage : le moteur Rust borne donc ses drafts.
    uint32_t n_out = n_outputs_max > n_seq_max ? n_outputs_max : n_seq_max;
    if (n_out < 1) n_out = 1;
    if (n_out > n_batch) n_out = n_batch;
    cparams.n_outputs_max = n_out;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads_batch;
    cparams.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.type_k = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cparams.type_v = kv_q8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cparams.swa_full = (swa_full != 0);
    cparams.kv_unified = true;
    cparams.offload_kqv = true;
    cparams.no_perf = false;
    // v9 : capture du routage MoE (cb_eval posé à la création ; inactif tant que rs_llama_moe_set(ctx, 1) n'est pas appelé)
    // v10 : `moe_capture` est un masque : bit 1 = routage MoE, bit 2 = activations du flux résiduel. Le même
    // callback sert aux deux ; sans demande active, il coûte un test d'entier par nœud.
    rs_moe_cap_t * cap = NULL;
    if (moe_capture) {
        pthread_mutex_lock(&rs_moe_mu);
        for (int i = 0; i < RS_MOE_MAX_CTX; ++i) {
            if (!rs_moe_caps[i].in_use) {
                cap = &rs_moe_caps[i];
                memset(cap, 0, sizeof(*cap));
                cap->in_use = 1;
                cap->n_layer = llama_model_n_layer(model);
                cap->n_tok_cap = (int) n_batch;
                cap->keep = 8;
                cap->mode = 1;
                cap->last_il = -1;
                cap->act_n_embd = llama_model_n_embd(model);
                cap->act_last_il = -1;
                break;
            }
        }
        pthread_mutex_unlock(&rs_moe_mu);
        if (cap) {
            cparams.cb_eval = rs_moe_cb;
            cparams.cb_eval_user_data = cap;
        }
    }
    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (cap) {
        pthread_mutex_lock(&rs_moe_mu);
        if (ctx) {
            cap->ctx = ctx;
        } else {
            rs_moe_release(cap);
        }
        pthread_mutex_unlock(&rs_moe_mu);
    }
    return ctx;
}

// Capacité de retrait partiel du KV (miroir de common_context_can_seq_rm de llama.cpp) :
// 0 = aucune, 1 = partiel (positions [p, fin) retirables : décodage spéculatif possible),
// 2 = complet seulement (modèles récurrents / hybrides), 3 = partiel borné (snapshots récurrents).
// Le décodage spéculatif du moteur Rust n'est activé que pour le type 1.
int32_t rs_llama_seq_rm_type(struct llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return 0;
    int32_t res = 1;
    llama_memory_clear(mem, true);
    llama_token tmp[2] = {0, 0};
    if (llama_decode(ctx, llama_batch_get_one(tmp, 2)) != 0) {
        res = 0;
    } else if (llama_n_rs_seq(ctx) > 0) {
        res = 3;
    } else if (!llama_memory_seq_rm(mem, 0, 1, -1)) {
        res = 2;
    }
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);
    return res;
}

void rs_llama_free_context(struct llama_context * ctx) {
    if (ctx) {
        pthread_mutex_lock(&rs_moe_mu);
        rs_moe_cap_t * c = rs_moe_find_nolock(ctx);
        if (c) rs_moe_release(c);
        pthread_mutex_unlock(&rs_moe_mu);
        llama_free(ctx);
    }
}

struct llama_batch * rs_llama_batch_create(int32_t n_tokens_max) {
    struct llama_batch * b = (struct llama_batch *)malloc(sizeof(struct llama_batch));
    if (!b) return NULL;
    *b = llama_batch_init(n_tokens_max, 0, 1);
    return b;
}

void rs_llama_batch_destroy(struct llama_batch * b) {
    if (b) {
        llama_batch_free(*b);
        free(b);
    }
}

// --- Batching continu (v4) : plusieurs séquences dans un même llama_decode ---
void rs_batch_clear(struct llama_batch * b) {
    if (b) b->n_tokens = 0;
}

void rs_batch_add(struct llama_batch * b, int32_t token, int32_t pos, int32_t seq_id, int32_t logits) {
    const int32_t i = b->n_tokens;
    b->token[i] = token;
    b->pos[i] = pos;
    b->n_seq_id[i] = 1;
    b->seq_id[i][0] = seq_id;
    b->logits[i] = logits ? 1 : 0;
    b->n_tokens = i + 1;
}

int32_t rs_batch_decode(struct llama_context * ctx, struct llama_batch * b) {
    return llama_decode(ctx, *b);
}

int32_t rs_llama_decode_chunk(
    struct llama_context * ctx,
    struct llama_batch * b,
    const int32_t * tokens,
    int32_t n_tokens,
    int32_t pos_start,
    int32_t seq_id
) {
    b->n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        b->token[i] = tokens[i];
        b->pos[i] = pos_start + i;
        b->n_seq_id[i] = 1;
        b->seq_id[i][0] = seq_id;
        b->logits[i] = (i == n_tokens - 1) ? 1 : 0;
    }
    return llama_decode(ctx, *b);
}

void rs_llama_sync(struct llama_context * ctx) {
    if (ctx) {
        llama_synchronize(ctx);
    }
}

int32_t rs_llama_kv_seq_rm(struct llama_context * ctx, int32_t seq_id, int32_t p0, int32_t p1) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return 0;
    return llama_memory_seq_rm(mem, seq_id, p0, p1) ? 1 : 0;
}

void rs_llama_kv_clear(struct llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (mem) {
        llama_memory_clear(mem, false);
    }
}

int32_t rs_llama_kv_pos_min(struct llama_context * ctx, int32_t seq_id) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return -1;
    return llama_memory_seq_pos_min(mem, seq_id);
}

int32_t rs_llama_kv_pos_max(struct llama_context * ctx, int32_t seq_id) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (!mem) return -1;
    return llama_memory_seq_pos_max(mem, seq_id);
}

int32_t rs_llama_tokenize(
    const struct llama_model * model,
    const char * text,
    int32_t text_len,
    int32_t * out_tokens,
    int32_t max_tokens,
    int32_t add_special,
    int32_t parse_special
) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    return llama_tokenize(
        vocab,
        text,
        text_len,
        out_tokens,
        max_tokens,
        add_special != 0,
        parse_special != 0
    );
}

int32_t rs_llama_token_to_piece(
    const struct llama_model * model,
    int32_t token,
    char * buf,
    int32_t buf_len,
    int32_t special
) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    return llama_token_to_piece(vocab, token, buf, buf_len, 0, special != 0);
}

int32_t rs_llama_is_eog(const struct llama_model * model, int32_t token) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    return llama_vocab_is_eog(vocab, token) ? 1 : 0;
}

int32_t rs_llama_vocab_size(const struct llama_model * model) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    return llama_vocab_n_tokens(vocab);
}

const char * rs_llama_chat_template(const struct llama_model * model) {
    return llama_model_chat_template(model, NULL);
}

// Fast zero-heap-allocation sampler + top-K logprob extractor.
// Avoids llama-server.cpp's 2x std::vector<llama_token_data> (15.7 MB/token) overhead on 262k vocab models.
// logits_idx : index (dans le batch) du token dont on lit les logits ; -1 = dernier (mode une séquence).
// out_full_entropy (optionnel) : entropie de la distribution softmax sur tout le vocabulaire (nats), calculée
// dans la même passe élaguée que log Z (U-Space v8).
#define RS_LOGZ_CUTOFF 20.0f
int32_t rs_llama_sample_fast(
    struct llama_context * ctx,
    const struct llama_model * model,
    float temp,
    float penalty_freq,
    float penalty_present,
    const int32_t * recent_tokens,
    int32_t n_recent,
    uint32_t seed,
    int32_t top_k_logprobs,
    int32_t * out_top_ids,
    float * out_top_logprobs,
    float * out_sampled_logprob,
    int32_t logits_idx,
    float * out_full_entropy
) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const float * logits = llama_get_logits_ith(ctx, logits_idx);
    if (!logits || n_vocab <= 0) {
        return 0;
    }

    const int32_t K_MAX = 40;
    int32_t k_pool = (temp > 1e-5f) ? 40 : ((top_k_logprobs > 1) ? top_k_logprobs : 1);
    if (k_pool > K_MAX) k_pool = K_MAX;

    // Precompute compact penalty table for recent tokens (at most 64 entries matching llama.cpp penalty_last_n = 64)
    int32_t pen_ids[64];
    int32_t pen_counts[64];
    int32_t n_pen = 0;
    const int32_t has_penalties = (n_recent > 0 && (fabsf(penalty_freq) > 1e-6f || fabsf(penalty_present) > 1e-6f));
    if (has_penalties) {
        int32_t limit = n_recent > 64 ? 64 : n_recent;
        const int32_t * start = recent_tokens + (n_recent - limit);
        for (int32_t i = 0; i < limit; ++i) {
            int32_t tid = start[i];
            int32_t found = -1;
            for (int32_t j = 0; j < n_pen; ++j) {
                if (pen_ids[j] == tid) {
                    found = j;
                    break;
                }
            }
            if (found >= 0) {
                pen_counts[found]++;
            } else if (n_pen < 64) {
                pen_ids[n_pen] = tid;
                pen_counts[n_pen] = 1;
                n_pen++;
            }
        }
    }

    // Track both raw top-K (for exact unpenalized logprobs) and penalized top-K (for sampling)
    int32_t top_ids[K_MAX];
    float top_vals[K_MAX];
    int32_t raw_ids[20];
    float raw_vals[20];
    int32_t k_raw = top_k_logprobs > 20 ? 20 : (top_k_logprobs > 0 ? top_k_logprobs : 1);

    for (int32_t i = 0; i < k_pool; ++i) {
        top_ids[i] = 0;
        top_vals[i] = -FLT_MAX;
    }
    for (int32_t i = 0; i < k_raw; ++i) {
        raw_ids[i] = 0;
        raw_vals[i] = -FLT_MAX;
    }

    float min_top = -FLT_MAX;
    float min_raw = -FLT_MAX;

    if (!has_penalties) {
        // Single-pass zero-branch-miss scan when no penalties are active
        int32_t k_scan = k_pool > k_raw ? k_pool : k_raw;
        for (int32_t i = 0; i < n_vocab; ++i) {
            float v = logits[i];
            if (v > min_top) {
                int32_t pos = k_scan - 1;
                while (pos > 0 && v > top_vals[pos - 1]) {
                    top_vals[pos] = top_vals[pos - 1];
                    top_ids[pos] = top_ids[pos - 1];
                    pos--;
                }
                top_vals[pos] = v;
                top_ids[pos] = i;
                min_top = top_vals[k_scan - 1];
            }
        }
        for (int32_t i = 0; i < k_raw; ++i) {
            raw_ids[i] = top_ids[i];
            raw_vals[i] = top_vals[i];
        }
    } else {
        for (int32_t i = 0; i < n_vocab; ++i) {
            float raw_v = logits[i];
            if (raw_v > min_raw) {
                int32_t pos = k_raw - 1;
                while (pos > 0 && raw_v > raw_vals[pos - 1]) {
                    raw_vals[pos] = raw_vals[pos - 1];
                    raw_ids[pos] = raw_ids[pos - 1];
                    pos--;
                }
                raw_vals[pos] = raw_v;
                raw_ids[pos] = i;
                min_raw = raw_vals[k_raw - 1];
            }
            float v = raw_v;
            if (v > min_top) {
                for (int32_t p = 0; p < n_pen; ++p) {
                    if (pen_ids[p] == i) {
                        v -= (float)pen_counts[p] * penalty_freq + penalty_present;
                        break;
                    }
                }
                if (v > min_top) {
                    int32_t pos = k_pool - 1;
                    while (pos > 0 && v > top_vals[pos - 1]) {
                        top_vals[pos] = top_vals[pos - 1];
                        top_ids[pos] = top_ids[pos - 1];
                        pos--;
                    }
                    top_vals[pos] = v;
                    top_ids[pos] = i;
                    min_top = top_vals[k_pool - 1];
                }
            }
        }
    }

    int32_t sampled_id = top_ids[0];
    if (temp > 1e-5f && k_pool > 1) {
        float max_p_logit = top_vals[0];
        // 1. Compute T=1.0 probabilities on top_k pool (llama.cpp standard order: top_k -> top_p -> min_p -> temp_ext)
        float raw_p[K_MAX];
        float raw_sum = 0.0f;
        for (int32_t i = 0; i < k_pool; ++i) {
            float p1 = expf(top_vals[i] - max_p_logit);
            raw_p[i] = p1;
            raw_sum += p1;
        }
        // 2. Apply nucleus top_p = 0.95 and min_p = 0.05 relative to top_vals[0] (raw_p[0] == 1.0f) before temperature
        float cum = 0.0f;
        int32_t active_k = 1;
        const float min_p_thresh = 0.05f * raw_p[0];
        for (int32_t i = 0; i < k_pool; ++i) {
            if (i > 0 && raw_p[i] < min_p_thresh) {
                active_k = i;
                break;
            }
            cum += raw_p[i] / raw_sum;
            active_k = i + 1;
            if (cum >= 0.95f) {
                break;
            }
        }
        // 3. Apply temperature scaling (temp_ext) on surviving candidates and sample
        if (active_k > 1) {
            float probs[K_MAX];
            float active_sum = 0.0f;
            for (int32_t i = 0; i < active_k; ++i) {
                float p = expf((top_vals[i] - max_p_logit) / temp);
                probs[i] = p;
                active_sum += p;
            }
            uint64_t x = ((uint64_t)seed << 32) ^ ((uint64_t)seed * 0xD6E8FEB86659FD93ULL) ^ 0x9E3779B97F4A7C15ULL;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x *= 0x2545F4914F6CDD1DULL;
            float r = ((float)(x >> 40) / (float)(1ULL << 24)) * active_sum;
            float acc = 0.0f;
            for (int32_t i = 0; i < active_k; ++i) {
                acc += probs[i];
                if (r <= acc) {
                    sampled_id = top_ids[i];
                    break;
                }
            }
        }
    }

    if (top_k_logprobs > 0 && out_top_ids && out_top_logprobs && out_sampled_logprob) {
        // log Z = max + log Σ exp(l_i - max). Les tokens à plus de RS_LOGZ_CUTOFF nats sous le maximum
        // contribuent chacun < 2e-9 à la somme (< 6e-4 relatif même si les 262 144 tokens étaient tous à la
        // coupure, cas impossible) : un simple test flottant remplace 262 144 expf par quelques centaines.
        // La même passe accumule Σ e^u·u pour l'entropie du vocabulaire complet H = log Z − (Σ e^u u)/Z.
        const float max_l = raw_vals[0];
        const float cutoff = max_l - RS_LOGZ_CUTOFF;
        double sum_exp = 0.0;
        double sum_exp_u = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            const float v = logits[i];
            if (v > cutoff) {
                const float u = v - max_l;
                const double e = (double)expf(u);
                sum_exp += e;
                sum_exp_u += e * (double)u;
            }
        }
        const float log_z = max_l + (float)log(sum_exp);
        *out_sampled_logprob = logits[sampled_id] - log_z;
        for (int32_t i = 0; i < k_raw; ++i) {
            out_top_ids[i] = raw_ids[i];
            out_top_logprobs[i] = raw_vals[i] - log_z;
        }
        if (out_full_entropy) {
            *out_full_entropy = (float)(log(sum_exp) - sum_exp_u / sum_exp);
        }
    } else {
        if (out_sampled_logprob) {
            *out_sampled_logprob = 0.0f;
        }
        if (out_full_entropy) {
            *out_full_entropy = 0.0f;
        }
    }

    return sampled_id;
}

// ---------------------------------------------------------------------------
// U-Space (Braun et al., 2026) : lecture directe du tenseur de désembedding d'un GGUF et projection de
// toutes ses lignes sur une base orthonormée U ∈ R^{H×4}. Le fichier est projeté en mémoire (mmap :
// mêmes pages physiques que libllama quand le modèle est chargé avec use_mmap) et les lignes sont
// déquantifiées par les routines CPU de ggml (`ggml_get_type_traits(type)->to_float`), quel que soit le
// type (Q4_K, Q6_K, Q8_0, F16, BF16, F32…). Utilisé une fois par modèle (résultat mis en cache sur disque).
// ---------------------------------------------------------------------------
#include "gguf.h"
#include <pthread.h>

struct rs_gguf_reader {
    struct gguf_context * gctx;
    struct ggml_context * mctx;
    void * map;
    size_t map_size;
    size_t data_offset;
};

struct rs_gguf_reader * rs_gguf_open(const char * path) {
    struct rs_gguf_reader * r = (struct rs_gguf_reader *)calloc(1, sizeof(*r));
    if (!r) {
        return NULL;
    }
    struct gguf_init_params params = { /*no_alloc=*/true, /*ctx=*/&r->mctx };
    r->gctx = gguf_init_from_file(path, params);
    if (!r->gctx) {
        free(r);
        return NULL;
    }
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        gguf_free(r->gctx);
        if (r->mctx) ggml_free(r->mctx);
        free(r);
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        gguf_free(r->gctx);
        if (r->mctx) ggml_free(r->mctx);
        free(r);
        return NULL;
    }
    r->map_size = (size_t)st.st_size;
    r->map = mmap(NULL, r->map_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (r->map == MAP_FAILED) {
        gguf_free(r->gctx);
        if (r->mctx) ggml_free(r->mctx);
        free(r);
        return NULL;
    }
    r->data_offset = gguf_get_data_offset(r->gctx);
    return r;
}

void rs_gguf_close(struct rs_gguf_reader * r) {
    if (!r) {
        return;
    }
    if (r->map && r->map != MAP_FAILED) {
        munmap(r->map, r->map_size);
    }
    if (r->gctx) {
        gguf_free(r->gctx);
    }
    if (r->mctx) {
        ggml_free(r->mctx);
    }
    free(r);
}

// 0 = ok ; -1 = tenseur absent. ne0 = dimension cachée (longueur d'une ligne), ne1 = nombre de lignes.
int32_t rs_gguf_tensor_info(struct rs_gguf_reader * r, const char * name, int32_t * out_type, int64_t * out_ne0, int64_t * out_ne1) {
    if (!r || !name) {
        return -1;
    }
    const int64_t tid = gguf_find_tensor(r->gctx, name);
    if (tid < 0) {
        return -1;
    }
    const struct ggml_tensor * t = ggml_get_tensor(r->mctx, name);
    if (!t) {
        return -1;
    }
    if (out_type) *out_type = (int32_t)gguf_get_tensor_type(r->gctx, tid);
    if (out_ne0) *out_ne0 = t->ne[0];
    if (out_ne1) *out_ne1 = t->ne[1];
    return 0;
}

static const uint8_t * rs_gguf_tensor_base(struct rs_gguf_reader * r, const char * name, enum ggml_type * out_type,
                                           int64_t * out_ne0, int64_t * out_ne1, size_t * out_row_bytes) {
    const int64_t tid = gguf_find_tensor(r->gctx, name);
    if (tid < 0) {
        return NULL;
    }
    const struct ggml_tensor * t = ggml_get_tensor(r->mctx, name);
    if (!t) {
        return NULL;
    }
    const enum ggml_type type = gguf_get_tensor_type(r->gctx, tid);
    const size_t off = r->data_offset + gguf_get_tensor_offset(r->gctx, tid);
    const size_t row_bytes = ggml_row_size(type, t->ne[0]);
    if (off + row_bytes * (size_t)t->ne[1] > r->map_size) {
        return NULL;
    }
    *out_type = type;
    *out_ne0 = t->ne[0];
    *out_ne1 = t->ne[1];
    *out_row_bytes = row_bytes;
    return (const uint8_t *)r->map + off;
}

static int32_t rs_row_to_float(enum ggml_type type, const uint8_t * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t)n * sizeof(float));
        return 0;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(type);
    if (!tr || !tr->to_float) {
        return -2;
    }
    tr->to_float(src, dst, n);
    return 0;
}

// Déquantifie les lignes `ids[0..n)` du tenseur `name` dans out (n × ne0 flottants). 0 = ok.
int32_t rs_gguf_rows_to_float(struct rs_gguf_reader * r, const char * name, const int32_t * ids, int32_t n, float * out) {
    enum ggml_type type;
    int64_t ne0 = 0, ne1 = 0;
    size_t row_bytes = 0;
    const uint8_t * base = r ? rs_gguf_tensor_base(r, name, &type, &ne0, &ne1, &row_bytes) : NULL;
    if (!base) {
        return -1;
    }
    for (int32_t i = 0; i < n; ++i) {
        const int64_t row = ids[i];
        if (row < 0 || row >= ne1) {
            memset(out + (size_t)i * (size_t)ne0, 0, (size_t)ne0 * sizeof(float));
            continue;
        }
        const int32_t rc = rs_row_to_float(type, base + (size_t)row * row_bytes, out + (size_t)i * (size_t)ne0, ne0);
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

struct rs_proj_job {
    const uint8_t * base;
    enum ggml_type type;
    int64_t ne0;
    int64_t row_begin;
    int64_t row_end;
    size_t row_bytes;
    const float * U;      // ne0 × 4, U[h*4 + c]
    const float * gamma;  // ne0 ou NULL
    float * out;          // ne1 × 4
    int32_t rc;
};

static void * rs_proj_worker(void * arg) {
    struct rs_proj_job * j = (struct rs_proj_job *)arg;
    float * row = (float *)malloc((size_t)j->ne0 * sizeof(float));
    if (!row) {
        j->rc = -3;
        return NULL;
    }
    for (int64_t v = j->row_begin; v < j->row_end; ++v) {
        if (rs_row_to_float(j->type, j->base + (size_t)v * j->row_bytes, row, j->ne0) != 0) {
            j->rc = -2;
            break;
        }
        // unit(w ⊙ γ) @ U  —  mêmes formules que uspace_signals.py (`unit` : a / (‖a‖₂ + 1e-9)).
        double nrm = 0.0;
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
        if (j->gamma) {
            for (int64_t h = 0; h < j->ne0; ++h) {
                const double w = (double)row[h] * (double)j->gamma[h];
                nrm += w * w;
                const float * u = j->U + (size_t)h * 4;
                acc0 += w * u[0];
                acc1 += w * u[1];
                acc2 += w * u[2];
                acc3 += w * u[3];
            }
        } else {
            for (int64_t h = 0; h < j->ne0; ++h) {
                const double w = (double)row[h];
                nrm += w * w;
                const float * u = j->U + (size_t)h * 4;
                acc0 += w * u[0];
                acc1 += w * u[1];
                acc2 += w * u[2];
                acc3 += w * u[3];
            }
        }
        const double inv = 1.0 / (sqrt(nrm) + 1e-9);
        float * o = j->out + (size_t)v * 4;
        o[0] = (float)(acc0 * inv);
        o[1] = (float)(acc1 * inv);
        o[2] = (float)(acc2 * inv);
        o[3] = (float)(acc3 * inv);
    }
    free(row);
    return NULL;
}

// Projette toutes les lignes du tenseur `name` : out[v*4+c] = unit(row_v ⊙ gamma) · U[:, c]. 0 = ok.
int32_t rs_gguf_project_rows4(struct rs_gguf_reader * r, const char * name, const float * U, const float * gamma,
                              float * out, int32_t n_threads) {
    enum ggml_type type;
    int64_t ne0 = 0, ne1 = 0;
    size_t row_bytes = 0;
    const uint8_t * base = r ? rs_gguf_tensor_base(r, name, &type, &ne0, &ne1, &row_bytes) : NULL;
    if (!base || !U || !out) {
        return -1;
    }
    if (n_threads < 1) n_threads = 1;
    if (n_threads > 32) n_threads = 32;
    if ((int64_t)n_threads > ne1) n_threads = (int32_t)(ne1 > 0 ? ne1 : 1);
    struct rs_proj_job jobs[32];
    pthread_t threads[32];
    const int64_t per = (ne1 + n_threads - 1) / n_threads;
    for (int32_t t = 0; t < n_threads; ++t) {
        jobs[t].base = base;
        jobs[t].type = type;
        jobs[t].ne0 = ne0;
        jobs[t].row_begin = (int64_t)t * per;
        jobs[t].row_end = jobs[t].row_begin + per > ne1 ? ne1 : jobs[t].row_begin + per;
        jobs[t].row_bytes = row_bytes;
        jobs[t].U = U;
        jobs[t].gamma = gamma;
        jobs[t].out = out;
        jobs[t].rc = 0;
        if (t > 0) {
            if (pthread_create(&threads[t], NULL, rs_proj_worker, &jobs[t]) != 0) {
                // repli : exécution séquentielle de ce bloc
                rs_proj_worker(&jobs[t]);
                threads[t] = 0;
            }
        }
    }
    rs_proj_worker(&jobs[0]);
    int32_t rc = jobs[0].rc;
    for (int32_t t = 1; t < n_threads; ++t) {
        if (threads[t]) {
            pthread_join(threads[t], NULL);
        }
        if (jobs[t].rc != 0) {
            rc = jobs[t].rc;
        }
    }
    return rc;
}

// Texte brut d'un token du vocabulaire (ex. "▁word" en SentencePiece, "Ġword" en BPE).
const char * rs_llama_vocab_get_text(const struct llama_model * model, int32_t token) {
    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    if (token < 0 || token >= llama_vocab_n_tokens(vocab)) {
        return NULL;
    }
    return llama_vocab_get_text(vocab, token);
}

