#define _DARWIN_C_SOURCE 1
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

#ifdef __APPLE__
#include <pthread.h>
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

void rs_llama_init_backend(int32_t quiet) {
    rs_llama_set_thread_qos();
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
    char * vec = (char *)malloc((size_t)vec_pages);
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

void rs_llama_free_model(struct llama_model * model) {
    if (model) {
        llama_model_free(model);
    }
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
    uint32_t n_outputs_max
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
    return llama_init_from_model(model, cparams);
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
    int32_t logits_idx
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
        float max_l = raw_vals[0];
        double sum_exp = 0.0;
        for (int32_t i = 0; i < n_vocab; ++i) {
            sum_exp += (double)expf(logits[i] - max_l);
        }
        float log_z = max_l + (float)log(sum_exp);
        *out_sampled_logprob = logits[sampled_id] - log_z;
        for (int32_t i = 0; i < k_raw; ++i) {
            out_top_ids[i] = raw_ids[i];
            out_top_logprobs[i] = raw_vals[i] - log_z;
        }
    } else if (out_sampled_logprob) {
        *out_sampled_logprob = 0.0f;
    }

    return sampled_id;
}
