//! Embedded Apple Silicon Metal Shading Language (MSL) compute kernels.
//! Compiled at runtime via `MTLDevice::new_library_with_source` — requires NO `xcrun metal` CLI.
//! Zero dependency on `ggml` or `llama.cpp`.

pub const MSL_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------
// Safe unaligned little-endian loaders (works at ANY byte offset in mmap GGUF)
// ---------------------------------------------------------------------------

inline ushort load_u16_le(device const uchar * p) {
    return ushort(p[0]) | (ushort(p[1]) << 8);
}

inline uint load_u32_le(device const uchar * p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

inline float load_f16_le(device const uchar * p) {
    return float(as_type<half>(load_u16_le(p)));
}

inline float load_bf16_le(device const uchar * p) {
    uint u = uint(load_u16_le(p)) << 16;
    return as_type<float>(u);
}

inline float load_f32_le(device const uchar * p) {
    return as_type<float>(load_u32_le(p));
}

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

inline void get_scale_min_k4(int j, device const uchar * q, thread uchar & d, thread uchar & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Dequantize one element or row dot product helpers per ggml_type
// ---------------------------------------------------------------------------

// qtype enum matching Rust GgmlType u32:
// 0=F32, 1=F16, 2=Q4_0, 3=Q4_1, 6=Q5_0, 7=Q5_1, 8=Q8_0, 10=Q2_K, 11=Q3_K,
// 12=Q4_K, 13=Q5_K, 14=Q6_K, 20=IQ4_NL, 23=IQ4_XS, 30=BF16

inline uint ggml_row_bytes(uint qtype, uint n_cols) {
    switch (qtype) {
        case 0:  return n_cols * 4;
        case 1:  return n_cols * 2;
        case 30: return n_cols * 2;
        case 2:  return (n_cols / 32) * 18;
        case 3:  return (n_cols / 32) * 20;
        case 6:  return (n_cols / 32) * 22;
        case 7:  return (n_cols / 32) * 24;
        case 8:  return (n_cols / 32) * 34;
        case 20: return (n_cols / 32) * 18;
        case 10: return (n_cols / 256) * 84;
        case 11: return (n_cols / 256) * 110;
        case 12: return (n_cols / 256) * 144;
        case 13: return (n_cols / 256) * 176;
        case 14: return (n_cols / 256) * 210;
        case 23: return (n_cols / 256) * 136;
        default: return n_cols * 4;
    }
}

// Each SIMD-group (32 lanes) computes dot product for 1 row against up to 4 tokens
inline void matvec_row_tile(
    uint qtype,
    device const uchar * wrow,
    device const float * x_base,   // [n_cols, n_tok]
    uint n_cols,
    uint tok_count,                // 1..=4
    uint lane,
    thread float * acc             // float acc[4]
) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;

    if (qtype == 12) { // Q4_K (256 elems, 144 bytes)
        uint nb = n_cols / 256;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 144;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            device const uchar * sc_ptr = blk + 4;
            device const uchar * qs = blk + 16;
            uint x_off = b * 256;
            for (int j = 0; j < 4; ++j) {
                uchar sc1, m1, sc2, m2;
                get_scale_min_k4(2 * j,     sc_ptr, sc1, m1);
                get_scale_min_k4(2 * j + 1, sc_ptr, sc2, m2);
                float d1 = d * float(sc1);
                float mn1 = dmin * float(m1);
                float d2 = d * float(sc2);
                float mn2 = dmin * float(m2);
                uchar qbyte = qs[j * 32 + lane];
                float w1 = d1 * float(qbyte & 0x0f) - mn1;
                float w2 = d2 * float(qbyte >> 4)   - mn2;
                uint col1 = x_off + j * 64 + lane;
                uint col2 = col1 + 32;
                for (uint t = 0; t < tok_count; ++t) {
                    device const float * xt = x_base + t * n_cols;
                    acc[t] += w1 * xt[col1] + w2 * xt[col2];
                }
            }
        }
    } else if (qtype == 14) { // Q6_K (256 elems, 210 bytes)
        uint nb = n_cols / 256;
        uint is = lane >> 4; // 0 or 1
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 210;
            float d = load_f16_le(blk + 208);
            uint x_off = b * 256;
            for (int n = 0; n < 2; ++n) {
                device const uchar * ql = blk + n * 64;
                device const uchar * qh = blk + 128 + n * 32;
                device const char  * sc = (device const char *)(blk + 192 + n * 8);
                uchar ql0 = ql[lane];
                uchar ql1 = ql[lane + 32];
                uchar qhl = qh[lane];
                float q1 = float(int((ql0 & 0x0f) | (((qhl >> 0) & 3) << 4)) - 32);
                float q2 = float(int((ql1 & 0x0f) | (((qhl >> 2) & 3) << 4)) - 32);
                float q3 = float(int((ql0 >> 4)   | (((qhl >> 4) & 3) << 4)) - 32);
                float q4 = float(int((ql1 >> 4)   | (((qhl >> 6) & 3) << 4)) - 32);
                float w1 = d * float(sc[is + 0]) * q1;
                float w2 = d * float(sc[is + 2]) * q2;
                float w3 = d * float(sc[is + 4]) * q3;
                float w4 = d * float(sc[is + 6]) * q4;
                uint col = x_off + n * 128 + lane;
                for (uint t = 0; t < tok_count; ++t) {
                    device const float * xt = x_base + t * n_cols;
                    acc[t] += w1 * xt[col] + w2 * xt[col + 32] + w3 * xt[col + 64] + w4 * xt[col + 96];
                }
            }
        }
    } else if (qtype == 13) { // Q5_K (256 elems, 176 bytes)
        uint nb = n_cols / 256;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 176;
            float d = load_f16_le(blk);
            float dmin = load_f16_le(blk + 2);
            device const uchar * sc_ptr = blk + 4;
            device const uchar * qh = blk + 16;
            device const uchar * qs = blk + 48;
            uchar qhl = qh[lane];
            uint x_off = b * 256;
            for (int j = 0; j < 4; ++j) {
                uchar sc1, m1, sc2, m2;
                get_scale_min_k4(2 * j,     sc_ptr, sc1, m1);
                get_scale_min_k4(2 * j + 1, sc_ptr, sc2, m2);
                float d1 = d * float(sc1);
                float mn1 = dmin * float(m1);
                float d2 = d * float(sc2);
                float mn2 = dmin * float(m2);
                uchar qbyte = qs[j * 32 + lane];
                uchar u1 = uchar(1u << (2 * j));
                uchar u2 = uchar(2u << (2 * j));
                float lo = float((qbyte & 0x0f) + ((qhl & u1) ? 16 : 0));
                float hi = float((qbyte >> 4)   + ((qhl & u2) ? 16 : 0));
                float w1 = d1 * lo - mn1;
                float w2 = d2 * hi - mn2;
                uint col1 = x_off + j * 64 + lane;
                uint col2 = col1 + 32;
                for (uint t = 0; t < tok_count; ++t) {
                    device const float * xt = x_base + t * n_cols;
                    acc[t] += w1 * xt[col1] + w2 * xt[col2];
                }
            }
        }
    } else if (qtype == 11) { // Q3_K (256 elems, 110 bytes)
        uint nb = n_cols / 256;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 110;
            device const uchar * hmask = blk;
            device const uchar * qs = blk + 32;
            device const uchar * sc_raw = blk + 96;
            float d_all = load_f16_le(blk + 108);
            uint a0 = load_u32_le(sc_raw);
            uint a1 = load_u32_le(sc_raw + 4);
            uint a2 = load_u32_le(sc_raw + 8);
            const uint km1 = 0x03030303u;
            const uint km2 = 0x0f0f0f0fu;
            uint tmp = a2;
            a2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            uint a3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            a0 = (a0 & km2) | ((tmp & km1) << 4);
            a1 = (a1 & km2) | (((tmp >> 2) & km1) << 4);
            uint aux[4] = { a0, a1, a2, a3 };
            uint is_off = lane >> 4;
            uint x_off = b * 256;
            uchar m = 1;
            for (int n = 0; n < 2; ++n) {
                device const uchar * q = qs + n * 32;
                for (int j = 0; j < 4; ++j) {
                    int is = n * 8 + j * 2 + int(is_off);
                    int sc_b = int((aux[is >> 2] >> ((is & 3) * 8)) & 0xffu);
                    float dl = d_all * float(sc_b - 32);
                    int qv = int((q[lane] >> (j * 2)) & 3) - ((hmask[lane] & m) ? 0 : 4);
                    float w = dl * float(qv);
                    uint col = x_off + n * 128 + j * 32 + lane;
                    for (uint t = 0; t < tok_count; ++t) {
                        acc[t] += w * x_base[t * n_cols + col];
                    }
                    m <<= 1;
                }
            }
        }
    } else if (qtype == 8) { // Q8_0 (32 elems, 34 bytes)
        uint nb = n_cols / 32;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 34;
            float d = load_f16_le(blk);
            float w = d * float(char(blk[2 + lane]));
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 2) { // Q4_0 (32 elems, 18 bytes)
        uint nb = n_cols / 32;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 18;
            float d = load_f16_le(blk);
            uchar qb = blk[2 + half_l];
            int qv = is_hi ? (int(qb >> 4) - 8) : (int(qb & 0x0f) - 8);
            float w = d * float(qv);
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 3) { // Q4_1 (32 elems, 20 bytes)
        uint nb = n_cols / 32;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 20;
            float d = load_f16_le(blk);
            float m = load_f16_le(blk + 2);
            uchar qb = blk[4 + half_l];
            int qv = is_hi ? int(qb >> 4) : int(qb & 0x0f);
            float w = d * float(qv) + m;
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 6) { // Q5_0 (32 elems, 22 bytes)
        uint nb = n_cols / 32;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 22;
            float d = load_f16_le(blk);
            uint qh = load_u32_le(blk + 2);
            uchar qb = blk[6 + half_l];
            uint xh = ((qh >> lane) & 1u) << 4;
            int qv = int((is_hi ? (qb >> 4) : (qb & 0x0f)) | xh) - 16;
            float w = d * float(qv);
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 7) { // Q5_1 (32 elems, 24 bytes)
        uint nb = n_cols / 32;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 24;
            float d = load_f16_le(blk);
            float m = load_f16_le(blk + 2);
            uint qh = load_u32_le(blk + 4);
            uchar qb = blk[8 + half_l];
            uint xh = ((qh >> lane) & 1u) << 4;
            int qv = int((is_hi ? (qb >> 4) : (qb & 0x0f)) | xh);
            float w = d * float(qv) + m;
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 20) { // IQ4_NL (32 elems, 18 bytes)
        uint nb = n_cols / 32;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 18;
            float d = load_f16_le(blk);
            uchar qb = blk[2 + half_l];
            uchar idx = is_hi ? (qb >> 4) : (qb & 0x0f);
            float w = d * float(KVALUES_IQ4NL[idx]);
            uint col = b * 32 + lane;
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 23) { // IQ4_XS (256 elems, 136 bytes)
        uint nb = n_cols / 256;
        uint half_l = lane & 15;
        uint is_hi = lane >> 4;
        for (uint b = 0; b < nb; ++b) {
            device const uchar * blk = wrow + b * 136;
            float d = load_f16_le(blk);
            ushort sh = load_u16_le(blk + 2);
            device const uchar * sl = blk + 4;
            device const uchar * qs = blk + 8;
            for (uint ib = 0; ib < 8; ++ib) {
                uint ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0x0fu) | (((sh >> (2 * ib)) & 3u) << 4);
                float dl = d * float(int(ls) - 32);
                uchar qb = qs[ib * 16 + half_l];
                uchar idx = is_hi ? (qb >> 4) : (qb & 0x0f);
                float w = dl * float(KVALUES_IQ4NL[idx]);
                uint col = b * 256 + ib * 32 + lane;
                for (uint t = 0; t < tok_count; ++t) {
                    acc[t] += w * x_base[t * n_cols + col];
                }
            }
        }
    } else if (qtype == 30) { // BF16
        for (uint col = lane; col < n_cols; col += 32) {
            float w = load_bf16_le(wrow + col * 2);
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else if (qtype == 1) { // F16
        for (uint col = lane; col < n_cols; col += 32) {
            float w = load_f16_le(wrow + col * 2);
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    } else { // F32
        for (uint col = lane; col < n_cols; col += 32) {
            float w = load_f32_le(wrow + col * 4);
            for (uint t = 0; t < tok_count; ++t) {
                acc[t] += w * x_base[t * n_cols + col];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Matrix-Vector / Small-Tile MatMul (with optional fused bias)
// Grid: x = ceil(n_rows / 4), y = ceil(n_tokens / 4)
// Threadgroup: 128 threads = 4 SIMD-groups (1 row per SIMD-group)
// ---------------------------------------------------------------------------
struct MatMulParams {
    uint qtype;
    uint n_cols;
    uint n_rows;
    uint n_tokens;
    uint has_bias;
    uint add_to_out; // 1 => out += y, 0 => out = y
};

kernel void kernel_mul_mat(
    device const uchar * weights [[buffer(0)]],
    device const float * x       [[buffer(1)]],
    device float       * out     [[buffer(2)]],
    device const float * bias    [[buffer(3)]],
    constant MatMulParams & p    [[buffer(4)]],
    uint3 tg_id   [[threadgroup_position_in_grid]],
    uint  sg_id   [[simdgroup_index_in_threadgroup]],
    uint  lane    [[thread_index_in_simdgroup]]
) {
    uint row = tg_id.x * 4 + sg_id;
    if (row >= p.n_rows) return;
    uint t0 = tg_id.y * 4;
    if (t0 >= p.n_tokens) return;
    uint tok_count = min(4u, p.n_tokens - t0);

    uint rb = ggml_row_bytes(p.qtype, p.n_cols);
    device const uchar * wrow = weights + ulong(row) * ulong(rb);
    device const float * x_base = x + ulong(t0) * ulong(p.n_cols);

    float acc[4];
    matvec_row_tile(p.qtype, wrow, x_base, p.n_cols, tok_count, lane, acc);

    float bval = (p.has_bias != 0) ? bias[row] : 0.0f;
    for (uint t = 0; t < tok_count; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) {
            uint idx = (t0 + t) * p.n_rows + row;
            float v = s + bval;
            out[idx] = (p.add_to_out != 0) ? (out[idx] + v) : v;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Embedding / PLE lookup (`get_rows`) with optional scale
// Grid: x = ceil(n_cols / 256), y = n_tokens
// ---------------------------------------------------------------------------
struct GetRowsParams {
    uint qtype;
    uint n_cols;
    uint n_tokens;
    float scale;
};

kernel void kernel_get_rows(
    device const uchar * table   [[buffer(0)]],
    device const int   * ids     [[buffer(1)]],
    device float       * out     [[buffer(2)]],
    constant GetRowsParams & p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint tok = gid.y;
    if (col >= p.n_cols || tok >= p.n_tokens) return;

    uint row = uint(max(0, ids[tok]));
    uint rb = ggml_row_bytes(p.qtype, p.n_cols);
    device const uchar * wrow = table + ulong(row) * ulong(rb);
    float val = 0.0f;

    if (p.qtype == 12) { // Q4_K
        uint b = col >> 8;
        uint r = col & 255;
        uint j = r >> 6;
        uint sub = r & 63;
        uint l = sub & 31;
        bool hi = (sub >= 32);
        device const uchar * blk = wrow + b * 144;
        float d = load_f16_le(blk);
        float dmin = load_f16_le(blk + 2);
        uchar sc, mn;
        get_scale_min_k4(int(2 * j + (hi ? 1 : 0)), blk + 4, sc, mn);
        uchar qb = blk[16 + j * 32 + l];
        float qv = float(hi ? (qb >> 4) : (qb & 0x0f));
        val = (d * float(sc)) * qv - (dmin * float(mn));
    } else if (p.qtype == 14) { // Q6_K
        uint b = col >> 8;
        uint r = col & 255;
        uint n = r >> 7;
        uint rn = r & 127;
        uint group = rn >> 5; // 0..3
        uint l = rn & 31;
        uint is = l >> 4;
        device const uchar * blk = wrow + b * 210;
        float d = load_f16_le(blk + 208);
        device const uchar * ql = blk + n * 64;
        device const uchar * qh = blk + 128 + n * 32;
        device const char  * sc = (device const char *)(blk + 192 + n * 8);
        uchar ql_b = ((group & 1) == 0) ? ql[l] : ql[l + 32];
        uchar qh_b = qh[l];
        int qn = ((group & 2) == 0) ? int(ql_b & 0x0f) : int(ql_b >> 4);
        int qhi = int((qh_b >> (group * 2)) & 3) << 4;
        val = d * float(sc[is + group * 2]) * float((qn | qhi) - 32);
    } else if (p.qtype == 13) { // Q5_K
        uint b = col >> 8;
        uint r = col & 255;
        uint j = r >> 6;
        uint sub = r & 63;
        uint l = sub & 31;
        bool hi = (sub >= 32);
        device const uchar * blk = wrow + b * 176;
        float d = load_f16_le(blk);
        float dmin = load_f16_le(blk + 2);
        uchar sc, mn;
        get_scale_min_k4(int(2 * j + (hi ? 1 : 0)), blk + 4, sc, mn);
        uchar qhl = blk[16 + l];
        uchar mask = uchar(1u << (2 * j + (hi ? 1 : 0)));
        uchar qb = blk[48 + j * 32 + l];
        float qv = float((hi ? (qb >> 4) : (qb & 0x0f)) + ((qhl & mask) ? 16 : 0));
        val = (d * float(sc)) * qv - (dmin * float(mn));
    } else if (p.qtype == 8) { // Q8_0
        uint b = col >> 5;
        uint l = col & 31;
        device const uchar * blk = wrow + b * 34;
        val = load_f16_le(blk) * float(char(blk[2 + l]));
    } else if (p.qtype == 2) { // Q4_0
        uint b = col >> 5;
        uint l = col & 31;
        device const uchar * blk = wrow + b * 18;
        float d = load_f16_le(blk);
        uchar qb = blk[2 + (l & 15)];
        int qv = (l >= 16) ? (int(qb >> 4) - 8) : (int(qb & 0x0f) - 8);
        val = d * float(qv);
    } else if (p.qtype == 20) { // IQ4_NL
        uint b = col >> 5;
        uint l = col & 31;
        device const uchar * blk = wrow + b * 18;
        float d = load_f16_le(blk);
        uchar qb = blk[2 + (l & 15)];
        uchar idx = (l >= 16) ? (qb >> 4) : (qb & 0x0f);
        val = d * float(KVALUES_IQ4NL[idx]);
    } else if (p.qtype == 30) { // BF16
        val = load_bf16_le(wrow + col * 2);
    } else if (p.qtype == 1) { // F16
        val = load_f16_le(wrow + col * 2);
    } else { // F32
        val = load_f32_le(wrow + col * 4);
    }

    out[ulong(tok) * ulong(p.n_cols) + ulong(col)] = val * p.scale;
}

// ---------------------------------------------------------------------------
// 3. RMS Norm (optionally weighted & scaled) — supports [dim, n_rows]
// Grid: x = n_rows, Threadgroup: 256 threads (8 SIMD-groups)
// ---------------------------------------------------------------------------
struct RmsNormParams {
    uint dim;
    uint has_weight;
    float eps;
    float extra_scale;
};

kernel void kernel_rms_norm(
    device const float * x       [[buffer(0)]],
    device const float * w       [[buffer(1)]],
    device float       * out     [[buffer(2)]],
    constant RmsNormParams & p   [[buffer(3)]],
    uint row   [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float partial[8];
    device const float * xr = x + ulong(row) * ulong(p.dim);
    device float       * yr = out + ulong(row) * ulong(p.dim);

    float ss = 0.0f;
    for (uint i = tid; i < p.dim; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (sg_id == 0) ? ((lane < 8) ? partial[lane] : 0.0f) : 0.0f;
    total = simd_sum(total);
    if (sg_id == 0 && lane == 0) partial[0] = rsqrt(total / float(p.dim) + p.eps) * p.extra_scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = partial[0];
    if (p.has_weight != 0) {
        for (uint i = tid; i < p.dim; i += 256) {
            yr[i] = xr[i] * inv * w[i];
        }
    } else {
        for (uint i = tid; i < p.dim; i += 256) {
            yr[i] = xr[i] * inv;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. RoPE (mode 0 = normal interleaved (2i, 2i+1), mode 1 = neox half-split)
// Buffer layout: [head_dim, n_heads, n_tokens]
// Grid: x = n_rot / 2, y = n_heads, z = n_tokens
// ---------------------------------------------------------------------------
struct RopeParams {
    uint head_dim;
    uint n_heads;
    uint n_rot;
    uint mode;          // 0 = normal (llama), 1 = neox (qwen2, gemma4)
    uint has_freq_scale;
    float freq_base;
};

kernel void kernel_rope(
    device float       * x           [[buffer(0)]],
    device const int   * positions   [[buffer(1)]],
    device const float * rope_freqs  [[buffer(2)]],
    constant RopeParams & p          [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint i = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    uint half_rot = p.n_rot / 2;
    if (i >= half_rot || h >= p.n_heads) return;

    float pos = float(positions[t]);
    float freq_scale = (p.has_freq_scale != 0) ? rope_freqs[i] : 1.0f;
    float theta = 0.0f;
    if (freq_scale < 1e20f) {
        float inv_freq = pow(p.freq_base, -2.0f * float(i) / float(p.n_rot));
        theta = (pos / freq_scale) * inv_freq;
    }
    float ct = cos(theta);
    float st = sin(theta);

    ulong base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    uint idx0 = (p.mode == 0) ? (2 * i) : i;
    uint idx1 = (p.mode == 0) ? (2 * i + 1) : (i + half_rot);
    float x0 = x[base + idx0];
    float x1 = x[base + idx1];
    x[base + idx0] = x0 * ct - x1 * st;
    x[base + idx1] = x0 * st + x1 * ct;
}

// ---------------------------------------------------------------------------
// 5. KV Cache Write (f16 storage, layout: [n_seq, max_ctx, n_kv_heads, head_dim])
// Grid: x = head_dim, y = n_kv_heads, z = n_tokens
// ---------------------------------------------------------------------------
struct KvWriteParams {
    uint head_dim;
    uint n_kv_heads;
    uint max_ctx;
    uint n_tokens;
};

kernel void kernel_kv_write_f16(
    device const float * k_in   [[buffer(0)]],
    device const float * v_in   [[buffer(1)]],
    device half        * k_cache [[buffer(2)]],
    device half        * v_cache [[buffer(3)]],
    device const int   * pos_in  [[buffer(4)]],
    device const int   * seq_in  [[buffer(5)]],
    constant KvWriteParams & p   [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    if (d >= p.head_dim || h >= p.n_kv_heads || t >= p.n_tokens) return;
    int pos = pos_in[t];
    int seq = seq_in[t];
    if (pos < 0 || uint(pos) >= p.max_ctx || seq < 0) return;

    ulong src = (ulong(t) * ulong(p.n_kv_heads) + ulong(h)) * ulong(p.head_dim) + d;
    ulong dst = (((ulong(seq) * ulong(p.max_ctx) + ulong(pos)) * ulong(p.n_kv_heads)) + ulong(h)) * ulong(p.head_dim) + d;
    k_cache[dst] = half(k_in[src]);
    v_cache[dst] = half(v_in[src]);
}

// ---------------------------------------------------------------------------
// 6. Causal GQA Flash Attention (online softmax, sliding window optional)
// One SIMD-group (32 lanes) per (q_head, token_idx).
// Supports head_dim <= 512 (each lane holds at most 16 floats in registers!).
// Grid: x = n_heads, y = n_tokens, Threadgroup: 32 threads
// ---------------------------------------------------------------------------
struct AttnParams {
    uint head_dim;
    uint n_heads;
    uint n_kv_heads;
    uint max_ctx;
    uint n_tokens;
    uint sliding_window; // 0 = full causal
    float scale;
};

kernel void kernel_gqa_attn_f16(
    device const float * q_in    [[buffer(0)]],
    device const half  * k_cache [[buffer(1)]],
    device const half  * v_cache [[buffer(2)]],
    device float       * out     [[buffer(3)]],
    device const int   * pos_in  [[buffer(4)]],
    device const int   * seq_in  [[buffer(5)]],
    constant AttnParams & p      [[buffer(6)]],
    uint2 gid   [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    uint qh = gid.x;
    uint t = gid.y;
    if (qh >= p.n_heads || t >= p.n_tokens) return;

    uint n_rep = p.n_heads / p.n_kv_heads;
    uint kvh = qh / n_rep;
    int pos_q = pos_in[t];
    int seq = seq_in[t];
    if (pos_q < 0 || seq < 0) return;

    int start_p = 0;
    if (p.sliding_window > 0 && pos_q >= int(p.sliding_window)) {
        start_p = pos_q - int(p.sliding_window) + 1;
    }

    // Load Q slice for this lane (stride 32, max 16 floats for head_dim=512)
    ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(qh)) * ulong(p.head_dim);
    float q_reg[16];
    float acc_v[16];
    uint n_iter = (p.head_dim + 31) / 32;
    for (uint k = 0; k < n_iter; ++k) {
        uint d = k * 32 + lane;
        q_reg[k] = (d < p.head_dim) ? q_in[q_base + d] : 0.0f;
        acc_v[k] = 0.0f;
    }

    float m_max = -1e37f;
    float l_sum = 0.0f;
    ulong seq_base = ulong(seq) * ulong(p.max_ctx) * ulong(p.n_kv_heads) * ulong(p.head_dim);
    ulong kv_stride = ulong(p.n_kv_heads) * ulong(p.head_dim);
    ulong head_off = ulong(kvh) * ulong(p.head_dim);

    for (int pos = start_p; pos <= pos_q; ++pos) {
        ulong kv_ptr = seq_base + ulong(pos) * kv_stride + head_off;
        float dot = 0.0f;
        for (uint k = 0; k < n_iter; ++k) {
            uint d = k * 32 + lane;
            if (d < p.head_dim) {
                dot += q_reg[k] * float(k_cache[kv_ptr + d]);
            }
        }
        float score = simd_sum(dot) * p.scale;
        float m_new = max(m_max, score);
        float alpha = (pos == start_p) ? 0.0f : exp(clamp(m_max - m_new, -80.0f, 0.0f));
        float beta = exp(clamp(score - m_new, -80.0f, 0.0f));
        l_sum = l_sum * alpha + beta;
        for (uint k = 0; k < n_iter; ++k) {
            uint d = k * 32 + lane;
            if (d < p.head_dim) {
                acc_v[k] = acc_v[k] * alpha + beta * float(v_cache[kv_ptr + d]);
            }
        }
        m_max = m_new;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    ulong out_base = (ulong(t) * ulong(p.n_heads) + ulong(qh)) * ulong(p.head_dim);
    for (uint k = 0; k < n_iter; ++k) {
        uint d = k * 32 + lane;
        if (d < p.head_dim) {
            out[out_base + d] = acc_v[k] * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Elementwise activations & residual ops
// ---------------------------------------------------------------------------
inline float safe_tanh(float x) {
    if (x >= 10.0f) return 1.0f;
    if (x <= -10.0f) return -1.0f;
    float e2 = exp(2.0f * x);
    return (e2 - 1.0f) / (e2 + 1.0f);
}

inline float gelu_tanh_f(float x) {
    const float k = 0.7978845608f; // sqrt(2 / pi)
    return 0.5f * x * (1.0f + safe_tanh(k * (x + 0.044715f * x * x * x)));
}

kernel void kernel_swiglu(
    device const float * gate [[buffer(0)]],
    device const float * up   [[buffer(1)]],
    device float       * out  [[buffer(2)]],
    constant uint      & n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float g = gate[gid];
    out[gid] = (g / (1.0f + exp(-g))) * up[gid];
}

kernel void kernel_geglu_tanh(
    device const float * gate [[buffer(0)]],
    device const float * up   [[buffer(1)]],
    device float       * out  [[buffer(2)]],
    constant uint      & n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = gelu_tanh_f(gate[gid]) * up[gid];
}

kernel void kernel_gelu_tanh_mul(
    device const float * gate [[buffer(0)]],
    device const float * x    [[buffer(1)]],
    device float       * out  [[buffer(2)]],
    constant uint      & n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = gelu_tanh_f(gate[gid]) * x[gid];
}

kernel void kernel_add(
    device const float * a   [[buffer(0)]],
    device const float * b   [[buffer(1)]],
    device float       * out [[buffer(2)]],
    constant uint      & n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    out[gid] = a[gid] + b[gid];
}

kernel void kernel_scale_inplace(
    device float   * x     [[buffer(0)]],
    constant float & scale [[buffer(1)]],
    constant uint  & n     [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    x[gid] *= scale;
}

kernel void kernel_add_row_vec(
    device float       * x     [[buffer(0)]],
    device const float * vec   [[buffer(1)]],
    constant uint      & dim   [[buffer(2)]],
    constant uint      & n_tok [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= dim || gid.y >= n_tok) return;
    x[ulong(gid.y) * ulong(dim) + gid.x] += vec[gid.x];
}

kernel void kernel_softcap_tanh(
    device float   * x   [[buffer(0)]],
    constant float & cap [[buffer(1)]],
    constant uint  & n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float inv = 1.0f / cap;
    x[gid] = cap * safe_tanh(x[gid] * inv);
}

// Extract one layer's PLE slice from [d_ple * n_layer, n_tok] + RMS-normed proj
kernel void kernel_ple_combine(
    device const float * ple_tok_scaled [[buffer(0)]],
    device const float * ple_proj_all   [[buffer(1)]],
    device const float * proj_norm_w    [[buffer(2)]],
    device float       * out_layer      [[buffer(3)]],
    constant uint4     & dims           [[buffer(4)]], // x=d_ple, y=n_layer, z=layer_idx, w=n_tok
    constant float2    & scalars        [[buffer(5)]], // x=eps, y=inv_sqrt2
    uint tok   [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    uint d_ple = dims.x;
    uint n_layer = dims.y;
    uint l = dims.z;
    if (tok >= dims.w) return;

    threadgroup float partial[8];
    ulong off = (ulong(tok) * ulong(n_layer) + ulong(l)) * ulong(d_ple);
    device const float * pr = ple_proj_all + off;
    device const float * tk = ple_tok_scaled + off;
    device float       * dst = out_layer + ulong(tok) * ulong(d_ple);

    float ss = 0.0f;
    for (uint i = tid; i < d_ple; i += 256) {
        float v = pr[i];
        ss += v * v;
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (sg_id == 0) ? ((lane < 8) ? partial[lane] : 0.0f) : 0.0f;
    total = simd_sum(total);
    if (sg_id == 0 && lane == 0) partial[0] = rsqrt(total / float(d_ple) + scalars.x) * scalars.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = partial[0];
    for (uint i = tid; i < d_ple; i += 256) {
        dst[i] = pr[i] * inv * proj_norm_w[i] + tk[i];
    }
}

// ---------------------------------------------------------------------------
// 8. LoRA delta: tmp = A @ x; y += scale * (B @ tmp)
// ---------------------------------------------------------------------------
struct LoraParams {
    uint d_in;
    uint rank;
    uint d_out;
    uint n_tokens;
    float scale;
};

kernel void kernel_lora_a(
    device const float * A [[buffer(0)]], // [rank, d_in]
    device const float * x [[buffer(1)]], // [n_tokens, d_in]
    device float       * tmp [[buffer(2)]], // [n_tokens, rank]
    constant LoraParams & p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r = gid.x;
    uint t = gid.y;
    if (r >= p.rank || t >= p.n_tokens) return;
    device const float * ar = A + ulong(r) * ulong(p.d_in);
    device const float * xt = x + ulong(t) * ulong(p.d_in);
    float sum = 0.0f;
    for (uint i = lane; i < p.d_in; i += 32) {
        sum += ar[i] * xt[i];
    }
    sum = simd_sum(sum);
    if (lane == 0) tmp[ulong(t) * ulong(p.rank) + r] = sum;
}

kernel void kernel_lora_b_add(
    device const float * B [[buffer(0)]], // [d_out, rank]
    device const float * tmp [[buffer(1)]], // [n_tokens, rank]
    device float       * y [[buffer(2)]], // [n_tokens, d_out]
    constant LoraParams & p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint o = gid.x;
    uint t = gid.y;
    if (o >= p.d_out || t >= p.n_tokens) return;
    device const float * br = B + ulong(o) * ulong(p.rank);
    device const float * tr = tmp + ulong(t) * ulong(p.rank);
    float sum = 0.0f;
    for (uint r = 0; r < p.rank; ++r) {
        sum += br[r] * tr[r];
    }
    y[ulong(t) * ulong(p.d_out) + o] += p.scale * sum;
}
"#;
