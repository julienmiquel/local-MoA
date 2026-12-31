//! Pure-Rust GGML block dequantization, Q8_0 quantization, and vectorized dot products.
//! Zero dependency on `libggml` or C code.

use half::{bf16, f16};

#[allow(non_camel_case_types)]
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ4_NL = 20,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            15 => Self::Q8_K,
            20 => Self::IQ4_NL,
            23 => Self::IQ4_XS,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            30 => Self::BF16,
            _ => return None,
        })
    }
}

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline]
pub fn block_size(ty: GgmlType) -> usize {
    match ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::F64
        | GgmlType::I8 | GgmlType::I16 | GgmlType::I32 | GgmlType::I64 => 1,
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1
        | GgmlType::Q8_0 | GgmlType::Q8_1 | GgmlType::IQ4_NL => 32,
        GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::Q4_K | GgmlType::Q5_K
        | GgmlType::Q6_K | GgmlType::Q8_K | GgmlType::IQ4_XS => 256,
    }
}

#[inline]
pub fn type_size(ty: GgmlType) -> usize {
    match ty {
        GgmlType::I8 => 1,
        GgmlType::F16 | GgmlType::BF16 | GgmlType::I16 => 2,
        GgmlType::F32 | GgmlType::I32 => 4,
        GgmlType::F64 | GgmlType::I64 => 8,
        GgmlType::Q4_0 => 18,
        GgmlType::Q4_1 => 20,
        GgmlType::Q5_0 => 22,
        GgmlType::Q5_1 => 24,
        GgmlType::Q8_0 => 34,
        GgmlType::Q8_1 => 36,
        GgmlType::IQ4_NL => 18,
        GgmlType::Q2_K => 84,
        GgmlType::Q3_K => 110,
        GgmlType::Q4_K => 144,
        GgmlType::Q5_K => 176,
        GgmlType::Q6_K => 210,
        GgmlType::Q8_K => 292,
        GgmlType::IQ4_XS => 136,
    }
}

#[inline]
pub fn row_size(ty: GgmlType, n_elems: usize) -> Option<usize> {
    let bs = block_size(ty);
    if n_elems % bs != 0 {
        return None;
    }
    (n_elems / bs).checked_mul(type_size(ty))
}

#[inline]
fn read_f16(b: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

#[inline]
fn read_bf16(b: &[u8], off: usize) -> f32 {
    bf16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let sc = (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4);
        let mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (sc, mn)
    }
}

pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), String> {
    let n = dst.len();
    match ty {
        GgmlType::F32 => {
            for (i, c) in src.chunks_exact(4).take(n).enumerate() {
                dst[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, c) in src.chunks_exact(2).take(n).enumerate() {
                dst[i] = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (i, c) in src.chunks_exact(2).take(n).enumerate() {
                dst[i] = bf16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            // Low nibbles -> elems 0..16, high nibbles -> elems 16..32
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = read_f16(blk, 0);
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    out[j] = ((byte & 0x0f) as i32 - 8) as f32 * d;
                    out[j + 16] = ((byte >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (bi, blk) in src.chunks_exact(20).enumerate() {
                let d = read_f16(blk, 0);
                let m = read_f16(blk, 2);
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let byte = blk[4 + j];
                    out[j] = (byte & 0x0f) as f32 * d + m;
                    out[j + 16] = (byte >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (bi, blk) in src.chunks_exact(22).enumerate() {
                let d = read_f16(blk, 0);
                let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let byte = blk[6 + j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = ((byte & 0x0f) as u32 | xh0) as i32 - 16;
                    let x1 = ((byte >> 4) as u32 | xh1) as i32 - 16;
                    out[j] = x0 as f32 * d;
                    out[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (bi, blk) in src.chunks_exact(24).enumerate() {
                let d = read_f16(blk, 0);
                let m = read_f16(blk, 2);
                let qh = u32::from_le_bytes(blk[4..8].try_into().unwrap());
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let byte = blk[8 + j];
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (byte & 0x0f) as u32 | xh0;
                    let x1 = (byte >> 4) as u32 | xh1;
                    out[j] = x0 as f32 * d + m;
                    out[j + 16] = x1 as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (bi, blk) in src.chunks_exact(34).enumerate() {
                let d = read_f16(blk, 0);
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..32 {
                    out[j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::IQ4_NL => {
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = read_f16(blk, 0);
                let out = &mut dst[bi * 32..bi * 32 + 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    out[j] = KVALUES_IQ4NL[(byte & 0x0f) as usize] as f32 * d;
                    out[j + 16] = KVALUES_IQ4NL[(byte >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::Q2_K => {
            for (bi, blk) in src.chunks_exact(84).enumerate() {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = read_f16(blk, 80);
                let dmin = read_f16(blk, 82);
                let out = &mut dst[bi * 256..bi * 256 + 256];
                let mut y = 0;
                let mut is = 0;
                for n in (0..256).step_by(128) {
                    let q = &qs[n / 4..n / 4 + 32];
                    for shift in (0..8).step_by(2) {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[y] = dl * ((q[l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0f) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for l in 0..16 {
                            out[y] = dl * ((q[16 + l] >> shift) & 3) as f32 - ml;
                            y += 1;
                        }
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            for (bi, blk) in src.chunks_exact(110).enumerate() {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = read_f16(blk, 108);
                let mut aux = [0u32; 4];
                aux[0] = u32::from_le_bytes(sc_raw[0..4].try_into().unwrap());
                aux[1] = u32::from_le_bytes(sc_raw[4..8].try_into().unwrap());
                aux[2] = u32::from_le_bytes(sc_raw[8..12].try_into().unwrap());
                let kmask1: u32 = 0x0303_0303;
                let kmask2: u32 = 0x0f0f_0f0f;
                let tmp = aux[2];
                aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
                aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
                aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
                let mut scales = [0i8; 16];
                for i in 0..4 {
                    let b = aux[i].to_le_bytes();
                    for j in 0..4 {
                        scales[i * 4 + j] = b[j] as i8;
                    }
                }
                let out = &mut dst[bi * 256..bi * 256 + 256];
                let mut y = 0;
                let mut is = 0;
                let mut m: u8 = 1;
                for n in (0..256).step_by(128) {
                    let q = &qs[n / 4..n / 4 + 32];
                    for shift in (0..8).step_by(2) {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let v = ((q[l] >> shift) & 3) as i32 - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * v as f32;
                            y += 1;
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let v = ((q[16 + l] >> shift) & 3) as i32 - if (hmask[16 + l] & m) != 0 { 0 } else { 4 };
                            out[y] = dl * v as f32;
                            y += 1;
                        }
                        m = m.wrapping_shl(1);
                    }
                }
            }
        }
        GgmlType::Q4_K => {
            for (bi, blk) in src.chunks_exact(144).enumerate() {
                let d = read_f16(blk, 0);
                let dmin = read_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let out = &mut dst[bi * 256..bi * 256 + 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..j * 32 + 32];
                    let base = j * 64;
                    for l in 0..32 {
                        out[base + l] = d1 * (q[l] & 0x0f) as f32 - min1;
                        out[base + 32 + l] = d2 * (q[l] >> 4) as f32 - min2;
                    }
                }
            }
        }
        GgmlType::Q5_K => {
            for (bi, blk) in src.chunks_exact(176).enumerate() {
                let d = read_f16(blk, 0);
                let dmin = read_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let out = &mut dst[bi * 256..bi * 256 + 256];
                let mut u1: u8 = 1;
                let mut u2: u8 = 2;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..j * 32 + 32];
                    let base = j * 64;
                    for l in 0..32 {
                        let lo = (q[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let hi = (q[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[base + l] = d1 * lo as f32 - min1;
                        out[base + 32 + l] = d2 * hi as f32 - min2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6_K => {
            for (bi, blk) in src.chunks_exact(210).enumerate() {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16(blk, 208);
                let out = &mut dst[bi * 256..bi * 256 + 256];
                for n in 0..2 {
                    let ql = &ql_all[n * 64..n * 64 + 64];
                    let qh = &qh_all[n * 32..n * 32 + 32];
                    let sc = &sc_all[n * 8..n * 8 + 8];
                    let y = &mut out[n * 128..n * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ4_XS => {
            for (bi, blk) in src.chunks_exact(136).enumerate() {
                let d = read_f16(blk, 0);
                let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                let out = &mut dst[bi * 256..bi * 256 + 256];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0f) as u16
                        | (((scales_h >> (2 * ib)) & 3) << 4);
                    let dl = d * (ls as i32 - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let y = &mut out[ib * 32..ib * 32 + 32];
                    for j in 0..16 {
                        y[j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                        y[j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        other => return Err(format!("dequantize_row unsupported type {:?}", other)),
    }
    Ok(())
}

/// Quantizes a slice of `f32` (multiple of 32) into `Q8_0` blocks (34 bytes per 32 floats).
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    for (bi, x) in src.chunks_exact(32).enumerate() {
        let mut amax = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &mut dst[bi * 34..bi * 34 + 34];
        let d_bytes = f16::from_f32(d).to_le_bytes();
        blk[0] = d_bytes[0];
        blk[1] = d_bytes[1];
        for j in 0..32 {
            let q = (x[j] * id).round().clamp(-127.0, 127.0) as i8;
            blk[2 + j] = q as u8;
        }
    }
}

/// Fast CPU dot product between a quantized weight row and an `f32` activation vector.
#[inline]
pub fn vec_dot_f32(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    match ty {
        GgmlType::F32 => {
            let mut sum = 0.0f32;
            for (c, &xv) in src.chunks_exact(4).zip(x.iter()) {
                sum += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * xv;
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for (c, &xv) in src.chunks_exact(2).zip(x.iter()) {
                sum += f16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for (c, &xv) in src.chunks_exact(2).zip(x.iter()) {
                sum += bf16::from_le_bytes([c[0], c[1]]).to_f32() * xv;
            }
            sum
        }
        GgmlType::Q4_0 => {
            let mut acc = 0.0f32;
            for (bi, blk) in src.chunks_exact(18).enumerate() {
                let d = read_f16(blk, 0);
                let xb = &x[bi * 32..bi * 32 + 32];
                let mut sum = 0.0f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    sum += ((byte & 0x0f) as i32 - 8) as f32 * xb[j]
                        + ((byte >> 4) as i32 - 8) as f32 * xb[j + 16];
                }
                acc += d * sum;
            }
            acc
        }
        GgmlType::Q8_0 => {
            let mut acc = 0.0f32;
            for (bi, blk) in src.chunks_exact(34).enumerate() {
                let d = read_f16(blk, 0);
                let xb = &x[bi * 32..bi * 32 + 32];
                let mut sum = 0.0f32;
                for j in 0..32 {
                    sum += (blk[2 + j] as i8) as f32 * xb[j];
                }
                acc += d * sum;
            }
            acc
        }
        GgmlType::Q4_K => {
            let mut acc = 0.0f32;
            for (bi, blk) in src.chunks_exact(144).enumerate() {
                let d = read_f16(blk, 0);
                let dmin = read_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let xb = &x[bi * 256..bi * 256 + 256];
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(2 * j, scales);
                    let (sc2, m2) = get_scale_min_k4(2 * j + 1, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    let q = &qs[j * 32..j * 32 + 32];
                    let x1 = &xb[j * 64..j * 64 + 32];
                    let x2 = &xb[j * 64 + 32..j * 64 + 64];
                    let (mut s1, mut xs1, mut s2, mut xs2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for l in 0..32 {
                        s1 += (q[l] & 0x0f) as f32 * x1[l];
                        xs1 += x1[l];
                        s2 += (q[l] >> 4) as f32 * x2[l];
                        xs2 += x2[l];
                    }
                    acc += d1 * s1 - min1 * xs1 + d2 * s2 - min2 * xs2;
                }
            }
            acc
        }
        GgmlType::Q6_K => {
            let mut acc = 0.0f32;
            for (bi, blk) in src.chunks_exact(210).enumerate() {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16(blk, 208);
                let xb = &x[bi * 256..bi * 256 + 256];
                let mut bsum = 0.0f32;
                for n in 0..2 {
                    let ql = &ql_all[n * 64..n * 64 + 64];
                    let qh = &qh_all[n * 32..n * 32 + 32];
                    let sc = &sc_all[n * 8..n * 8 + 8];
                    let xn = &xb[n * 128..n * 128 + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0f) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        bsum += (sc[is] as i8) as f32 * q1 as f32 * xn[l]
                            + (sc[is + 2] as i8) as f32 * q2 as f32 * xn[l + 32]
                            + (sc[is + 4] as i8) as f32 * q3 as f32 * xn[l + 64]
                            + (sc[is + 6] as i8) as f32 * q4 as f32 * xn[l + 96];
                    }
                }
                acc += d * bsum;
            }
            acc
        }
        other => {
            let mut tmp = vec![0f32; x.len()];
            let _ = dequantize_row(other, src, &mut tmp);
            tmp.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q8_0_roundtrip_and_dot() {
        let src: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.1).collect();
        let mut q = vec![0u8; 68];
        quantize_row_q8_0(&src, &mut q);
        let mut dst = vec![0f32; 64];
        dequantize_row(GgmlType::Q8_0, &q, &mut dst).unwrap();
        let max_err = src
            .iter()
            .zip(dst.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.05, "max_err={}", max_err);
        let dot_ref: f32 = dst.iter().zip(src.iter()).map(|(a, b)| a * b).sum();
        let dot_q = vec_dot_f32(GgmlType::Q8_0, &q, &src);
        assert!((dot_ref - dot_q).abs() < 1e-3);
    }

    #[test]
    fn test_q4_0_nibble_order() {
        let mut blk = [0u8; 18];
        let d = f16::from_f32(1.0).to_le_bytes();
        blk[0] = d[0];
        blk[1] = d[1];
        // byte 0: low=10 (+2), high=3 (-5)
        blk[2] = (3 << 4) | 10;
        let mut dst = [0f32; 32];
        dequantize_row(GgmlType::Q4_0, &blk, &mut dst).unwrap();
        assert_eq!(dst[0], 2.0);
        assert_eq!(dst[16], -5.0);
    }

    #[test]
    fn test_q4_k_and_q6_k_block_sizes() {
        assert_eq!(row_size(GgmlType::Q4_K, 256), Some(144));
        assert_eq!(row_size(GgmlType::Q5_K, 256), Some(176));
        assert_eq!(row_size(GgmlType::Q6_K, 256), Some(210));
        assert_eq!(row_size(GgmlType::Q3_K, 256), Some(110));
        assert_eq!(row_size(GgmlType::IQ4_XS, 256), Some(136));
        assert_eq!(row_size(GgmlType::IQ4_NL, 32), Some(18));
    }
}
