//! Pure-Rust zero-heap-allocation sampler + top-K logprobs + pruned `log Z` and full-vocab entropy.
//! Exact 1-to-1 port of `rs_llama_sample_fast` from the former `c_shim.c`.

const RS_LOGZ_CUTOFF: f32 = 20.0;
const K_MAX: usize = 40;

#[allow(clippy::too_many_arguments)]
pub fn sample_fast(
    logits: &[f32],
    temp: f32,
    penalty_freq: f32,
    penalty_present: f32,
    recent_tokens: &[i32],
    seed: u32,
    top_k_logprobs: usize,
    out_top_ids: Option<&mut [i32]>,
    out_top_logprobs: Option<&mut [f32]>,
    out_sampled_logprob: Option<&mut f32>,
    out_full_entropy: Option<&mut f32>,
) -> i32 {
    let n_vocab = logits.len();
    if n_vocab == 0 {
        return 0;
    }

    let k_pool = if temp > 1e-5 {
        K_MAX
    } else if top_k_logprobs > 1 {
        top_k_logprobs.min(K_MAX)
    } else {
        1
    };
    let k_raw = top_k_logprobs.clamp(1, 20);

    // Compact penalty table for last 64 tokens
    let mut pen_ids = [0i32; 64];
    let mut pen_counts = [0i32; 64];
    let mut n_pen = 0usize;
    let has_penalties =
        !recent_tokens.is_empty() && (penalty_freq.abs() > 1e-6 || penalty_present.abs() > 1e-6);
    if has_penalties {
        let start = recent_tokens.len().saturating_sub(64);
        for &tid in &recent_tokens[start..] {
            if let Some(j) = pen_ids[..n_pen].iter().position(|&id| id == tid) {
                pen_counts[j] += 1;
            } else if n_pen < 64 {
                pen_ids[n_pen] = tid;
                pen_counts[n_pen] = 1;
                n_pen += 1;
            }
        }
    }

    let mut top_ids = [0i32; K_MAX];
    let mut top_vals = [f32::NEG_INFINITY; K_MAX];
    let mut raw_ids = [0i32; 20];
    let mut raw_vals = [f32::NEG_INFINITY; 20];

    let mut min_top = f32::NEG_INFINITY;
    let mut min_raw = f32::NEG_INFINITY;

    if !has_penalties {
        let k_scan = k_pool.max(k_raw);
        for (i, &v) in logits.iter().enumerate() {
            if v > min_top {
                let mut pos = k_scan - 1;
                while pos > 0 && v > top_vals[pos - 1] {
                    top_vals[pos] = top_vals[pos - 1];
                    top_ids[pos] = top_ids[pos - 1];
                    pos -= 1;
                }
                top_vals[pos] = v;
                top_ids[pos] = i as i32;
                min_top = top_vals[k_scan - 1];
            }
        }
        raw_ids[..k_raw].copy_from_slice(&top_ids[..k_raw]);
        raw_vals[..k_raw].copy_from_slice(&top_vals[..k_raw]);
    } else {
        for (i, &raw_v) in logits.iter().enumerate() {
            if raw_v > min_raw {
                let mut pos = k_raw - 1;
                while pos > 0 && raw_v > raw_vals[pos - 1] {
                    raw_vals[pos] = raw_vals[pos - 1];
                    raw_ids[pos] = raw_ids[pos - 1];
                    pos -= 1;
                }
                raw_vals[pos] = raw_v;
                raw_ids[pos] = i as i32;
                min_raw = raw_vals[k_raw - 1];
            }
            let mut v = raw_v;
            if v > min_top {
                let iid = i as i32;
                for p in 0..n_pen {
                    if pen_ids[p] == iid {
                        v -= pen_counts[p] as f32 * penalty_freq + penalty_present;
                        break;
                    }
                }
                if v > min_top {
                    let mut pos = k_pool - 1;
                    while pos > 0 && v > top_vals[pos - 1] {
                        top_vals[pos] = top_vals[pos - 1];
                        top_ids[pos] = top_ids[pos - 1];
                        pos -= 1;
                    }
                    top_vals[pos] = v;
                    top_ids[pos] = iid;
                    min_top = top_vals[k_pool - 1];
                }
            }
        }
    }

    let mut sampled_id = top_ids[0];
    if temp > 1e-5 && k_pool > 1 {
        let max_p_logit = top_vals[0];
        let mut raw_p = [0.0f32; K_MAX];
        let mut raw_sum = 0.0f32;
        for i in 0..k_pool {
            let p1 = (top_vals[i] - max_p_logit).exp();
            raw_p[i] = p1;
            raw_sum += p1;
        }
        let mut cum = 0.0f32;
        let mut active_k = 1usize;
        let min_p_thresh = 0.05 * raw_p[0];
        for i in 0..k_pool {
            if i > 0 && raw_p[i] < min_p_thresh {
                active_k = i;
                break;
            }
            cum += raw_p[i] / raw_sum;
            active_k = i + 1;
            if cum >= 0.95 {
                break;
            }
        }
        if active_k > 1 {
            let mut probs = [0.0f32; K_MAX];
            let mut active_sum = 0.0f32;
            for i in 0..active_k {
                let p = ((top_vals[i] - max_p_logit) / temp).exp();
                probs[i] = p;
                active_sum += p;
            }
            let s64 = seed as u64;
            let mut x = (s64 << 32)
                ^ s64.wrapping_mul(0xD6E8_FEB8_6659_FD93)
                ^ 0x9E37_79B9_7F4A_7C15;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let r = ((x >> 40) as f32 / (1u64 << 24) as f32) * active_sum;
            let mut acc = 0.0f32;
            for i in 0..active_k {
                acc += probs[i];
                if r <= acc {
                    sampled_id = top_ids[i];
                    break;
                }
            }
        }
    }

    if top_k_logprobs > 0 {
        let max_l = raw_vals[0];
        let cutoff = max_l - RS_LOGZ_CUTOFF;
        let mut sum_exp = 0.0f64;
        let mut sum_exp_u = 0.0f64;
        for &v in logits {
            if v > cutoff {
                let u = v - max_l;
                let e = u.exp() as f64;
                sum_exp += e;
                sum_exp_u += e * u as f64;
            }
        }
        let log_z = max_l + sum_exp.ln() as f32;
        if let Some(s) = out_sampled_logprob {
            *s = logits[sampled_id as usize] - log_z;
        }
        if let Some(ids) = out_top_ids {
            let n = k_raw.min(ids.len());
            ids[..n].copy_from_slice(&raw_ids[..n]);
        }
        if let Some(lps) = out_top_logprobs {
            let n = k_raw.min(lps.len());
            for i in 0..n {
                lps[i] = raw_vals[i] - log_z;
            }
        }
        if let Some(h) = out_full_entropy {
            *h = (sum_exp.ln() - sum_exp_u / sum_exp) as f32;
        }
    } else {
        if let Some(s) = out_sampled_logprob {
            *s = 0.0;
        }
        if let Some(h) = out_full_entropy {
            *h = 0.0;
        }
    }

    sampled_id
}
