//! Pure-Rust GGUF LoRA adapter loader and control vector representation (`v10` parity).
//! Supports both 2D dense (`<base>.lora_a` `[d_in, r]`, `<base>.lora_b` `[r, d_out]`)
//! and 3D MoE expert LoRAs (`<base>.lora_a` `[d_in, r, n_expert]`, `<base>.lora_b` `[r, d_out, n_expert]`).

use crate::backend::gguf::GgufFile;
use std::collections::HashMap;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct LoraTensor {
    /// Rank `r`.
    pub rank: usize,
    /// Input dim `d_in`.
    pub d_in: usize,
    /// Output dim `d_out`.
    pub d_out: usize,
    /// Number of experts (`1` for 2D tensors, `n_expert` for 3D MoE tensors).
    pub n_expert: usize,
    /// Row-major `A`: `[n_expert, rank, d_in]` (`y_tmp[k] = dot(A[k], x)`).
    pub a: Vec<f32>,
    /// Row-major `B`: `[n_expert, d_out, rank]` (`y[o] += scale * sum_k B[o, k] * y_tmp[k]`).
    pub b: Vec<f32>,
    /// Effective alpha/r multiplier (applied on top of caller's runtime `scale`).
    pub alpha_scale: f32,
}

#[derive(Clone, Debug)]
pub struct LoraAdapter {
    pub path: String,
    pub alpha: f32,
    pub metadata: Vec<(String, String)>,
    /// Map from base tensor name (e.g. `"blk.20.ffn_down.weight"`) -> `LoraTensor`.
    pub tensors: HashMap<String, LoraTensor>,
}

impl LoraAdapter {
    pub fn load_gguf(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let gguf = GgufFile::open(p)?;
        let global_alpha = gguf
            .get_f32("adapter.lora.alpha")
            .or_else(|| gguf.get_f32("general.lora.alpha"))
            .unwrap_or(0.0);

        let mut metadata = Vec::new();
        for (k, v) in &gguf.kv {
            let s = match v {
                crate::backend::gguf::GgufValue::Str(s) => s.clone(),
                crate::backend::gguf::GgufValue::F32(f) => format!("{}", f),
                crate::backend::gguf::GgufValue::F64(f) => format!("{}", f),
                crate::backend::gguf::GgufValue::U32(u) => format!("{}", u),
                crate::backend::gguf::GgufValue::I32(i) => format!("{}", i),
                crate::backend::gguf::GgufValue::U64(u) => format!("{}", u),
                crate::backend::gguf::GgufValue::I64(i) => format!("{}", i),
                crate::backend::gguf::GgufValue::Bool(b) => format!("{}", b),
                _ => continue,
            };
            metadata.push((k.clone(), s));
        }

        // Collect all `.lora_a` / `.lora_b` pairs
        let mut a_names = Vec::new();
        for t in &gguf.tensors {
            if let Some(base) = t.name.strip_suffix(".lora_a") {
                a_names.push(base.to_string());
            }
        }

        let mut tensors = HashMap::new();
        for base in a_names {
            let aname = format!("{}.lora_a", base);
            let bname = format!("{}.lora_b", base);
            let a_info = match gguf.tensor(&aname) {
                Some(i) => i.clone(),
                None => continue,
            };
            let b_info = match gguf.tensor(&bname) {
                Some(i) => i.clone(),
                None => continue,
            };
            let d_in = a_info.ne[0] as usize;
            let rank = a_info.ne[1] as usize;
            let n_expert = a_info.ne[2].max(1) as usize;
            let d_out = b_info.ne[1] as usize;
            if rank == 0 || b_info.ne[0] as usize != rank || b_info.ne[2].max(1) as usize != n_expert {
                return Err(format!(
                    "Incompatible LoRA shapes for {}: A={:?}, B={:?}",
                    base, a_info.ne, b_info.ne
                ));
            }
            let a = gguf.read_tensor_f32(&aname)?;
            let b = gguf.read_tensor_f32(&bname)?;
            let alpha_scale = if global_alpha > 0.0 {
                global_alpha / rank as f32
            } else {
                1.0
            };
            tensors.insert(
                base,
                LoraTensor {
                    rank,
                    d_in,
                    d_out,
                    n_expert,
                    a,
                    b,
                    alpha_scale,
                },
            );
        }

        Ok(Self {
            path: p.to_string_lossy().into_owned(),
            alpha: global_alpha,
            metadata,
            tensors,
        })
    }

    pub fn byte_size(&self) -> u64 {
        self.tensors
            .values()
            .map(|t| ((t.a.len() + t.b.len()) * 4) as u64)
            .sum()
    }
}

#[derive(Clone, Debug)]
pub struct CvecState {
    pub n_embd: usize,
    /// Flat buffer `[n_layer_stored, n_embd]` (layer 1 stored at index 0, matching `llama_set_adapter_cvec`).
    pub data: Vec<f32>,
    pub il_start: i32,
    pub il_end: i32,
}

impl CvecState {
    pub fn slice_for_layer(&self, il: i32) -> Option<&[f32]> {
        if il < 1 || il < self.il_start || il > self.il_end || self.n_embd == 0 {
            return None;
        }
        let idx = (il - 1) as usize;
        let off = idx.checked_mul(self.n_embd)?;
        if off + self.n_embd > self.data.len() {
            return None;
        }
        Some(&self.data[off..off + self.n_embd])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cvec_layer_indexing() {
        let cv = CvecState {
            n_embd: 4,
            data: vec![
                1.0, 2.0, 3.0, 4.0, // layer 1
                5.0, 6.0, 7.0, 8.0, // layer 2
            ],
            il_start: 1,
            il_end: 2,
        };
        assert!(cv.slice_for_layer(0).is_none());
        assert_eq!(cv.slice_for_layer(1), Some(&[1.0, 2.0, 3.0, 4.0][..]));
        assert_eq!(cv.slice_for_layer(2), Some(&[5.0, 6.0, 7.0, 8.0][..]));
        assert!(cv.slice_for_layer(3).is_none());
    }
}
