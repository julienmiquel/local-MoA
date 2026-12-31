//! Pure-Rust model loader, multi-sequence KV cache, Metal GPU + CPU Rayon forward pass
//! for `llama`, `qwen2`, `gemma4` (Dense + PLE + Hybrid SWA + Shared KV), and `gemma4` MoE.
//! Zero dependency on `llama.cpp` or `ggml`.

use crate::backend::gguf::{GgufFile, TensorInfo};
use crate::backend::lora::{CvecState, LoraAdapter};
use crate::backend::metal_kernels::MSL_SOURCE;
use crate::backend::os_sys;
use crate::backend::quant::{self, GgmlType};
use crate::backend::tokenizer::Tokenizer;
use half::f16;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(target_os = "macos")]
use metal::{
    Buffer, CommandQueue, CompileOptions, ComputeCommandEncoderRef, ComputePipelineState, Device,
    MTLResourceOptions, MTLSize,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Gemma4,
}

#[derive(Clone, Debug)]
pub struct ModelHparams {
    pub arch: ModelArch,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub n_ff: usize,
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub n_rot: usize,
    pub n_rot_swa: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub rms_eps: f32,
    pub sliding_window: usize,
    pub shared_kv_layers: usize,
    pub swa_pattern: Vec<bool>,
    pub d_ple: usize,
    pub final_logit_softcap: f32,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub n_ff_exp: usize,
    pub rope_neox: bool,
    pub attn_scale_override: Option<f32>,
    pub v_rms_norm_unweighted: bool,
    pub embed_scale: f32,
}

/// Byte slice reference inside the GGUF `Mmap` (and unified-memory Metal buffer).
#[derive(Clone, Debug)]
pub struct WRef {
    pub abs_offset: usize,
    pub byte_len: usize,
    pub ty: GgmlType,
    pub ne: [u64; 4],
    pub row_bytes: usize,
}

impl From<&TensorInfo> for WRef {
    fn from(info: &TensorInfo) -> Self {
        Self {
            abs_offset: info.abs_offset,
            byte_len: info.byte_len,
            ty: info.ty,
            ne: info.ne,
            row_bytes: info.row_bytes,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub is_swa: bool,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_freq_base: f32,
    /// If `Some(src)`, this layer shares K/V cache with layer `src` (Gemma-4 `shared_kv_layers`).
    pub kv_src_layer: usize,
    pub owns_kv: bool,
    pub kv_slot_idx: Option<usize>,
    pub k_eq_v: bool,

    pub attn_norm: Vec<f32>,
    pub attn_q_name: String,
    pub attn_q: WRef,
    pub attn_q_bias: Option<Vec<f32>>,
    pub attn_q_norm: Option<Vec<f32>>,

    pub attn_k_name: Option<String>,
    pub attn_k: Option<WRef>,
    pub attn_k_bias: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,

    pub attn_v_name: Option<String>,
    pub attn_v: Option<WRef>,
    pub attn_v_bias: Option<Vec<f32>>,

    pub attn_o_name: String,
    pub attn_o: WRef,
    pub post_attention_norm: Option<Vec<f32>>,

    pub ffn_norm: Vec<f32>,
    pub ffn_gate_name: Option<String>,
    pub ffn_gate: Option<WRef>,
    pub ffn_up_name: Option<String>,
    pub ffn_up: Option<WRef>,
    pub ffn_down_name: Option<String>,
    pub ffn_down: Option<WRef>,
    pub post_ffw_norm: Option<Vec<f32>>,
    pub post_ffw_norm_1: Option<Vec<f32>>,
    pub pre_ffw_norm_2: Option<Vec<f32>>,
    pub post_ffw_norm_2: Option<Vec<f32>>,

    // MoE (Gemma-4 26B-A4B)
    pub ffn_gate_inp: Option<Vec<f32>>,
    pub ffn_gate_inp_scale: Option<Vec<f32>>,
    pub exp_probs_b: Option<Vec<f32>>,
    pub ffn_gate_up_exps: Option<WRef>,
    pub ffn_gate_exps: Option<WRef>,
    pub ffn_up_exps: Option<WRef>,
    pub ffn_down_exps_name: Option<String>,
    pub ffn_down_exps: Option<WRef>,

    // Gemma-4 PLE
    pub inp_gate: Option<WRef>,
    pub ple_proj: Option<WRef>,
    pub ple_post_norm: Option<Vec<f32>>,
    pub layer_output_scale: Option<f32>,
}

pub struct KvLayerSpec {
    pub layer_idx: usize,
    pub is_swa: bool,
    pub head_dim: usize,
    pub n_kv_heads: usize,
}

pub struct LoadedWeights {
    pub gguf: Arc<GgufFile>,
    pub tokenizer: Arc<Tokenizer>,
    pub hp: ModelHparams,
    pub token_embd: WRef,
    pub output_weight: WRef,
    pub output_norm: Vec<f32>,
    pub rope_freqs: Option<Vec<f32>>,
    // Gemma-4 PLE globals
    pub per_layer_token_embd: Option<WRef>,
    pub per_layer_model_proj: Option<WRef>,
    pub per_layer_proj_norm: Option<Vec<f32>>,
    pub layers: Vec<LayerWeights>,
    pub kv_specs: Vec<KvLayerSpec>,
    #[cfg(target_os = "macos")]
    pub metal_device: Option<Device>,
    #[cfg(target_os = "macos")]
    pub metal_weights_buf: Option<Buffer>,
    #[cfg(target_os = "macos")]
    pub pipelines: Option<MetalPipelines>,
}

#[cfg(target_os = "macos")]
pub struct MetalPipelines {
    pub queue: CommandQueue,
    pub mul_mat: ComputePipelineState,
    pub get_rows: ComputePipelineState,
    pub rms_norm: ComputePipelineState,
    pub rope: ComputePipelineState,
    pub kv_write_f16: ComputePipelineState,
    pub gqa_attn_f16: ComputePipelineState,
    pub swiglu: ComputePipelineState,
    pub geglu_tanh: ComputePipelineState,
    pub gelu_tanh_mul: ComputePipelineState,
    pub add: ComputePipelineState,
    pub scale_inplace: ComputePipelineState,
    pub add_row_vec: ComputePipelineState,
    pub softcap_tanh: ComputePipelineState,
    pub ple_combine: ComputePipelineState,
    pub lora_a: ComputePipelineState,
    pub lora_b_add: ComputePipelineState,
}

#[cfg(target_os = "macos")]
impl MetalPipelines {
    fn compile(device: &Device) -> Result<Self, String> {
        let opts = CompileOptions::new();
        let lib = device
            .new_library_with_source(MSL_SOURCE, &opts)
            .map_err(|e| format!("Metal MSL compile error: {}", e))?;
        let mk = |name: &str| -> Result<ComputePipelineState, String> {
            let f = lib
                .get_function(name, None)
                .map_err(|e| format!("Metal get_function {}: {}", name, e))?;
            device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| format!("Metal pipeline {}: {}", name, e))
        };
        Ok(Self {
            queue: device.new_command_queue(),
            mul_mat: mk("kernel_mul_mat")?,
            get_rows: mk("kernel_get_rows")?,
            rms_norm: mk("kernel_rms_norm")?,
            rope: mk("kernel_rope")?,
            kv_write_f16: mk("kernel_kv_write_f16")?,
            gqa_attn_f16: mk("kernel_gqa_attn_f16")?,
            swiglu: mk("kernel_swiglu")?,
            geglu_tanh: mk("kernel_geglu_tanh")?,
            gelu_tanh_mul: mk("kernel_gelu_tanh_mul")?,
            add: mk("kernel_add")?,
            scale_inplace: mk("kernel_scale_inplace")?,
            add_row_vec: mk("kernel_add_row_vec")?,
            softcap_tanh: mk("kernel_softcap_tanh")?,
            ple_combine: mk("kernel_ple_combine")?,
            lora_a: mk("kernel_lora_a")?,
            lora_b_add: mk("kernel_lora_b_add")?,
        })
    }
}

// `LoadedWeights` is read-only after construction and safely shared.
unsafe impl Send for LoadedWeights {}
unsafe impl Sync for LoadedWeights {}

impl LoadedWeights {
    pub fn load(path: &str, use_gpu: bool) -> Result<Self, String> {
        os_sys::rs_llama_set_thread_qos();
        let gguf = Arc::new(GgufFile::open(path)?);
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let arch_str = gguf.arch();
        let arch = match arch_str {
            "gemma4" => ModelArch::Gemma4,
            "qwen2" | "qwen2moe" => ModelArch::Qwen2,
            _ => ModelArch::Llama,
        };
        let p = |k: &str| format!("{}.{}", arch_str, k);

        let n_layer = gguf
            .get_u32(&p("block_count"))
            .ok_or_else(|| format!("Missing {}.block_count", arch_str))? as usize;
        let n_embd = gguf
            .get_u32(&p("embedding_length"))
            .ok_or_else(|| format!("Missing {}.embedding_length", arch_str))? as usize;
        let n_ff = gguf
            .get_u32(&p("feed_forward_length"))
            .unwrap_or((n_embd * 4) as u32) as usize;
        let n_head = gguf
            .get_u32(&p("attention.head_count"))
            .ok_or_else(|| format!("Missing {}.attention.head_count", arch_str))? as usize;
        let n_head_kv = gguf
            .get_u32(&p("attention.head_count_kv"))
            .unwrap_or(n_head as u32) as usize;

        let head_dim_default = n_embd / n_head;
        let head_dim = gguf
            .get_u32(&p("attention.key_length"))
            .unwrap_or(head_dim_default as u32) as usize;
        let head_dim_swa = gguf
            .get_u32(&p("attention.key_length_swa"))
            .unwrap_or(head_dim as u32) as usize;
        let n_rot = gguf
            .get_u32(&p("rope.dimension_count"))
            .unwrap_or(head_dim as u32) as usize;
        let n_rot_swa = gguf
            .get_u32(&p("rope.dimension_count_swa"))
            .unwrap_or(head_dim_swa as u32) as usize;
        let rope_freq_base = gguf.get_f32(&p("rope.freq_base")).unwrap_or(10000.0);
        let rope_freq_base_swa = gguf
            .get_f32(&p("rope.freq_base_swa"))
            .unwrap_or(rope_freq_base);
        let rms_eps = gguf
            .get_f32(&p("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);
        let sliding_window = gguf
            .get_u32(&p("attention.sliding_window"))
            .unwrap_or(0) as usize;
        let shared_kv_layers = gguf
            .get_u32(&p("attention.shared_kv_layers"))
            .unwrap_or(0) as usize;
        let d_ple = gguf
            .get_u32(&p("embedding_length_per_layer_input"))
            .unwrap_or(0) as usize;
        let final_logit_softcap = gguf
            .get_f32(&p("final_logit_softcapping"))
            .unwrap_or(0.0);
        let n_expert = gguf.get_u32(&p("expert_count")).unwrap_or(0) as usize;
        let n_expert_used = gguf.get_u32(&p("expert_used_count")).unwrap_or(0) as usize;
        let n_ff_exp = gguf
            .get_u32(&p("expert_feed_forward_length"))
            .unwrap_or(0) as usize;

        let swa_pattern = if let Some(arr) = gguf
            .kv
            .get(&p("attention.sliding_window_pattern"))
            .and_then(|v| v.as_bool_array())
        {
            arr.to_vec()
        } else {
            vec![false; n_layer]
        };

        let token_embd_info = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| "Missing token_embd.weight".to_string())?;
        let token_embd = WRef::from(token_embd_info);
        let n_vocab = token_embd_info.ne[1] as usize;
        let output_weight = gguf
            .tensor("output.weight")
            .map(WRef::from)
            .unwrap_or_else(|| token_embd.clone());
        let output_norm = gguf.read_tensor_f32("output_norm.weight")?;
        let rope_freqs = gguf.read_tensor_f32("rope_freqs.weight").ok();

        let per_layer_token_embd = gguf.tensor("per_layer_token_embd.weight").map(WRef::from);
        let per_layer_model_proj = gguf.tensor("per_layer_model_proj.weight").map(WRef::from);
        let per_layer_proj_norm = gguf.read_tensor_f32("per_layer_proj_norm.weight").ok();

        let (rope_neox, attn_scale_override, v_rms_norm_unweighted, embed_scale) = match arch {
            ModelArch::Llama => (false, None, false, 1.0),
            ModelArch::Qwen2 => (true, None, false, 1.0),
            ModelArch::Gemma4 => (true, Some(1.0), true, (n_embd as f32).sqrt()),
        };

        let hp = ModelHparams {
            arch,
            n_layer,
            n_embd,
            n_vocab,
            n_head,
            n_head_kv,
            n_ff,
            head_dim,
            head_dim_swa,
            n_rot,
            n_rot_swa,
            rope_freq_base,
            rope_freq_base_swa,
            rms_eps,
            sliding_window,
            shared_kv_layers,
            swa_pattern: swa_pattern.clone(),
            d_ple,
            final_logit_softcap,
            n_expert,
            n_expert_used,
            n_ff_exp,
            rope_neox,
            attn_scale_override,
            v_rms_norm_unweighted,
            embed_scale,
        };

        let first_shared_layer = n_layer.saturating_sub(shared_kv_layers);
        let mut last_kv_swa: Option<usize> = None;
        let mut last_kv_full: Option<usize> = None;
        let mut kv_specs = Vec::new();
        let mut layers = Vec::with_capacity(n_layer);

        for l in 0..n_layer {
            let is_swa = swa_pattern.get(l).copied().unwrap_or(false);
            let l_head_dim = if is_swa { head_dim_swa } else { head_dim };
            let l_n_rot = if is_swa { n_rot_swa } else { n_rot };
            let l_rope_base = if is_swa { rope_freq_base_swa } else { rope_freq_base };

            let k_name = format!("blk.{}.attn_k.weight", l);
            let v_name = format!("blk.{}.attn_v.weight", l);
            let has_k_tensor = gguf.tensor(&k_name).is_some();
            let owns_kv = has_k_tensor && l < first_shared_layer;
            let (kv_src_layer, kv_slot_idx) = if owns_kv {
                let slot = kv_specs.len();
                kv_specs.push(KvLayerSpec {
                    layer_idx: l,
                    is_swa,
                    head_dim: l_head_dim,
                    n_kv_heads: n_head_kv,
                });
                if is_swa {
                    last_kv_swa = Some(l);
                } else {
                    last_kv_full = Some(l);
                }
                (l, Some(slot))
            } else {
                let src = if is_swa {
                    last_kv_swa.unwrap_or(0)
                } else {
                    last_kv_full.unwrap_or(0)
                };
                (src, None)
            };

            let q_name = format!("blk.{}.attn_q.weight", l);
            let o_name = format!("blk.{}.attn_output.weight", l);
            let attn_q = WRef::from(
                gguf.tensor(&q_name)
                    .ok_or_else(|| format!("Missing {}", q_name))?,
            );
            let attn_o = WRef::from(
                gguf.tensor(&o_name)
                    .ok_or_else(|| format!("Missing {}", o_name))?,
            );
            let attn_k = gguf.tensor(&k_name).map(WRef::from);
            let attn_v = gguf.tensor(&v_name).map(WRef::from);
            let k_eq_v = owns_kv && attn_v.is_none();

            let ffn_gate_name = format!("blk.{}.ffn_gate.weight", l);
            let ffn_up_name = format!("blk.{}.ffn_up.weight", l);
            let ffn_down_name = format!("blk.{}.ffn_down.weight", l);
            let ffn_down_exps_name = format!("blk.{}.ffn_down_exps.weight", l);

            let ffn_gate = gguf.tensor(&ffn_gate_name).map(WRef::from);
            let ffn_up = gguf.tensor(&ffn_up_name).map(WRef::from);
            let ffn_down = gguf.tensor(&ffn_down_name).map(WRef::from);

            let ffn_gate_inp = gguf
                .read_tensor_f32(&format!("blk.{}.ffn_gate_inp.weight", l))
                .ok();
            let ffn_gate_inp_scale = gguf
                .read_tensor_f32(&format!("blk.{}.ffn_gate_inp.scale", l))
                .ok();
            let exp_probs_b = gguf
                .read_tensor_f32(&format!("blk.{}.exp_probs_b.bias", l))
                .or_else(|_| gguf.read_tensor_f32(&format!("blk.{}.exp_probs_b", l)))
                .ok();
            let ffn_gate_up_exps = gguf
                .tensor(&format!("blk.{}.ffn_gate_up_exps.weight", l))
                .map(WRef::from);
            let ffn_gate_exps = gguf
                .tensor(&format!("blk.{}.ffn_gate_exps.weight", l))
                .map(WRef::from);
            let ffn_up_exps = gguf
                .tensor(&format!("blk.{}.ffn_up_exps.weight", l))
                .map(WRef::from);
            let ffn_down_exps = gguf.tensor(&ffn_down_exps_name).map(WRef::from);

            let layer_output_scale = gguf
                .read_tensor_f32(&format!("blk.{}.layer_output_scale.weight", l))
                .ok()
                .and_then(|v| v.first().copied());

            layers.push(LayerWeights {
                is_swa,
                head_dim: l_head_dim,
                n_rot: l_n_rot,
                rope_freq_base: l_rope_base,
                kv_src_layer,
                owns_kv,
                kv_slot_idx,
                k_eq_v,
                attn_norm: gguf.read_tensor_f32(&format!("blk.{}.attn_norm.weight", l))?,
                attn_q_name: q_name,
                attn_q,
                attn_q_bias: gguf.read_tensor_f32(&format!("blk.{}.attn_q.bias", l)).ok(),
                attn_q_norm: gguf
                    .read_tensor_f32(&format!("blk.{}.attn_q_norm.weight", l))
                    .ok(),
                attn_k_name: if attn_k.is_some() { Some(k_name) } else { None },
                attn_k,
                attn_k_bias: gguf.read_tensor_f32(&format!("blk.{}.attn_k.bias", l)).ok(),
                attn_k_norm: gguf
                    .read_tensor_f32(&format!("blk.{}.attn_k_norm.weight", l))
                    .ok(),
                attn_v_name: if attn_v.is_some() { Some(v_name) } else { None },
                attn_v,
                attn_v_bias: gguf.read_tensor_f32(&format!("blk.{}.attn_v.bias", l)).ok(),
                attn_o_name: o_name,
                attn_o,
                post_attention_norm: gguf
                    .read_tensor_f32(&format!("blk.{}.post_attention_norm.weight", l))
                    .ok(),
                ffn_norm: gguf.read_tensor_f32(&format!("blk.{}.ffn_norm.weight", l))?,
                ffn_gate_name: if ffn_gate.is_some() { Some(ffn_gate_name) } else { None },
                ffn_gate,
                ffn_up_name: if ffn_up.is_some() { Some(ffn_up_name) } else { None },
                ffn_up,
                ffn_down_name: if ffn_down.is_some() { Some(ffn_down_name) } else { None },
                ffn_down,
                post_ffw_norm: gguf
                    .read_tensor_f32(&format!("blk.{}.post_ffw_norm.weight", l))
                    .ok(),
                post_ffw_norm_1: gguf
                    .read_tensor_f32(&format!("blk.{}.post_ffw_norm_1.weight", l))
                    .ok(),
                pre_ffw_norm_2: gguf
                    .read_tensor_f32(&format!("blk.{}.pre_ffw_norm_2.weight", l))
                    .ok(),
                post_ffw_norm_2: gguf
                    .read_tensor_f32(&format!("blk.{}.post_ffw_norm_2.weight", l))
                    .ok(),
                ffn_gate_inp,
                ffn_gate_inp_scale,
                exp_probs_b,
                ffn_gate_up_exps,
                ffn_gate_exps,
                ffn_up_exps,
                ffn_down_exps_name: if ffn_down_exps.is_some() {
                    Some(ffn_down_exps_name)
                } else {
                    None
                },
                ffn_down_exps,
                inp_gate: gguf
                    .tensor(&format!("blk.{}.inp_gate.weight", l))
                    .map(WRef::from),
                ple_proj: gguf
                    .tensor(&format!("blk.{}.proj.weight", l))
                    .map(WRef::from),
                ple_post_norm: gguf
                    .read_tensor_f32(&format!("blk.{}.post_norm.weight", l))
                    .ok(),
                layer_output_scale,
            });
        }

        #[cfg(target_os = "macos")]
        let (metal_device, metal_weights_buf, pipelines) = if use_gpu {
            if let Some(dev) = Device::system_default() {
                match MetalPipelines::compile(&dev) {
                    Ok(pipes) => {
                        let raw = gguf.raw_bytes();
                        let ps = os_sys::page_size() as usize;
                        let ptr = raw.as_ptr() as *mut std::ffi::c_void;
                        // Check page alignment for zero-copy unified memory buffer
                        let wbuf = if (ptr as usize) % ps == 0 {
                            let aligned_len = (raw.len() + ps - 1) & !(ps - 1);
                            let buf = dev.new_buffer_with_bytes_no_copy(
                                ptr,
                                aligned_len as u64,
                                MTLResourceOptions::StorageModeShared,
                                None,
                            );
                            Some(buf)
                        } else {
                            let buf = dev.new_buffer_with_data(
                                ptr,
                                raw.len() as u64,
                                MTLResourceOptions::StorageModeShared,
                            );
                            Some(buf)
                        };
                        (Some(dev), wbuf, Some(pipes))
                    }
                    Err(e) => {
                        eprintln!("[pure-rust] Metal unavailable ({}), falling back to CPU", e);
                        (None, None, None)
                    }
                }
            } else {
                (None, None, None)
            }
        } else {
            (None, None, None)
        };

        Ok(Self {
            gguf,
            tokenizer,
            hp,
            token_embd,
            output_weight,
            output_norm,
            rope_freqs,
            per_layer_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
            kv_specs,
            #[cfg(target_os = "macos")]
            metal_device,
            #[cfg(target_os = "macos")]
            metal_weights_buf,
            #[cfg(target_os = "macos")]
            pipelines,
        })
    }

    pub fn is_swa(&self) -> bool {
        self.hp.sliding_window > 0
    }
}

// ---------------------------------------------------------------------------
// Inference Batch & Context (KV cache, MoE trace, Activations, LoRA/Cvec)
// ---------------------------------------------------------------------------

pub struct InferenceBatch {
    pub tokens: Vec<i32>,
    pub pos: Vec<i32>,
    pub seq_id: Vec<i32>,
    pub want_logits: Vec<bool>,
}

impl InferenceBatch {
    pub fn new(cap: usize) -> Self {
        Self {
            tokens: Vec::with_capacity(cap),
            pos: Vec::with_capacity(cap),
            seq_id: Vec::with_capacity(cap),
            want_logits: Vec::with_capacity(cap),
        }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.pos.clear();
        self.seq_id.clear();
        self.want_logits.clear();
    }

    pub fn add(&mut self, token: i32, pos: i32, seq_id: i32, logits: bool) {
        self.tokens.push(token);
        self.pos.push(pos);
        self.seq_id.push(seq_id);
        self.want_logits.push(logits);
    }
}

pub struct MoeCaptureState {
    pub enabled: bool,
    pub mode: i32,
    pub keep: usize,
    pub n_expert: usize,
    pub n_used: usize,
    /// Per-layer MoE flag.
    pub is_moe: Vec<bool>,
    /// Last decode capture: `(layer_idx, tok_idx)` -> `(ids, probs, sel, entropy)`.
    pub data: HashMap<(usize, usize), (Vec<i32>, Vec<f32>, Vec<i32>, f32)>,
}

pub struct ActCaptureState {
    pub enabled: bool,
    pub layers: Vec<i32>,
    pub want_toks: Vec<i32>,
    /// Captured `(layer, tok_idx) -> Vec<f32>` of length `n_embd`.
    pub data: HashMap<(i32, i32), Vec<f32>>,
}

struct KvLayerBuf {
    is_swa: bool,
    head_dim: usize,
    n_kv_heads: usize,
    /// `[n_seq_max * max_ctx * n_kv_heads * head_dim]` in f16 (shared RAM on Metal!).
    #[cfg(target_os = "macos")]
    k_metal: Option<Buffer>,
    #[cfg(target_os = "macos")]
    v_metal: Option<Buffer>,
    k_cpu: Vec<f16>,
    v_cpu: Vec<f16>,
}

impl KvLayerBuf {
    #[inline]
    fn k_slice_mut(&mut self) -> &mut [f16] {
        #[cfg(target_os = "macos")]
        if let Some(ref b) = self.k_metal {
            let n = b.length() as usize / 2;
            return unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut f16, n) };
        }
        &mut self.k_cpu
    }
    #[inline]
    fn v_slice_mut(&mut self) -> &mut [f16] {
        #[cfg(target_os = "macos")]
        if let Some(ref b) = self.v_metal {
            let n = b.length() as usize / 2;
            return unsafe { std::slice::from_raw_parts_mut(b.contents() as *mut f16, n) };
        }
        &mut self.v_cpu
    }
    #[inline]
    fn k_slice(&self) -> &[f16] {
        #[cfg(target_os = "macos")]
        if let Some(ref b) = self.k_metal {
            let n = b.length() as usize / 2;
            return unsafe { std::slice::from_raw_parts(b.contents() as *const f16, n) };
        }
        &self.k_cpu
    }
    #[inline]
    fn v_slice(&self) -> &[f16] {
        #[cfg(target_os = "macos")]
        if let Some(ref b) = self.v_metal {
            let n = b.length() as usize / 2;
            return unsafe { std::slice::from_raw_parts(b.contents() as *const f16, n) };
        }
        &self.v_cpu
    }
}

pub struct SeqMeta {
    pub pos_min: i32,
    pub pos_max: i32,
}

impl Default for SeqMeta {
    fn default() -> Self {
        Self { pos_min: -1, pos_max: -1 }
    }
}

/// Reusable GPU/CPU scratch buffers inside a context.
#[cfg(target_os = "macos")]
struct MetalScratch {
    tokens: Buffer,
    pos: Buffer,
    seq: Buffer,
    x: Buffer,
    h: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    proj: Buffer,
    ffn_g: Buffer,
    ffn_u: Buffer,
    ffn_act: Buffer,
    ffn_d: Buffer,
    ple_tok: Buffer,
    ple_proj_all: Buffer,
    ple_layer: Buffer,
    ple_gate: Buffer,
    ple_mid: Buffer,
    ple_out: Buffer,
    logits: Buffer,
    lora_tmp: Buffer,
    // Small read-only weight buffers (F32 norms/biases/rope_freqs)
    output_norm: Buffer,
    rope_freqs: Option<Buffer>,
    per_layer_proj_norm: Option<Buffer>,
    layer_norms: Vec<LayerMetalBufs>,
    cap_tokens: usize,
}

#[cfg(target_os = "macos")]
struct LayerMetalBufs {
    attn_norm: Buffer,
    attn_q_bias: Option<Buffer>,
    attn_q_norm: Option<Buffer>,
    attn_k_bias: Option<Buffer>,
    attn_k_norm: Option<Buffer>,
    attn_v_bias: Option<Buffer>,
    post_attention_norm: Option<Buffer>,
    ffn_norm: Buffer,
    post_ffw_norm: Option<Buffer>,
    ple_post_norm: Option<Buffer>,
}

pub struct PureContext {
    pub model: Arc<LoadedWeights>,
    pub n_ctx: usize,
    pub n_batch: usize,
    pub n_seq_max: usize,
    pub seq_meta: Vec<SeqMeta>,
    kv_layers: Vec<KvLayerBuf>,
    pub logits_outputs: HashMap<usize, Vec<f32>>,
    pub last_logits_idx: Option<usize>,
    pub moe: MoeCaptureState,
    pub act: ActCaptureState,
    pub active_loras: Vec<(Arc<LoraAdapter>, f32)>,
    pub cvec: Option<CvecState>,
    #[cfg(target_os = "macos")]
    scratch: Option<MetalScratch>,
}

unsafe impl Send for PureContext {}

#[cfg(target_os = "macos")]
fn mk_buf(dev: &Device, bytes: usize) -> Buffer {
    dev.new_buffer(bytes.max(16) as u64, MTLResourceOptions::StorageModeShared)
}

#[cfg(target_os = "macos")]
fn mk_f32_buf(dev: &Device, data: &[f32]) -> Buffer {
    dev.new_buffer_with_data(
        data.as_ptr() as *const std::ffi::c_void,
        (data.len() * 4).max(4) as u64,
        MTLResourceOptions::StorageModeShared,
    )
}

impl PureContext {
    pub fn new(
        model: Arc<LoadedWeights>,
        n_ctx: usize,
        n_batch: usize,
        n_seq_max: usize,
    ) -> Result<Self, String> {
        let hp = model.hp.clone();
        let max_ctx = n_ctx.max(64);
        let n_seq = n_seq_max.max(1);
        let batch_cap = n_batch.max(1);

        let mut kv_layers = Vec::with_capacity(model.kv_specs.len());
        for sp in &model.kv_specs {
            let elems = n_seq
                .checked_mul(max_ctx)
                .and_then(|x| x.checked_mul(sp.n_kv_heads))
                .and_then(|x| x.checked_mul(sp.head_dim))
                .ok_or_else(|| "KV cache size overflow".to_string())?;
            let bytes = elems * 2;
            #[cfg(target_os = "macos")]
            if let Some(ref dev) = model.metal_device {
                let k_b = mk_buf(dev, bytes);
                let v_b = mk_buf(dev, bytes);
                kv_layers.push(KvLayerBuf {
                    is_swa: sp.is_swa,
                    head_dim: sp.head_dim,
                    n_kv_heads: sp.n_kv_heads,
                    k_metal: Some(k_b),
                    v_metal: Some(v_b),
                    k_cpu: Vec::new(),
                    v_cpu: Vec::new(),
                });
                continue;
            }
            kv_layers.push(KvLayerBuf {
                is_swa: sp.is_swa,
                head_dim: sp.head_dim,
                n_kv_heads: sp.n_kv_heads,
                #[cfg(target_os = "macos")]
                k_metal: None,
                #[cfg(target_os = "macos")]
                v_metal: None,
                k_cpu: vec![f16::ZERO; elems],
                v_cpu: vec![f16::ZERO; elems],
            });
        }

        let max_hdim = hp.head_dim.max(hp.head_dim_swa);
        let max_q_dim = hp.n_head * max_hdim;
        let max_kv_dim = hp.n_head_kv * max_hdim;
        let max_ff = hp.n_ff.max(hp.n_embd);
        let ple_total = hp.d_ple * hp.n_layer;

        #[cfg(target_os = "macos")]
        let scratch = if let Some(ref dev) = model.metal_device {
            let mut layer_norms = Vec::with_capacity(hp.n_layer);
            for lw in &model.layers {
                layer_norms.push(LayerMetalBufs {
                    attn_norm: mk_f32_buf(dev, &lw.attn_norm),
                    attn_q_bias: lw.attn_q_bias.as_deref().map(|d| mk_f32_buf(dev, d)),
                    attn_q_norm: lw.attn_q_norm.as_deref().map(|d| mk_f32_buf(dev, d)),
                    attn_k_bias: lw.attn_k_bias.as_deref().map(|d| mk_f32_buf(dev, d)),
                    attn_k_norm: lw.attn_k_norm.as_deref().map(|d| mk_f32_buf(dev, d)),
                    attn_v_bias: lw.attn_v_bias.as_deref().map(|d| mk_f32_buf(dev, d)),
                    post_attention_norm: lw
                        .post_attention_norm
                        .as_deref()
                        .map(|d| mk_f32_buf(dev, d)),
                    ffn_norm: mk_f32_buf(dev, &lw.ffn_norm),
                    post_ffw_norm: lw.post_ffw_norm.as_deref().map(|d| mk_f32_buf(dev, d)),
                    ple_post_norm: lw.ple_post_norm.as_deref().map(|d| mk_f32_buf(dev, d)),
                });
            }
            Some(MetalScratch {
                tokens: mk_buf(dev, batch_cap * 4),
                pos: mk_buf(dev, batch_cap * 4),
                seq: mk_buf(dev, batch_cap * 4),
                x: mk_buf(dev, batch_cap * hp.n_embd * 4),
                h: mk_buf(dev, batch_cap * hp.n_embd * 4),
                q: mk_buf(dev, batch_cap * max_q_dim * 4),
                k: mk_buf(dev, batch_cap * max_kv_dim * 4),
                v: mk_buf(dev, batch_cap * max_kv_dim * 4),
                attn: mk_buf(dev, batch_cap * max_q_dim * 4),
                proj: mk_buf(dev, batch_cap * hp.n_embd * 4),
                ffn_g: mk_buf(dev, batch_cap * max_ff * 4),
                ffn_u: mk_buf(dev, batch_cap * max_ff * 4),
                ffn_act: mk_buf(dev, batch_cap * max_ff * 4),
                ffn_d: mk_buf(dev, batch_cap * hp.n_embd * 4),
                ple_tok: mk_buf(dev, batch_cap * ple_total.max(1) * 4),
                ple_proj_all: mk_buf(dev, batch_cap * ple_total.max(1) * 4),
                ple_layer: mk_buf(dev, batch_cap * hp.d_ple.max(1) * 4),
                ple_gate: mk_buf(dev, batch_cap * hp.d_ple.max(1) * 4),
                ple_mid: mk_buf(dev, batch_cap * hp.d_ple.max(1) * 4),
                ple_out: mk_buf(dev, batch_cap * hp.n_embd * 4),
                logits: mk_buf(dev, batch_cap.min(64) * hp.n_vocab * 4),
                lora_tmp: mk_buf(dev, batch_cap * 64 * 4),
                output_norm: mk_f32_buf(dev, &model.output_norm),
                rope_freqs: model.rope_freqs.as_deref().map(|d| mk_f32_buf(dev, d)),
                per_layer_proj_norm: model
                    .per_layer_proj_norm
                    .as_deref()
                    .map(|d| mk_f32_buf(dev, d)),
                layer_norms,
                cap_tokens: batch_cap,
            })
        } else {
            None
        };

        let is_moe: Vec<bool> = model
            .layers
            .iter()
            .map(|lw| lw.ffn_gate_inp.is_some())
            .collect();

        Ok(Self {
            model,
            n_ctx: max_ctx,
            n_batch: batch_cap,
            n_seq_max: n_seq,
            seq_meta: (0..n_seq).map(|_| SeqMeta::default()).collect(),
            kv_layers,
            logits_outputs: HashMap::new(),
            last_logits_idx: None,
            moe: MoeCaptureState {
                enabled: false,
                mode: 1,
                keep: 8,
                n_expert: hp.n_expert,
                n_used: hp.n_expert_used,
                is_moe,
                data: HashMap::new(),
            },
            act: ActCaptureState {
                enabled: false,
                layers: Vec::new(),
                want_toks: Vec::new(),
                data: HashMap::new(),
            },
            active_loras: Vec::new(),
            cvec: None,
            #[cfg(target_os = "macos")]
            scratch,
        })
    }

    pub fn kv_seq_rm(&mut self, seq_id: i32, p0: i32, p1: i32) -> bool {
        if seq_id < 0 || seq_id as usize >= self.n_seq_max {
            return false;
        }
        let s = &mut self.seq_meta[seq_id as usize];
        if s.pos_min < 0 {
            return true;
        }
        let end = if p1 < 0 { s.pos_max + 1 } else { p1 };
        if p0 <= s.pos_min && end > s.pos_max {
            s.pos_min = -1;
            s.pos_max = -1;
        } else if end > s.pos_max && p0 <= s.pos_max {
            s.pos_max = p0 - 1;
            if s.pos_max < s.pos_min {
                s.pos_min = -1;
                s.pos_max = -1;
            }
        } else if p0 <= s.pos_min && end > s.pos_min {
            s.pos_min = end;
            if s.pos_min > s.pos_max {
                s.pos_min = -1;
                s.pos_max = -1;
            }
        }
        true
    }

    pub fn kv_pos_min(&self, seq_id: i32) -> i32 {
        self.seq_meta
            .get(seq_id as usize)
            .map(|s| s.pos_min)
            .unwrap_or(-1)
    }

    pub fn kv_pos_max(&self, seq_id: i32) -> i32 {
        self.seq_meta
            .get(seq_id as usize)
            .map(|s| s.pos_max)
            .unwrap_or(-1)
    }

    fn record_seq_pos(&mut self, seq_id: i32, pos: i32) {
        if let Some(s) = self.seq_meta.get_mut(seq_id as usize) {
            if s.pos_min < 0 {
                s.pos_min = pos;
                s.pos_max = pos;
            } else {
                s.pos_min = s.pos_min.min(pos);
                s.pos_max = s.pos_max.max(pos);
            }
        }
    }

    /// Serializes KV cache state for `seq_id` (`flags=0` full, `flags=1` SWA layers only).
    pub fn state_seq_get_size(&self, seq_id: i32, flags: u32) -> usize {
        if seq_id < 0 || seq_id as usize >= self.n_seq_max {
            return 0;
        }
        let meta = &self.seq_meta[seq_id as usize];
        if meta.pos_min < 0 || meta.pos_max < meta.pos_min {
            return 0;
        }
        let partial_only = (flags & 1) != 0;
        let n_pos = (meta.pos_max - meta.pos_min + 1) as usize;
        // Header: magic(4) + flags(4) + pos_min(4) + pos_max(4) + n_layers(4)
        let mut size = 20usize;
        for kv in &self.kv_layers {
            if partial_only && !kv.is_swa {
                continue;
            }
            let row_bytes = kv.n_kv_heads * kv.head_dim * 2;
            size += 4 + n_pos * row_bytes * 2;
        }
        size
    }

    pub fn state_seq_get_data(&self, dst: &mut [u8], seq_id: i32, flags: u32) -> usize {
        let need = self.state_seq_get_size(seq_id, flags);
        if need == 0 || dst.len() < need {
            return 0;
        }
        let meta = &self.seq_meta[seq_id as usize];
        let partial_only = (flags & 1) != 0;
        let p0 = meta.pos_min as usize;
        let p1 = meta.pos_max as usize;
        let n_pos = p1 - p0 + 1;
        let n_layers = self
            .kv_layers
            .iter()
            .filter(|kv| !partial_only || kv.is_swa)
            .count() as u32;

        let mut cur = 0usize;
        dst[cur..cur + 4].copy_from_slice(b"RSKV");
        cur += 4;
        dst[cur..cur + 4].copy_from_slice(&flags.to_le_bytes());
        cur += 4;
        dst[cur..cur + 4].copy_from_slice(&meta.pos_min.to_le_bytes());
        cur += 4;
        dst[cur..cur + 4].copy_from_slice(&meta.pos_max.to_le_bytes());
        cur += 4;
        dst[cur..cur + 4].copy_from_slice(&n_layers.to_le_bytes());
        cur += 4;

        for (li, kv) in self.kv_layers.iter().enumerate() {
            if partial_only && !kv.is_swa {
                continue;
            }
            dst[cur..cur + 4].copy_from_slice(&(li as u32).to_le_bytes());
            cur += 4;
            let row_elems = kv.n_kv_heads * kv.head_dim;
            let seq_off = seq_id as usize * self.n_ctx * row_elems;
            let ks = kv.k_slice();
            let vs = kv.v_slice();
            let bytes_n = n_pos * row_elems * 2;
            let k_src = &ks[seq_off + p0 * row_elems..seq_off + p0 * row_elems + n_pos * row_elems];
            let v_src = &vs[seq_off + p0 * row_elems..seq_off + p0 * row_elems + n_pos * row_elems];
            let k_bytes = unsafe {
                std::slice::from_raw_parts(k_src.as_ptr() as *const u8, bytes_n)
            };
            let v_bytes = unsafe {
                std::slice::from_raw_parts(v_src.as_ptr() as *const u8, bytes_n)
            };
            dst[cur..cur + bytes_n].copy_from_slice(k_bytes);
            cur += bytes_n;
            dst[cur..cur + bytes_n].copy_from_slice(v_bytes);
            cur += bytes_n;
        }
        cur
    }

    pub fn state_seq_set_data(&mut self, src: &[u8], seq_id: i32, _flags: u32) -> usize {
        if src.len() < 20 || &src[0..4] != b"RSKV" || seq_id < 0 || seq_id as usize >= self.n_seq_max {
            return 0;
        }
        let pos_min = i32::from_le_bytes(src[8..12].try_into().unwrap());
        let pos_max = i32::from_le_bytes(src[12..16].try_into().unwrap());
        let n_layers = u32::from_le_bytes(src[16..20].try_into().unwrap()) as usize;
        if pos_min < 0 || pos_max < pos_min || pos_max as usize >= self.n_ctx {
            return 0;
        }
        let p0 = pos_min as usize;
        let n_pos = (pos_max - pos_min + 1) as usize;
        let mut cur = 20usize;
        for _ in 0..n_layers {
            if cur + 4 > src.len() {
                return 0;
            }
            let li = u32::from_le_bytes(src[cur..cur + 4].try_into().unwrap()) as usize;
            cur += 4;
            let kv = match self.kv_layers.get_mut(li) {
                Some(k) => k,
                None => return 0,
            };
            let row_elems = kv.n_kv_heads * kv.head_dim;
            let bytes_n = n_pos * row_elems * 2;
            if cur + bytes_n * 2 > src.len() {
                return 0;
            }
            let seq_off = seq_id as usize * self.n_ctx * row_elems;
            let start = seq_off + p0 * row_elems;
            let k_dst = kv.k_slice_mut();
            let k_dst_b = unsafe {
                std::slice::from_raw_parts_mut(k_dst[start..].as_mut_ptr() as *mut u8, bytes_n)
            };
            k_dst_b.copy_from_slice(&src[cur..cur + bytes_n]);
            cur += bytes_n;
            let v_dst = kv.v_slice_mut();
            let v_dst_b = unsafe {
                std::slice::from_raw_parts_mut(v_dst[start..].as_mut_ptr() as *mut u8, bytes_n)
            };
            v_dst_b.copy_from_slice(&src[cur..cur + bytes_n]);
            cur += bytes_n;
        }
        let s = &mut self.seq_meta[seq_id as usize];
        s.pos_min = pos_min;
        s.pos_max = pos_max;
        cur
    }

    pub fn logits_at(&self, idx: i32) -> Option<&[f32]> {
        let key = if idx < 0 {
            self.last_logits_idx?
        } else {
            idx as usize
        };
        self.logits_outputs.get(&key).map(|v| v.as_slice())
    }

    pub fn decode(&mut self, batch: &InferenceBatch) -> Result<(), String> {
        let n_tok = batch.tokens.len();
        if n_tok == 0 {
            return Ok(());
        }
        self.logits_outputs.clear();
        self.last_logits_idx = None;
        self.moe.data.clear();
        self.act.data.clear();

        let has_moe = self.model.hp.n_expert > 0;
        let has_cvec = self.cvec.is_some();
        let has_act = self.act.enabled && !self.act.want_toks.is_empty();
        let has_lora = !self.active_loras.is_empty();

        // Record sequence positions for KV tracking
        for i in 0..n_tok {
            self.record_seq_pos(batch.seq_id[i], batch.pos[i]);
        }

        // Fast Metal GPU path (no MoE expert branch)
        #[cfg(target_os = "macos")]
        if !has_moe
            && !has_cvec
            && !has_act
            && !has_lora
            && self.scratch.is_some()
            && self.model.pipelines.is_some()
            && self.model.metal_weights_buf.is_some()
            && n_tok <= self.n_batch
        {
            return self.decode_metal(batch);
        }

        // Full CPU Rayon path (supports MoE, LoRA 2D/3D, Cvec, Activations, and non-Metal platforms)
        self.decode_cpu(batch)
    }

    #[cfg(target_os = "macos")]
    fn decode_metal(&mut self, batch: &InferenceBatch) -> Result<(), String> {
        let n_tok = batch.tokens.len();
        let model = self.model.clone();
        let hp = &model.hp;
        let pipes = model.pipelines.as_ref().unwrap();
        let wbuf = model.metal_weights_buf.as_ref().unwrap();
        let sc = self.scratch.as_mut().unwrap();

        // Write input tokens, pos, seq_id directly into unified memory shared buffers
        unsafe {
            let t_ptr = sc.tokens.contents() as *mut i32;
            let p_ptr = sc.pos.contents() as *mut i32;
            let s_ptr = sc.seq.contents() as *mut i32;
            for i in 0..n_tok {
                *t_ptr.add(i) = batch.tokens[i];
                *p_ptr.add(i) = batch.pos[i];
                *s_ptr.add(i) = batch.seq_id[i];
            }
        }

        #[repr(C)]
        struct MatMulParams {
            qtype: u32,
            n_cols: u32,
            n_rows: u32,
            n_tokens: u32,
            has_bias: u32,
            add_to_out: u32,
        }
        #[repr(C)]
        struct GetRowsParams {
            qtype: u32,
            n_cols: u32,
            n_tokens: u32,
            scale: f32,
        }
        #[repr(C)]
        struct RmsNormParams {
            dim: u32,
            has_weight: u32,
            eps: f32,
            extra_scale: f32,
        }
        #[repr(C)]
        struct RopeParams {
            head_dim: u32,
            n_heads: u32,
            n_rot: u32,
            mode: u32,
            has_freq_scale: u32,
            freq_base: f32,
        }
        #[repr(C)]
        struct KvWriteParams {
            head_dim: u32,
            n_kv_heads: u32,
            max_ctx: u32,
            n_tokens: u32,
        }
        #[repr(C)]
        struct AttnParams {
            head_dim: u32,
            n_heads: u32,
            n_kv_heads: u32,
            max_ctx: u32,
            n_tokens: u32,
            sliding_window: u32,
            scale: f32,
        }

        let encode_mm = |enc: &ComputeCommandEncoderRef,
                         w: &WRef,
                         x_buf: &Buffer,
                         out_buf: &Buffer,
                         bias_buf: Option<&Buffer>,
                         n_tok_local: usize,
                         x_off_bytes: u64,
                         out_off_bytes: u64| {
            let n_cols = w.ne[0] as u32;
            let n_rows = w.ne[1] as u32;
            let p = MatMulParams {
                qtype: w.ty as u32,
                n_cols,
                n_rows,
                n_tokens: n_tok_local as u32,
                has_bias: if bias_buf.is_some() { 1 } else { 0 },
                add_to_out: 0,
            };
            enc.set_compute_pipeline_state(&pipes.mul_mat);
            enc.set_buffer(0, Some(wbuf), w.abs_offset as u64);
            enc.set_buffer(1, Some(x_buf), x_off_bytes);
            enc.set_buffer(2, Some(out_buf), out_off_bytes);
            enc.set_buffer(3, Some(bias_buf.unwrap_or(&sc.h)), 0);
            enc.set_bytes(4, std::mem::size_of::<MatMulParams>() as u64, &p as *const _ as *const _);
            let gx = (n_rows as u64 + 3) / 4;
            let gy = (n_tok_local as u64 + 3) / 4;
            enc.dispatch_thread_groups(MTLSize::new(gx, gy, 1), MTLSize::new(128, 1, 1));
        };

        let encode_rms = |enc: &ComputeCommandEncoderRef,
                          x_buf: &Buffer,
                          w_buf: Option<&Buffer>,
                          out_buf: &Buffer,
                          dim: u32,
                          n_rows: u32,
                          eps: f32,
                          extra_scale: f32| {
            let p = RmsNormParams {
                dim,
                has_weight: if w_buf.is_some() { 1 } else { 0 },
                eps,
                extra_scale,
            };
            enc.set_compute_pipeline_state(&pipes.rms_norm);
            enc.set_buffer(0, Some(x_buf), 0);
            enc.set_buffer(1, Some(w_buf.unwrap_or(&sc.h)), 0);
            enc.set_buffer(2, Some(out_buf), 0);
            enc.set_bytes(3, std::mem::size_of::<RmsNormParams>() as u64, &p as *const _ as *const _);
            enc.dispatch_thread_groups(MTLSize::new(n_rows as u64, 1, 1), MTLSize::new(256, 1, 1));
        };

        let encode_elem = |enc: &ComputeCommandEncoderRef,
                           pipe: &ComputePipelineState,
                           a: &Buffer,
                           b: &Buffer,
                           out: &Buffer,
                           n: u32| {
            enc.set_compute_pipeline_state(pipe);
            enc.set_buffer(0, Some(a), 0);
            enc.set_buffer(1, Some(b), 0);
            enc.set_buffer(2, Some(out), 0);
            enc.set_bytes(3, 4, &n as *const u32 as *const _);
            let tg = 256u64;
            enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(tg.min(n as u64), 1, 1));
        };

        let kv_layers_ref = &self.kv_layers;
        let max_ctx_u32 = self.n_ctx as u32;
        let logit_indices: Vec<usize> = batch
            .want_logits
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| if w { Some(i) } else { None })
            .collect();

        objc::rc::autoreleasepool(|| {
            let cmd = pipes.queue.new_command_buffer();
            let enc = cmd.new_compute_command_encoder();

            // 1. Embedding lookup
            {
                let p = GetRowsParams {
                    qtype: model.token_embd.ty as u32,
                    n_cols: hp.n_embd as u32,
                    n_tokens: n_tok as u32,
                    scale: hp.embed_scale,
                };
                enc.set_compute_pipeline_state(&pipes.get_rows);
                enc.set_buffer(0, Some(wbuf), model.token_embd.abs_offset as u64);
                enc.set_buffer(1, Some(&sc.tokens), 0);
                enc.set_buffer(2, Some(&sc.x), 0);
                enc.set_bytes(3, std::mem::size_of::<GetRowsParams>() as u64, &p as *const _ as *const _);
                enc.dispatch_threads(
                    MTLSize::new(hp.n_embd as u64, n_tok as u64, 1),
                    MTLSize::new(256.min(hp.n_embd as u64), 1, 1),
                );
            }

            // 2. Gemma-4 PLE global prep
            let has_ple = hp.d_ple > 0
                && model.per_layer_token_embd.is_some()
                && model.per_layer_model_proj.is_some()
                && sc.per_layer_proj_norm.is_some();
            if has_ple {
                let ple_tok_w = model.per_layer_token_embd.as_ref().unwrap();
                let ple_proj_w = model.per_layer_model_proj.as_ref().unwrap();
                let ple_total = (hp.d_ple * hp.n_layer) as u32;
                let p = GetRowsParams {
                    qtype: ple_tok_w.ty as u32,
                    n_cols: ple_total,
                    n_tokens: n_tok as u32,
                    scale: (hp.d_ple as f32 / 2.0).sqrt(),
                };
                enc.set_compute_pipeline_state(&pipes.get_rows);
                enc.set_buffer(0, Some(wbuf), ple_tok_w.abs_offset as u64);
                enc.set_buffer(1, Some(&sc.tokens), 0);
                enc.set_buffer(2, Some(&sc.ple_tok), 0);
                enc.set_bytes(3, std::mem::size_of::<GetRowsParams>() as u64, &p as *const _ as *const _);
                enc.dispatch_threads(
                    MTLSize::new(ple_total as u64, n_tok as u64, 1),
                    MTLSize::new(256, 1, 1),
                );
                encode_mm(enc, ple_proj_w, &sc.x, &sc.ple_proj_all, None, n_tok, 0, 0);
            }

            // 3. Transformer layers
            for (l, lw) in model.layers.iter().enumerate() {
                let ln = &sc.layer_norms[l];
                let hdim = lw.head_dim as u32;
                let n_h = hp.n_head as u32;
                let n_kv = hp.n_head_kv as u32;

                // Attn RMSNorm
                encode_rms(enc, &sc.x, Some(&ln.attn_norm), &sc.h, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);

                // Q projection + optional Q norm + RoPE
                encode_mm(enc, &lw.attn_q, &sc.h, &sc.q, ln.attn_q_bias.as_ref(), n_tok, 0, 0);
                if let Some(ref qn) = ln.attn_q_norm {
                    encode_rms(enc, &sc.q, Some(qn), &sc.q, hdim, (n_tok * hp.n_head) as u32, hp.rms_eps, 1.0);
                }
                let use_rf = !lw.is_swa && sc.rope_freqs.is_some();
                {
                    let rp = RopeParams {
                        head_dim: hdim,
                        n_heads: n_h,
                        n_rot: lw.n_rot as u32,
                        mode: if hp.rope_neox { 1 } else { 0 },
                        has_freq_scale: if use_rf { 1 } else { 0 },
                        freq_base: lw.rope_freq_base,
                    };
                    enc.set_compute_pipeline_state(&pipes.rope);
                    enc.set_buffer(0, Some(&sc.q), 0);
                    enc.set_buffer(1, Some(&sc.pos), 0);
                    enc.set_buffer(2, Some(sc.rope_freqs.as_ref().unwrap_or(&sc.h)), 0);
                    enc.set_bytes(3, std::mem::size_of::<RopeParams>() as u64, &rp as *const _ as *const _);
                    let hr = (lw.n_rot / 2) as u64;
                    enc.dispatch_threads(MTLSize::new(hr, n_h as u64, n_tok as u64), MTLSize::new(hr.min(64), 1, 1));
                }

                // K, V projection + write to KV cache (if this layer owns KV)
                if lw.owns_kv {
                    let kw = lw.attn_k.as_ref().unwrap();
                    let vw = lw.attn_v.as_ref().unwrap_or(kw);
                    encode_mm(enc, kw, &sc.h, &sc.k, ln.attn_k_bias.as_ref(), n_tok, 0, 0);
                    encode_mm(enc, vw, &sc.h, &sc.v, ln.attn_v_bias.as_ref(), n_tok, 0, 0);
                    if let Some(ref kn) = ln.attn_k_norm {
                        encode_rms(enc, &sc.k, Some(kn), &sc.k, hdim, (n_tok * hp.n_head_kv) as u32, hp.rms_eps, 1.0);
                    }
                    if hp.v_rms_norm_unweighted {
                        encode_rms(enc, &sc.v, None, &sc.v, hdim, (n_tok * hp.n_head_kv) as u32, hp.rms_eps, 1.0);
                    }
                    {
                        let rp = RopeParams {
                            head_dim: hdim,
                            n_heads: n_kv,
                            n_rot: lw.n_rot as u32,
                            mode: if hp.rope_neox { 1 } else { 0 },
                            has_freq_scale: if use_rf { 1 } else { 0 },
                            freq_base: lw.rope_freq_base,
                        };
                        enc.set_compute_pipeline_state(&pipes.rope);
                        enc.set_buffer(0, Some(&sc.k), 0);
                        enc.set_buffer(1, Some(&sc.pos), 0);
                        enc.set_buffer(2, Some(sc.rope_freqs.as_ref().unwrap_or(&sc.h)), 0);
                        enc.set_bytes(3, std::mem::size_of::<RopeParams>() as u64, &rp as *const _ as *const _);
                        let hr = (lw.n_rot / 2) as u64;
                        enc.dispatch_threads(MTLSize::new(hr, n_kv as u64, n_tok as u64), MTLSize::new(hr.min(64), 1, 1));
                    }
                    let kv_slot = lw.kv_slot_idx.unwrap();
                    let kvb = &kv_layers_ref[kv_slot];
                    let kwp = KvWriteParams {
                        head_dim: hdim,
                        n_kv_heads: n_kv,
                        max_ctx: max_ctx_u32,
                        n_tokens: n_tok as u32,
                    };
                    enc.set_compute_pipeline_state(&pipes.kv_write_f16);
                    enc.set_buffer(0, Some(&sc.k), 0);
                    enc.set_buffer(1, Some(&sc.v), 0);
                    enc.set_buffer(2, Some(kvb.k_metal.as_ref().unwrap()), 0);
                    enc.set_buffer(3, Some(kvb.v_metal.as_ref().unwrap()), 0);
                    enc.set_buffer(4, Some(&sc.pos), 0);
                    enc.set_buffer(5, Some(&sc.seq), 0);
                    enc.set_bytes(6, std::mem::size_of::<KvWriteParams>() as u64, &kwp as *const _ as *const _);
                    enc.dispatch_threads(
                        MTLSize::new(hdim as u64, n_kv as u64, n_tok as u64),
                        MTLSize::new(64.min(hdim as u64), 1, 1),
                    );
                }

                // Causal GQA Attention (reads own KV or shared KV source layer)
                let src_kv_slot = model.layers[lw.kv_src_layer].kv_slot_idx.unwrap();
                let kvb = &kv_layers_ref[src_kv_slot];
                let scale = hp.attn_scale_override.unwrap_or_else(|| 1.0 / (hdim as f32).sqrt());
                let sw = if lw.is_swa { hp.sliding_window as u32 } else { 0 };
                let ap = AttnParams {
                    head_dim: hdim,
                    n_heads: n_h,
                    n_kv_heads: n_kv,
                    max_ctx: max_ctx_u32,
                    n_tokens: n_tok as u32,
                    sliding_window: sw,
                    scale,
                };
                enc.set_compute_pipeline_state(&pipes.gqa_attn_f16);
                enc.set_buffer(0, Some(&sc.q), 0);
                enc.set_buffer(1, Some(kvb.k_metal.as_ref().unwrap()), 0);
                enc.set_buffer(2, Some(kvb.v_metal.as_ref().unwrap()), 0);
                enc.set_buffer(3, Some(&sc.attn), 0);
                enc.set_buffer(4, Some(&sc.pos), 0);
                enc.set_buffer(5, Some(&sc.seq), 0);
                enc.set_bytes(6, std::mem::size_of::<AttnParams>() as u64, &ap as *const _ as *const _);
                enc.dispatch_thread_groups(
                    MTLSize::new(n_h as u64, n_tok as u64, 1),
                    MTLSize::new(32, 1, 1),
                );

                // Output projection + optional post-attn norm + residual add
                encode_mm(enc, &lw.attn_o, &sc.attn, &sc.proj, None, n_tok, 0, 0);
                if let Some(ref pan) = ln.post_attention_norm {
                    encode_rms(enc, &sc.proj, Some(pan), &sc.proj, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);
                }
                encode_elem(enc, &pipes.add, &sc.x, &sc.proj, &sc.x, (n_tok * hp.n_embd) as u32);

                // FFN block
                encode_rms(enc, &sc.x, Some(&ln.ffn_norm), &sc.h, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);
                let fg = lw.ffn_gate.as_ref().unwrap();
                let fu = lw.ffn_up.as_ref().unwrap();
                let fd = lw.ffn_down.as_ref().unwrap();
                encode_mm(enc, fg, &sc.h, &sc.ffn_g, None, n_tok, 0, 0);
                encode_mm(enc, fu, &sc.h, &sc.ffn_u, None, n_tok, 0, 0);
                let act_pipe = match hp.arch {
                    ModelArch::Gemma4 => &pipes.geglu_tanh,
                    _ => &pipes.swiglu,
                };
                encode_elem(enc, act_pipe, &sc.ffn_g, &sc.ffn_u, &sc.ffn_act, (n_tok * hp.n_ff) as u32);
                encode_mm(enc, fd, &sc.ffn_act, &sc.ffn_d, None, n_tok, 0, 0);
                if let Some(ref pfn) = ln.post_ffw_norm {
                    encode_rms(enc, &sc.ffn_d, Some(pfn), &sc.ffn_d, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);
                }
                encode_elem(enc, &pipes.add, &sc.x, &sc.ffn_d, &sc.x, (n_tok * hp.n_embd) as u32);

                // Gemma-4 PLE post-FFN block
                if has_ple {
                    if let (Some(ref ig), Some(ref pp), Some(ref pn)) =
                        (&lw.inp_gate, &lw.ple_proj, &ln.ple_post_norm)
                    {
                        let dims: [u32; 4] = [hp.d_ple as u32, hp.n_layer as u32, l as u32, n_tok as u32];
                        let scalars: [f32; 2] = [hp.rms_eps * (hp.n_embd as f32), std::f32::consts::FRAC_1_SQRT_2];
                        enc.set_compute_pipeline_state(&pipes.ple_combine);
                        enc.set_buffer(0, Some(&sc.ple_tok), 0);
                        enc.set_buffer(1, Some(&sc.ple_proj_all), 0);
                        enc.set_buffer(2, Some(sc.per_layer_proj_norm.as_ref().unwrap()), 0);
                        enc.set_buffer(3, Some(&sc.ple_layer), 0);
                        enc.set_bytes(4, 16, dims.as_ptr() as *const _);
                        enc.set_bytes(5, 8, scalars.as_ptr() as *const _);
                        enc.dispatch_thread_groups(
                            MTLSize::new(n_tok as u64, 1, 1),
                            MTLSize::new(256, 1, 1),
                        );

                        encode_mm(enc, ig, &sc.x, &sc.ple_gate, None, n_tok, 0, 0);
                        encode_elem(enc, &pipes.gelu_tanh_mul, &sc.ple_gate, &sc.ple_layer, &sc.ple_mid, (n_tok * hp.d_ple) as u32);
                        encode_mm(enc, pp, &sc.ple_mid, &sc.ple_out, None, n_tok, 0, 0);
                        encode_rms(enc, &sc.ple_out, Some(pn), &sc.ple_out, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);
                        encode_elem(enc, &pipes.add, &sc.x, &sc.ple_out, &sc.x, (n_tok * hp.n_embd) as u32);
                    }
                }

                // Layer output scale
                if let Some(los) = lw.layer_output_scale {
                    let n = (n_tok * hp.n_embd) as u32;
                    enc.set_compute_pipeline_state(&pipes.scale_inplace);
                    enc.set_buffer(0, Some(&sc.x), 0);
                    enc.set_bytes(1, 4, &los as *const f32 as *const _);
                    enc.set_bytes(2, 4, &n as *const u32 as *const _);
                    enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(256.min(n as u64), 1, 1));
                }
            }

            // 4. Final RMSNorm + LM Head ONLY for tokens requesting logits
            if !logit_indices.is_empty() {
                encode_rms(enc, &sc.x, Some(&sc.output_norm), &sc.h, hp.n_embd as u32, n_tok as u32, hp.rms_eps, 1.0);
                for (out_i, &tok_i) in logit_indices.iter().enumerate() {
                    if out_i >= 64 {
                        break;
                    }
                    let x_off = (tok_i * hp.n_embd * 4) as u64;
                    let o_off = (out_i * hp.n_vocab * 4) as u64;
                    encode_mm(enc, &model.output_weight, &sc.h, &sc.logits, None, 1, x_off, o_off);
                }
                if hp.final_logit_softcap > 0.0 {
                    let cap = hp.final_logit_softcap;
                    let n = (logit_indices.len().min(64) * hp.n_vocab) as u32;
                    enc.set_compute_pipeline_state(&pipes.softcap_tanh);
                    enc.set_buffer(0, Some(&sc.logits), 0);
                    enc.set_bytes(1, 4, &cap as *const f32 as *const _);
                    enc.set_bytes(2, 4, &n as *const u32 as *const _);
                    enc.dispatch_threads(MTLSize::new(n as u64, 1, 1), MTLSize::new(256, 1, 1));
                }
            }

            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
        });

        // Copy requested logits from unified memory shared buffer, keyed by batch token index `tok_i`.
        let n_out = logit_indices.len().min(64);
        if n_out > 0 {
            let l_ptr = sc.logits.contents() as *const f32;
            self.logits_outputs.reserve(n_out);
            for (i, &tok_i) in logit_indices.iter().take(n_out).enumerate() {
                let slice = unsafe { std::slice::from_raw_parts(l_ptr.add(i * hp.n_vocab), hp.n_vocab) };
                self.logits_outputs.insert(tok_i, slice.to_vec());
                self.last_logits_idx = Some(tok_i);
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Full CPU Rayon path (supports Gemma-4 MoE, LoRA 2D/3D, Cvec, ActCap)
    // -----------------------------------------------------------------------
    fn matvec_cpu(
        raw: &[u8],
        w: &WRef,
        x: &[f32],
        out: &mut [f32],
        bias: Option<&[f32]>,
        loras: &[(Arc<LoraAdapter>, f32)],
        tensor_name: &str,
    ) {
        use rayon::prelude::*;
        let n_cols = w.ne[0] as usize;
        let n_rows = w.ne[1] as usize;
        let wdata = &raw[w.abs_offset..w.abs_offset + w.byte_len];
        let rb = w.row_bytes;
        let ty = w.ty;
        out[..n_rows].par_iter_mut().enumerate().for_each(|(r, o)| {
            let row = &wdata[r * rb..(r + 1) * rb];
            let v = quant::vec_dot_f32(ty, row, &x[..n_cols]);
            *o = v + bias.map(|b| b[r]).unwrap_or(0.0);
        });
        for (ad, scale) in loras {
            if *scale == 0.0 {
                continue;
            }
            if let Some(lt) = ad.tensors.get(tensor_name) {
                if lt.n_expert == 1 && lt.d_in == n_cols && lt.d_out == n_rows {
                    let eff = *scale * lt.alpha_scale;
                    let mut tmp = vec![0.0f32; lt.rank];
                    for r in 0..lt.rank {
                        let ar = &lt.a[r * lt.d_in..(r + 1) * lt.d_in];
                        tmp[r] = ar.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                    }
                    for o in 0..lt.d_out {
                        let br = &lt.b[o * lt.rank..(o + 1) * lt.rank];
                        let d: f32 = br.iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
                        out[o] += eff * d;
                    }
                }
            }
        }
    }

    fn rms_norm_cpu(x: &[f32], w: Option<&[f32]>, eps: f32, extra_scale: f32, out: &mut [f32]) {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let inv = (1.0 / (ss / x.len() as f32 + eps).sqrt()) * extra_scale;
        if let Some(wt) = w {
            for i in 0..x.len() {
                out[i] = x[i] * inv * wt[i];
            }
        } else {
            for i in 0..x.len() {
                out[i] = x[i] * inv;
            }
        }
    }

    fn rope_cpu(
        x: &mut [f32],
        head_dim: usize,
        n_heads: usize,
        n_rot: usize,
        pos: i32,
        freq_base: f32,
        neox: bool,
        rope_freqs: Option<&[f32]>,
    ) {
        let half = n_rot / 2;
        for h in 0..n_heads {
            let base = h * head_dim;
            for i in 0..half {
                let fs = rope_freqs.map(|rf| rf[i]).unwrap_or(1.0);
                let theta = if fs < 1e20 {
                    (pos as f32 / fs) * freq_base.powf(-2.0 * i as f32 / n_rot as f32)
                } else {
                    0.0
                };
                let (st, ct) = theta.sin_cos();
                let (i0, i1) = if neox {
                    (base + i, base + i + half)
                } else {
                    (base + 2 * i, base + 2 * i + 1)
                };
                let x0 = x[i0];
                let x1 = x[i1];
                x[i0] = x0 * ct - x1 * st;
                x[i1] = x0 * st + x1 * ct;
            }
        }
    }

    #[inline]
    fn gelu_tanh(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.7978845608f32 * (x + 0.044715 * x * x * x)).tanh())
    }

    fn decode_cpu(&mut self, batch: &InferenceBatch) -> Result<(), String> {
        let model = self.model.clone();
        let hp = &model.hp;
        let raw = model.gguf.raw_bytes();
        let n_tok = batch.tokens.len();
        let max_ctx = self.n_ctx;

        for t in 0..n_tok {
            let tok = batch.tokens[t];
            let pos = batch.pos[t];
            let seq = batch.seq_id[t] as usize;
            let mut x = vec![0.0f32; hp.n_embd];
            {
                let r = tok.max(0) as usize;
                let e = &model.token_embd;
                let src = &raw[e.abs_offset + r * e.row_bytes..e.abs_offset + (r + 1) * e.row_bytes];
                quant::dequantize_row(e.ty, src, &mut x)?;
                if hp.embed_scale != 1.0 {
                    for v in &mut x {
                        *v *= hp.embed_scale;
                    }
                }
            }

            // Gemma-4 PLE global prep
            let ple_inp: Option<Vec<f32>> = if hp.d_ple > 0 {
                if let (Some(ref pt), Some(ref pm), Some(ref pn)) = (
                    &model.per_layer_token_embd,
                    &model.per_layer_model_proj,
                    &model.per_layer_proj_norm,
                ) {
                    let ple_total = hp.d_ple * hp.n_layer;
                    let mut ptok = vec![0.0f32; ple_total];
                    let r = tok.max(0) as usize;
                    let src = &raw[pt.abs_offset + r * pt.row_bytes..pt.abs_offset + (r + 1) * pt.row_bytes];
                    quant::dequantize_row(pt.ty, src, &mut ptok)?;
                    let tk_scale = (hp.d_ple as f32 / 2.0).sqrt();
                    let mut pproj = vec![0.0f32; ple_total];
                    Self::matvec_cpu(raw, pm, &x, &mut pproj, None, &[], "per_layer_model_proj.weight");
                    let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
                    let mut combined = vec![0.0f32; ple_total];
                    for l in 0..hp.n_layer {
                        let lo = l * hp.d_ple;
                        Self::rms_norm_cpu(
                            &pproj[lo..lo + hp.d_ple],
                            Some(pn),
                            hp.rms_eps * (hp.n_embd as f32),
                            inv_s2,
                            &mut combined[lo..lo + hp.d_ple],
                        );
                        for i in 0..hp.d_ple {
                            combined[lo + i] += ptok[lo + i] * tk_scale;
                        }
                    }
                    Some(combined)
                } else {
                    None
                }
            } else {
                None
            };

            for (l, lw) in model.layers.iter().enumerate() {
                let hdim = lw.head_dim;
                let n_h = hp.n_head;
                let n_kv = hp.n_head_kv;
                let mut h = vec![0.0f32; hp.n_embd];
                Self::rms_norm_cpu(&x, Some(&lw.attn_norm), hp.rms_eps, 1.0, &mut h);

                let mut q = vec![0.0f32; n_h * hdim];
                Self::matvec_cpu(raw, &lw.attn_q, &h, &mut q, lw.attn_q_bias.as_deref(), &self.active_loras, &lw.attn_q_name);
                if let Some(ref qn) = lw.attn_q_norm {
                    for hi in 0..n_h {
                        let mut tmp = vec![0.0f32; hdim];
                        Self::rms_norm_cpu(&q[hi * hdim..(hi + 1) * hdim], Some(qn), hp.rms_eps, 1.0, &mut tmp);
                        q[hi * hdim..(hi + 1) * hdim].copy_from_slice(&tmp);
                    }
                }
                let rf = if lw.is_swa { None } else { model.rope_freqs.as_deref() };
                Self::rope_cpu(&mut q, hdim, n_h, lw.n_rot, pos, lw.rope_freq_base, hp.rope_neox, rf);

                if lw.owns_kv {
                    let kw = lw.attn_k.as_ref().unwrap();
                    let mut k_raw = vec![0.0f32; n_kv * hdim];
                    Self::matvec_cpu(raw, kw, &h, &mut k_raw, lw.attn_k_bias.as_deref(), &self.active_loras, lw.attn_k_name.as_deref().unwrap_or(""));
                    let mut v = if lw.k_eq_v {
                        k_raw.clone()
                    } else {
                        let vw = lw.attn_v.as_ref().unwrap();
                        let mut vv = vec![0.0f32; n_kv * hdim];
                        Self::matvec_cpu(raw, vw, &h, &mut vv, lw.attn_v_bias.as_deref(), &self.active_loras, lw.attn_v_name.as_deref().unwrap_or(""));
                        vv
                    };
                    if let Some(ref kn) = lw.attn_k_norm {
                        for hi in 0..n_kv {
                            let mut tmp = vec![0.0f32; hdim];
                            Self::rms_norm_cpu(&k_raw[hi * hdim..(hi + 1) * hdim], Some(kn), hp.rms_eps, 1.0, &mut tmp);
                            k_raw[hi * hdim..(hi + 1) * hdim].copy_from_slice(&tmp);
                        }
                    }
                    if hp.v_rms_norm_unweighted {
                        for hi in 0..n_kv {
                            let mut tmp = vec![0.0f32; hdim];
                            Self::rms_norm_cpu(&v[hi * hdim..(hi + 1) * hdim], None, hp.rms_eps, 1.0, &mut tmp);
                            v[hi * hdim..(hi + 1) * hdim].copy_from_slice(&tmp);
                        }
                    }
                    Self::rope_cpu(&mut k_raw, hdim, n_kv, lw.n_rot, pos, lw.rope_freq_base, hp.rope_neox, rf);

                    let kv_slot = lw.kv_slot_idx.unwrap();
                    let kvb = &mut self.kv_layers[kv_slot];
                    let row_elems = n_kv * hdim;
                    let off = (seq * max_ctx + pos as usize) * row_elems;
                    let ks = kvb.k_slice_mut();
                    for i in 0..row_elems {
                        ks[off + i] = f16::from_f32(k_raw[i]);
                    }
                    let vs = kvb.v_slice_mut();
                    for i in 0..row_elems {
                        vs[off + i] = f16::from_f32(v[i]);
                    }
                }

                // GQA attention
                let src_kv_slot = model.layers[lw.kv_src_layer].kv_slot_idx.unwrap();
                let kvb = &self.kv_layers[src_kv_slot];
                let ks = kvb.k_slice();
                let vs = kvb.v_slice();
                let scale = hp.attn_scale_override.unwrap_or_else(|| 1.0 / (hdim as f32).sqrt());
                let start_p = if lw.is_swa && pos >= hp.sliding_window as i32 {
                    pos - hp.sliding_window as i32 + 1
                } else {
                    0
                };
                let n_rep = n_h / n_kv;
                let mut attn_out = vec![0.0f32; n_h * hdim];
                let row_elems = n_kv * hdim;
                let seq_off = seq * max_ctx * row_elems;
                for qh in 0..n_h {
                    let kvh = qh / n_rep;
                    let qv = &q[qh * hdim..(qh + 1) * hdim];
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0f32;
                    let out_h = &mut attn_out[qh * hdim..(qh + 1) * hdim];
                    for p in start_p..=pos {
                        let ptr = seq_off + (p as usize) * row_elems + kvh * hdim;
                        let mut dot = 0.0f32;
                        for d in 0..hdim {
                            dot += qv[d] * ks[ptr + d].to_f32();
                        }
                        let s = dot * scale;
                        let m_new = m_max.max(s);
                        let alpha = if m_max.is_infinite() { 0.0 } else { (m_max - m_new).exp() };
                        let beta = (s - m_new).exp();
                        l_sum = l_sum * alpha + beta;
                        for d in 0..hdim {
                            out_h[d] = out_h[d] * alpha + beta * vs[ptr + d].to_f32();
                        }
                        m_max = m_new;
                    }
                    if l_sum > 0.0 {
                        let inv = 1.0 / l_sum;
                        for d in 0..hdim {
                            out_h[d] *= inv;
                        }
                    }
                }

                let mut proj = vec![0.0f32; hp.n_embd];
                Self::matvec_cpu(raw, &lw.attn_o, &attn_out, &mut proj, None, &self.active_loras, &lw.attn_o_name);
                if let Some(ref pan) = lw.post_attention_norm {
                    let mut tmp = vec![0.0f32; hp.n_embd];
                    Self::rms_norm_cpu(&proj, Some(pan), hp.rms_eps, 1.0, &mut tmp);
                    proj = tmp;
                }
                for i in 0..hp.n_embd {
                    x[i] += proj[i];
                }

                // FFN / MoE block
                let mut ffn_out = vec![0.0f32; hp.n_embd];
                if let Some(ref gate_inp) = lw.ffn_gate_inp {
                    // Parallel Dense MLP + MoE branch (Gemma-4 26B-A4B)
                    let mut mlp_out = vec![0.0f32; hp.n_embd];
                    if let (Some(ref fg), Some(ref fu), Some(ref fd)) = (&lw.ffn_gate, &lw.ffn_up, &lw.ffn_down) {
                        let mut h1 = vec![0.0f32; hp.n_embd];
                        Self::rms_norm_cpu(&x, Some(&lw.ffn_norm), hp.rms_eps, 1.0, &mut h1);
                        let mut g = vec![0.0f32; fg.ne[1] as usize];
                        let mut u = vec![0.0f32; fu.ne[1] as usize];
                        Self::matvec_cpu(raw, fg, &h1, &mut g, None, &[], "");
                        Self::matvec_cpu(raw, fu, &h1, &mut u, None, &[], "");
                        for i in 0..g.len() {
                            g[i] = Self::gelu_tanh(g[i]) * u[i];
                        }
                        Self::matvec_cpu(raw, fd, &g, &mut mlp_out, None, &self.active_loras, lw.ffn_down_name.as_deref().unwrap_or(""));
                        if let Some(ref p1) = lw.post_ffw_norm_1 {
                            let mut tmp = vec![0.0f32; hp.n_embd];
                            Self::rms_norm_cpu(&mlp_out, Some(p1), hp.rms_eps, 1.0, &mut tmp);
                            mlp_out = tmp;
                        }
                    }

                    // MoE branch
                    let mut h2 = vec![0.0f32; hp.n_embd];
                    let norm2_w = lw.pre_ffw_norm_2.as_deref().unwrap_or(&lw.ffn_norm);
                    Self::rms_norm_cpu(&x, Some(norm2_w), hp.rms_eps, 1.0, &mut h2);

                    let mut r_in = vec![0.0f32; hp.n_embd];
                    Self::rms_norm_cpu(&x, None, hp.rms_eps, 1.0 / (hp.n_embd as f32).sqrt(), &mut r_in);
                    if let Some(ref gs) = lw.ffn_gate_inp_scale {
                        for i in 0..hp.n_embd.min(gs.len()) {
                            r_in[i] *= gs[i];
                        }
                    }
                    let n_exp = hp.n_expert;
                    let n_used = hp.n_expert_used.min(n_exp);
                    let mut moe_logits = vec![0.0f32; n_exp];
                    for e in 0..n_exp {
                        let row = &gate_inp[e * hp.n_embd..(e + 1) * hp.n_embd];
                        moe_logits[e] = row.iter().zip(r_in.iter()).map(|(a, b)| a * b).sum();
                    }
                    let max_l = moe_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let mut probs: Vec<f32> = moe_logits.iter().map(|&v| (v - max_l).exp()).collect();
                    let p_sum: f32 = probs.iter().sum();
                    for p in &mut probs {
                        *p /= p_sum;
                    }
                    let mut entropy = 0.0f32;
                    for &p in &probs {
                        if p > 1e-12 {
                            entropy -= p * p.ln();
                        }
                    }
                    let mut ranked: Vec<(usize, f32)> = probs
                        .iter()
                        .enumerate()
                        .map(|(i, &p)| {
                            let bias = lw.exp_probs_b.as_ref().and_then(|b| b.get(i).copied()).unwrap_or(0.0);
                            (i, p + bias)
                        })
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let sel: Vec<(usize, f32)> = ranked.iter().take(n_used).map(|&(i, _)| (i, probs[i])).collect();
                    let w_sum: f32 = sel.iter().map(|&(_, p)| p).sum();
                    let sel_norm: Vec<(usize, f32)> = sel.iter().map(|&(i, p)| (i, if w_sum > 0.0 { p / w_sum } else { 0.0 })).collect();

                    // Record MoE routing trace if enabled
                    if self.moe.enabled {
                        let keep = self.moe.keep.min(n_exp);
                        let mut by_prob: Vec<(usize, f32)> = probs.iter().cloned().enumerate().collect();
                        by_prob.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let top_ids: Vec<i32> = by_prob.iter().take(keep).map(|&(i, _)| i as i32).collect();
                        let top_p: Vec<f32> = by_prob.iter().take(keep).map(|&(_, p)| p).collect();
                        let mut sel_ids: Vec<i32> = sel_norm.iter().take(keep).map(|&(i, _)| i as i32).collect();
                        sel_ids.resize(keep, -1);
                        self.moe.data.insert((l, t), (top_ids, top_p, sel_ids, entropy));
                    }

                    // Compute selected experts
                    let mut moe_acc = vec![0.0f32; hp.n_embd];
                    let ff_exp = hp.n_ff_exp;
                    for &(e_idx, ew) in &sel_norm {
                        let mut g = vec![0.0f32; ff_exp];
                        let mut u = vec![0.0f32; ff_exp];
                        if let Some(ref gu) = lw.ffn_gate_up_exps {
                            let exp_bytes = 2 * ff_exp * gu.row_bytes;
                            let base = gu.abs_offset + e_idx * exp_bytes;
                            for r in 0..ff_exp {
                                let grow = &raw[base + r * gu.row_bytes..base + (r + 1) * gu.row_bytes];
                                let urow = &raw[base + (ff_exp + r) * gu.row_bytes..base + (ff_exp + r + 1) * gu.row_bytes];
                                g[r] = quant::vec_dot_f32(gu.ty, grow, &h2);
                                u[r] = quant::vec_dot_f32(gu.ty, urow, &h2);
                            }
                        } else if let (Some(ref ge), Some(ref ue)) = (&lw.ffn_gate_exps, &lw.ffn_up_exps) {
                            let gb = ge.abs_offset + e_idx * ff_exp * ge.row_bytes;
                            let ub = ue.abs_offset + e_idx * ff_exp * ue.row_bytes;
                            for r in 0..ff_exp {
                                let grow = &raw[gb + r * ge.row_bytes..gb + (r + 1) * ge.row_bytes];
                                let urow = &raw[ub + r * ue.row_bytes..ub + (r + 1) * ue.row_bytes];
                                g[r] = quant::vec_dot_f32(ge.ty, grow, &h2);
                                u[r] = quant::vec_dot_f32(ue.ty, urow, &h2);
                            }
                        }
                        for i in 0..ff_exp {
                            g[i] = Self::gelu_tanh(g[i]) * u[i];
                        }
                        if let Some(ref de) = lw.ffn_down_exps {
                            let db = de.abs_offset + e_idx * hp.n_embd * de.row_bytes;
                            let mut e_out = vec![0.0f32; hp.n_embd];
                            for r in 0..hp.n_embd {
                                let drow = &raw[db + r * de.row_bytes..db + (r + 1) * de.row_bytes];
                                e_out[r] = quant::vec_dot_f32(de.ty, drow, &g);
                            }
                            // 3D LoRA support on `ffn_down_exps`
                            let dname = lw.ffn_down_exps_name.as_deref().unwrap_or("");
                            for (ad, scale) in &self.active_loras {
                                if *scale == 0.0 {
                                    continue;
                                }
                                if let Some(lt) = ad.tensors.get(dname) {
                                    if e_idx < lt.n_expert && lt.d_in == ff_exp && lt.d_out == hp.n_embd {
                                        let eff = *scale * lt.alpha_scale;
                                        let a_off = e_idx * lt.rank * lt.d_in;
                                        let b_off = e_idx * lt.d_out * lt.rank;
                                        let mut tmp = vec![0.0f32; lt.rank];
                                        for r in 0..lt.rank {
                                            let ar = &lt.a[a_off + r * lt.d_in..a_off + (r + 1) * lt.d_in];
                                            tmp[r] = ar.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
                                        }
                                        for o in 0..lt.d_out {
                                            let br = &lt.b[b_off + o * lt.rank..b_off + (o + 1) * lt.rank];
                                            let d: f32 = br.iter().zip(tmp.iter()).map(|(a, b)| a * b).sum();
                                            e_out[o] += eff * d;
                                        }
                                    }
                                }
                            }
                            for i in 0..hp.n_embd {
                                moe_acc[i] += ew * e_out[i];
                            }
                        }
                    }
                    if let Some(ref p2) = lw.post_ffw_norm_2 {
                        let mut tmp = vec![0.0f32; hp.n_embd];
                        Self::rms_norm_cpu(&moe_acc, Some(p2), hp.rms_eps, 1.0, &mut tmp);
                        moe_acc = tmp;
                    }
                    for i in 0..hp.n_embd {
                        ffn_out[i] = mlp_out[i] + moe_acc[i];
                    }
                } else {
                    // Dense FFN
                    let mut h2 = vec![0.0f32; hp.n_embd];
                    Self::rms_norm_cpu(&x, Some(&lw.ffn_norm), hp.rms_eps, 1.0, &mut h2);
                    let fg = lw.ffn_gate.as_ref().unwrap();
                    let fu = lw.ffn_up.as_ref().unwrap();
                    let fd = lw.ffn_down.as_ref().unwrap();
                    let mut g = vec![0.0f32; hp.n_ff];
                    let mut u = vec![0.0f32; hp.n_ff];
                    Self::matvec_cpu(raw, fg, &h2, &mut g, None, &self.active_loras, lw.ffn_gate_name.as_deref().unwrap_or(""));
                    Self::matvec_cpu(raw, fu, &h2, &mut u, None, &self.active_loras, lw.ffn_up_name.as_deref().unwrap_or(""));
                    for i in 0..hp.n_ff {
                        g[i] = match hp.arch {
                            ModelArch::Gemma4 => Self::gelu_tanh(g[i]) * u[i],
                            _ => (g[i] / (1.0 + (-g[i]).exp())) * u[i],
                        };
                    }
                    Self::matvec_cpu(raw, fd, &g, &mut ffn_out, None, &self.active_loras, lw.ffn_down_name.as_deref().unwrap_or(""));
                }

                if let Some(ref pfn) = lw.post_ffw_norm {
                    let mut tmp = vec![0.0f32; hp.n_embd];
                    Self::rms_norm_cpu(&ffn_out, Some(pfn), hp.rms_eps, 1.0, &mut tmp);
                    ffn_out = tmp;
                }
                for i in 0..hp.n_embd {
                    x[i] += ffn_out[i];
                }

                // Gemma-4 PLE post-FFN
                if let (Some(ref ple_all), Some(ref ig), Some(ref pp), Some(ref pn)) =
                    (&ple_inp, &lw.inp_gate, &lw.ple_proj, &lw.ple_post_norm)
                {
                    let mut pg = vec![0.0f32; hp.d_ple];
                    Self::matvec_cpu(raw, ig, &x, &mut pg, None, &[], "");
                    let lo = l * hp.d_ple;
                    for i in 0..hp.d_ple {
                        pg[i] = Self::gelu_tanh(pg[i]) * ple_all[lo + i];
                    }
                    let mut po = vec![0.0f32; hp.n_embd];
                    Self::matvec_cpu(raw, pp, &pg, &mut po, None, &[], "");
                    let mut po_n = vec![0.0f32; hp.n_embd];
                    Self::rms_norm_cpu(&po, Some(pn), hp.rms_eps, 1.0, &mut po_n);
                    for i in 0..hp.n_embd {
                        x[i] += po_n[i];
                    }
                }

                if let Some(los) = lw.layer_output_scale {
                    for v in &mut x {
                        *v *= los;
                    }
                }
                // Control vector addition (`l_out-l`)
                if let Some(ref cv) = self.cvec {
                    if let Some(slice) = cv.slice_for_layer(l as i32) {
                        for i in 0..hp.n_embd {
                            x[i] += slice[i];
                        }
                    }
                }
                // Residual activation capture (`l_out-l`)
                if self.act.enabled
                    && self.act.layers.contains(&(l as i32))
                    && self.act.want_toks.contains(&(t as i32))
                {
                    self.act.data.insert((l as i32, t as i32), x.clone());
                }
            }

            if batch.want_logits[t] {
                let mut h_final = vec![0.0f32; hp.n_embd];
                Self::rms_norm_cpu(&x, Some(&model.output_norm), hp.rms_eps, 1.0, &mut h_final);
                let mut logits = vec![0.0f32; hp.n_vocab];
                Self::matvec_cpu(raw, &model.output_weight, &h_final, &mut logits, None, &[], "output.weight");
                if hp.final_logit_softcap > 0.0 {
                    let cap = hp.final_logit_softcap;
                    let inv = 1.0 / cap;
                    for v in &mut logits {
                        *v = cap * (*v * inv).tanh();
                    }
                }
                self.logits_outputs.insert(t, logits);
                self.last_logits_idx = Some(t);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_golden_logits_all_4_local_models() {
        let cases: &[(&str, &str, &[i32], [f32; 3], [f32; 3], f32)] = &[
            (
                "qwen2.5-1.5b",
                "/Users/Mac/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                &[13048],
                [12.9041, 5.2999, 5.0845],
                [-2.4232, -2.4232, -2.4232],
                8305.888672,
            ),
            (
                "llama-3.2-3b",
                "/Users/Mac/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                &[128000, 13347],
                [11.4202, 0.2868, 2.3086],
                [-5.4153, -5.4095, -5.4103],
                -291328.093750,
            ),
            (
                "qwen2.5-coder-7b",
                "/Users/Mac/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
                &[13048],
                [4.5452, 3.8620, 9.0420],
                [-2.4824, -2.4824, -2.4824],
                -244623.031250,
            ),
            (
                "gemma-4-e4b",
                "/Users/Mac/models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf",
                &[2, 10979],
                [-15.5716, 16.4448, 2.1016],
                [-14.7271, -15.1275, -15.0499],
                83349.554688,
            ),
        ];

        for (label, path, exp_toks, ref_first3, ref_last3, ref_sum) in cases {
            if !std::path::Path::new(path).exists() {
                continue;
            }
            let model = Arc::new(LoadedWeights::load(path, true).unwrap());
            let toks = model.tokenizer.tokenize("Hi", true, true);
            assert_eq!(toks.as_slice(), *exp_toks, "token mismatch on {}", label);
            let mut ctx = PureContext::new(Arc::clone(&model), 512, 64, 1).unwrap();
            let mut batch = InferenceBatch::new(toks.len());
            for (i, &id) in toks.iter().enumerate() {
                batch.add(id, i as i32, 0, i + 1 == toks.len());
            }
            ctx.decode(&batch).unwrap();
            let l = ctx.logits_at(-1).unwrap();
            if *label == "gemma-4-e4b" {
                let mut ctx_cpu = PureContext::new(Arc::clone(&model), 512, 64, 1).unwrap();
                ctx_cpu.decode_cpu(&batch).unwrap();
                let lc = ctx_cpu.logits_at(-1).unwrap();
                eprintln!("[GOLD gemma-4-e4b CPU] first3={:?} last3={:?} sum={:.2}",
                    [lc[0], lc[1], lc[2]],
                    [lc[lc.len()-3], lc[lc.len()-2], lc[lc.len()-1]],
                    lc.iter().sum::<f32>());
            }
            let n = l.len();
            let sum: f32 = l.iter().sum();
            let first3 = [l[0], l[1], l[2]];
            let last3 = [l[n - 3], l[n - 2], l[n - 1]];
            let top_idx = l
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap();
            eprintln!(
                "[GOLD {}] first3={:?} (ref {:?}) | last3={:?} (ref {:?}) | sum={:.2} (ref {:.2}) | top1={} ({:?})",
                label,
                first3,
                ref_first3,
                last3,
                ref_last3,
                sum,
                ref_sum,
                top_idx,
                model.tokenizer.vocab_text(top_idx as i32)
            );
            for i in 0..3 {
                assert!(
                    (first3[i] - ref_first3[i]).abs() < 0.25,
                    "{} first3[{}] mismatch: got {} vs ref {}",
                    label,
                    i,
                    first3[i],
                    ref_first3[i]
                );
                assert!(
                    (last3[i] - ref_last3[i]).abs() < 0.25,
                    "{} last3[{}] mismatch: got {} vs ref {}",
                    label,
                    i,
                    last3[i],
                    ref_last3[i]
                );
            }
        }
    }

    /// Build a minimal valid GGUF v3 file in memory for testing Gemma-4 MoE + 3D LoRA + Cvec + ActCap.
    fn write_synthetic_gemma4_moe_gguf(path: &std::path::Path) {
        let mut kv_bytes = Vec::new();
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        let mut kv_count = 0u64;
        let add_str = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: &str| {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
            *cnt += 1;
        };
        let add_u32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: u32| {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let add_f32 = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, v: f32| {
            push_str(buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            *cnt += 1;
        };
        let add_str_arr = |buf: &mut Vec<u8>, cnt: &mut u64, k: &str, arr: &[&str]| {
            push_str(buf, k);
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(arr.len() as u64).to_le_bytes());
            for s in arr {
                push_str(buf, s);
            }
            *cnt += 1;
        };

        let n_embd = 32usize;
        let n_ff = 32usize;
        let n_ff_exp = 16usize;
        let n_expert = 8usize;
        let n_expert_used = 2usize;
        let n_head = 2usize;
        let n_head_kv = 1usize;
        let head_dim = 16usize;
        let n_vocab = 16usize;
        let n_layer = 2usize;

        add_str(&mut kv_bytes, &mut kv_count, "general.architecture", "gemma4");
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.block_count", n_layer as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.embedding_length", n_embd as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.feed_forward_length", n_ff as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.attention.head_count", n_head as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.attention.head_count_kv", n_head_kv as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.attention.key_length", head_dim as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.attention.value_length", head_dim as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.rope.dimension_count", head_dim as u32);
        add_f32(&mut kv_bytes, &mut kv_count, "gemma4.rope.freq_base", 10000.0);
        add_f32(&mut kv_bytes, &mut kv_count, "gemma4.attention.layer_norm_rms_epsilon", 1e-6);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.expert_count", n_expert as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.expert_used_count", n_expert_used as u32);
        add_u32(&mut kv_bytes, &mut kv_count, "gemma4.expert_feed_forward_length", n_ff_exp as u32);
        add_f32(&mut kv_bytes, &mut kv_count, "gemma4.final_logit_softcapping", 30.0);
        add_str(&mut kv_bytes, &mut kv_count, "tokenizer.ggml.model", "gemma4");
        let toks: Vec<&str> = vec!["<pad>", "<eos>", "<bos>", "<unk>", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"];
        add_str_arr(&mut kv_bytes, &mut kv_count, "tokenizer.ggml.tokens", &toks);

        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
        let mut seed = 12345u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
        };
        let mut mk = |name: String, dims: Vec<u64>, val_ones: bool| {
            let n: usize = dims.iter().product::<u64>() as usize;
            let data = if val_ones {
                vec![1.0f32; n]
            } else {
                (0..n).map(|_| next_f()).collect()
            };
            tensors.push((name, dims, data));
        };

        mk("token_embd.weight".into(), vec![n_embd as u64, n_vocab as u64], false);
        mk("output_norm.weight".into(), vec![n_embd as u64], true);

        for l in 0..n_layer {
            mk(format!("blk.{}.attn_norm.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.attn_q.weight", l), vec![n_embd as u64, (n_head * head_dim) as u64], false);
            mk(format!("blk.{}.attn_k.weight", l), vec![n_embd as u64, (n_head_kv * head_dim) as u64], false);
            // Omit attn_v on layer 1 to exercise k_eq_v=true!
            if l == 0 {
                mk(format!("blk.{}.attn_v.weight", l), vec![n_embd as u64, (n_head_kv * head_dim) as u64], false);
            }
            mk(format!("blk.{}.attn_q_norm.weight", l), vec![head_dim as u64], true);
            mk(format!("blk.{}.attn_k_norm.weight", l), vec![head_dim as u64], true);
            mk(format!("blk.{}.attn_output.weight", l), vec![(n_head * head_dim) as u64, n_embd as u64], false);
            mk(format!("blk.{}.post_attention_norm.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.ffn_norm.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.ffn_gate.weight", l), vec![n_embd as u64, n_ff as u64], false);
            mk(format!("blk.{}.ffn_up.weight", l), vec![n_embd as u64, n_ff as u64], false);
            mk(format!("blk.{}.ffn_down.weight", l), vec![n_ff as u64, n_embd as u64], false);
            mk(format!("blk.{}.post_ffw_norm.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.post_ffw_norm_1.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.pre_ffw_norm_2.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.post_ffw_norm_2.weight", l), vec![n_embd as u64], true);
            mk(format!("blk.{}.ffn_gate_inp.weight", l), vec![n_embd as u64, n_expert as u64], false);
            mk(format!("blk.{}.ffn_gate_up_exps.weight", l), vec![n_embd as u64, (2 * n_ff_exp) as u64, n_expert as u64], false);
            mk(format!("blk.{}.ffn_down_exps.weight", l), vec![n_ff_exp as u64, n_embd as u64, n_expert as u64], false);
            mk(format!("blk.{}.layer_output_scale.weight", l), vec![1], true);
        }

        let mut tinfo_bytes = Vec::new();
        let mut data_bytes = Vec::new();
        for (name, dims, data) in &tensors {
            push_str(&mut tinfo_bytes, name);
            tinfo_bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                tinfo_bytes.extend_from_slice(&d.to_le_bytes());
            }
            tinfo_bytes.extend_from_slice(&0u32.to_le_bytes()); // F32
            let off = data_bytes.len() as u64;
            tinfo_bytes.extend_from_slice(&off.to_le_bytes());
            for &v in data {
                data_bytes.extend_from_slice(&v.to_le_bytes());
            }
            while data_bytes.len() % 32 != 0 {
                data_bytes.push(0);
            }
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&kv_count.to_le_bytes());
        out.extend_from_slice(&kv_bytes);
        out.extend_from_slice(&tinfo_bytes);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data_bytes);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn test_synthetic_gemma4_moe_capture_cvec_act_lora() {
        let tmp = std::env::temp_dir().join("test_synthetic_gemma4_moe.gguf");
        write_synthetic_gemma4_moe_gguf(&tmp);
        let model = Arc::new(LoadedWeights::load(tmp.to_str().unwrap(), false).unwrap());
        assert_eq!(model.hp.n_expert, 8);
        assert_eq!(model.hp.n_expert_used, 2);
        assert!(model.layers[1].k_eq_v, "Layer 1 should activate k_eq_v=true");

        let mut ctx = PureContext::new(Arc::clone(&model), 64, 16, 2).unwrap();
        ctx.moe.enabled = true;
        ctx.moe.mode = 2;
        ctx.moe.keep = 4;
        ctx.act.enabled = true;
        ctx.act.layers = vec![0];
        ctx.act.want_toks = vec![0];

        let mut batch = InferenceBatch::new(2);
        batch.add(2, 0, 0, false);
        batch.add(4, 1, 0, true);
        ctx.decode(&batch).unwrap();

        assert_eq!(ctx.logits_outputs.len(), 1);
        let l0 = ctx.logits_at(1).expect("logits at batch idx 1");
        assert!(ctx.logits_at(0).is_none(), "no logits requested at batch idx 0");
        assert_eq!(l0.len(), 16);
        assert!(l0.iter().all(|v| v.is_finite()));
        // Check softcapping applied (|logit| <= 30.0)
        assert!(l0.iter().all(|v| v.abs() <= 30.0 + 1e-4));
        // Check MoE routing trace captured
        let (ids, probs, sel, ent) = ctx.moe.data.get(&(0, 1)).expect("MoE routing captured");
        assert_eq!(ids.len(), 4);
        assert_eq!(probs.len(), 4);
        assert_eq!(sel[0], ids[0]);
        assert!(*ent > 0.0 && ent.is_finite());
        // Check activation capture
        let act0 = ctx.act.data.get(&(0, 0)).expect("Activation l_out-0 captured");
        assert_eq!(act0.len(), 32);

        // Verify Cvec changes logits
        let base_l = l0.to_vec();
        ctx.cvec = Some(CvecState {
            n_embd: 32,
            data: vec![0.5; 32],
            il_start: 1,
            il_end: 1,
        });
        ctx.kv_seq_rm(0, 0, -1);
        ctx.decode(&batch).unwrap();
        let diff: f32 = base_l
            .iter()
            .zip(ctx.logits_at(1).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-3, "Control vector had no effect: diff={}", diff);

        let _ = std::fs::remove_file(&tmp);
    }
}
