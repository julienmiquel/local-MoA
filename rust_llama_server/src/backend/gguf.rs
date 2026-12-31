//! Pure-Rust GGUF v2/v3 reader backed by zero-copy `memmap2::Mmap`.
//! Replaces `gguf_init_from_file`, `gguf_get_tensor_*`, and `rs_gguf_*` completely.

use crate::backend::quant::{self, GgmlType};
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(GgufArray),
}

#[derive(Clone, Debug)]
pub enum GgufArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U8(v) => Some(*v as u64),
            GgufValue::I8(v) => Some(*v as u64),
            GgufValue::U16(v) => Some(*v as u64),
            GgufValue::I16(v) => Some(*v as u64),
            GgufValue::U32(v) => Some(*v as u64),
            GgufValue::I32(v) => Some(*v as u64),
            GgufValue::U64(v) => Some(*v),
            GgufValue::I64(v) => Some(*v as u64),
            GgufValue::Bool(v) => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::I8(v) => Some(*v as i64),
            GgufValue::U8(v) => Some(*v as i64),
            GgufValue::I16(v) => Some(*v as i64),
            GgufValue::U16(v) => Some(*v as i64),
            GgufValue::I32(v) => Some(*v as i64),
            GgufValue::U32(v) => Some(*v as i64),
            GgufValue::I64(v) => Some(*v),
            GgufValue::U64(v) => Some(*v as i64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(v) => Some(*v),
            GgufValue::F64(v) => Some(*v as f32),
            GgufValue::U32(v) => Some(*v as f32),
            GgufValue::I32(v) => Some(*v as f32),
            GgufValue::U64(v) => Some(*v as f32),
            GgufValue::I64(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(v) => Some(*v),
            GgufValue::U8(v) => Some(*v != 0),
            GgufValue::U32(v) => Some(*v != 0),
            GgufValue::I32(v) => Some(*v != 0),
            _ => None,
        }
    }

    pub fn as_str_array(&self) -> Option<&[String]> {
        match self {
            GgufValue::Array(GgufArray::Str(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_f32_array(&self) -> Option<&[f32]> {
        match self {
            GgufValue::Array(GgufArray::F32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            GgufValue::Array(GgufArray::I32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn as_bool_array(&self) -> Option<&[bool]> {
        match self {
            GgufValue::Array(GgufArray::Bool(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: usize,
    pub ne: [u64; 4],
    pub ty: GgmlType,
    /// Byte offset relative to `data_offset`.
    pub rel_offset: u64,
    /// Byte offset relative to start of file / mmap.
    pub abs_offset: usize,
    pub row_bytes: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.ne[0]
            .saturating_mul(self.ne[1])
            .saturating_mul(self.ne[2])
            .saturating_mul(self.ne[3])
    }

    pub fn n_rows(&self) -> usize {
        self.ne[1]
            .saturating_mul(self.ne[2])
            .saturating_mul(self.ne[3]) as usize
    }
}

pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: usize,
    pub data_offset: usize,
    pub kv: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
    pub tensor_map: HashMap<String, usize>,
    mmap: Mmap,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF offset overflow".to_string())?;
        if end > self.data.len() {
            return Err(format!(
                "GGUF truncated: need {} bytes at {}, len={}",
                n,
                self.pos,
                self.data.len()
            ));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.take(1)?[0] as i8)
    }
    fn read_u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_str(&mut self) -> Result<String, String> {
        let len = self.read_u64()? as usize;
        if len > (128 << 20) {
            return Err(format!("GGUF string too large: {}", len));
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        Ok(match vtype {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_i8()?),
            2 => GgufValue::U16(self.read_u16()?),
            3 => GgufValue::I16(self.read_i16()?),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_i32()?),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::Str(self.read_str()?),
            9 => {
                let etype = self.read_u32()?;
                let count = self.read_u64()? as usize;
                let arr = match etype {
                    0 => GgufArray::U8(self.take(count)?.to_vec()),
                    1 => {
                        let s = self.take(count)?;
                        GgufArray::I8(s.iter().map(|&b| b as i8).collect())
                    }
                    2 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_u16()?);
                        }
                        GgufArray::U16(v)
                    }
                    3 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_i16()?);
                        }
                        GgufArray::I16(v)
                    }
                    4 => {
                        let s = self.take(count.checked_mul(4).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(4) {
                            v.push(u32::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::U32(v)
                    }
                    5 => {
                        let s = self.take(count.checked_mul(4).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(4) {
                            v.push(i32::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::I32(v)
                    }
                    6 => {
                        let s = self.take(count.checked_mul(4).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(4) {
                            v.push(f32::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::F32(v)
                    }
                    7 => {
                        let s = self.take(count)?;
                        GgufArray::Bool(s.iter().map(|&b| b != 0).collect())
                    }
                    8 => {
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.read_str()?);
                        }
                        GgufArray::Str(v)
                    }
                    10 => {
                        let s = self.take(count.checked_mul(8).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(8) {
                            v.push(u64::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::U64(v)
                    }
                    11 => {
                        let s = self.take(count.checked_mul(8).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(8) {
                            v.push(i64::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::I64(v)
                    }
                    12 => {
                        let s = self.take(count.checked_mul(8).ok_or("overflow")?)?;
                        let mut v = Vec::with_capacity(count);
                        for c in s.chunks_exact(8) {
                            v.push(f64::from_le_bytes(c.try_into().unwrap()));
                        }
                        GgufArray::F64(v)
                    }
                    other => return Err(format!("Unsupported GGUF array element type {}", other)),
                };
                GgufValue::Array(arr)
            }
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_i64()?),
            12 => GgufValue::F64(self.read_f64()?),
            other => return Err(format!("Unsupported GGUF value type {}", other)),
        })
    }
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| format!("mmap {}: {}", path.display(), e))?;
        let mut cur = Cursor::new(&mmap);
        let magic = cur.take(4)?;
        if magic != b"GGUF" {
            return Err(format!("Invalid GGUF magic in {}", path.display()));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version {} in {}", version, path.display()));
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut kv = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_str()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            kv.insert(key, val);
        }

        let alignment = kv
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .map(|a| a.max(1) as usize)
            .unwrap_or(32);

        struct RawTensor {
            name: String,
            n_dims: usize,
            ne: [u64; 4],
            ty: GgmlType,
            rel_offset: u64,
        }
        let mut raw = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let n_dims = cur.read_u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(format!("Invalid n_dims={} for tensor {}", n_dims, name));
            }
            let mut ne = [1u64; 4];
            for d in 0..n_dims {
                ne[d] = cur.read_u64()?;
            }
            let ty_raw = cur.read_u32()?;
            let ty = GgmlType::from_u32(ty_raw)
                .ok_or_else(|| format!("Unsupported ggml type {} for tensor {}", ty_raw, name))?;
            let rel_offset = cur.read_u64()?;
            raw.push(RawTensor { name, n_dims, ne, ty, rel_offset });
        }

        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
        let mut tensors = Vec::with_capacity(raw.len());
        let mut tensor_map = HashMap::with_capacity(raw.len());
        for r in raw {
            let row_bytes = quant::row_size(r.ty, r.ne[0] as usize)
                .ok_or_else(|| format!("Invalid row size for tensor {} ({:?}, ne0={})", r.name, r.ty, r.ne[0]))?;
            let n_rows = (r.ne[1] as usize)
                .checked_mul(r.ne[2] as usize)
                .and_then(|x| x.checked_mul(r.ne[3] as usize))
                .ok_or_else(|| format!("Row count overflow for tensor {}", r.name))?;
            let byte_len = row_bytes
                .checked_mul(n_rows)
                .ok_or_else(|| format!("Byte size overflow for tensor {}", r.name))?;
            let abs_offset = data_offset
                .checked_add(r.rel_offset as usize)
                .ok_or_else(|| format!("Offset overflow for tensor {}", r.name))?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| format!("End offset overflow for tensor {}", r.name))?;
            if end > mmap.len() {
                return Err(format!(
                    "Tensor {} exceeds file bounds: {}..{} > {}",
                    r.name,
                    abs_offset,
                    end,
                    mmap.len()
                ));
            }
            let idx = tensors.len();
            tensor_map.insert(r.name.clone(), idx);
            tensors.push(TensorInfo {
                name: r.name,
                n_dims: r.n_dims,
                ne: r.ne,
                ty: r.ty,
                rel_offset: r.rel_offset,
                abs_offset,
                row_bytes,
                byte_len,
            });
        }

        Ok(Self {
            path,
            version,
            alignment,
            data_offset,
            kv,
            tensors,
            tensor_map,
            mmap,
        })
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_map.get(name).map(|&i| &self.tensors[i])
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        &self.mmap[info.abs_offset..info.abs_offset + info.byte_len]
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(|v| v.as_u64())
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.get_u64(key).map(|v| v as u32)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.kv.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.kv.get(key).and_then(|v| v.as_bool())
    }

    pub fn arch(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("llama")
    }

    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("Missing tensor {}", name))?;
        let n_elems = info.n_elements() as usize;
        let ne0 = info.ne[0] as usize;
        let n_rows = info.n_rows();
        let data = self.tensor_bytes(info);
        let mut out = vec![0f32; n_elems];
        for r in 0..n_rows {
            let src = &data[r * info.row_bytes..(r + 1) * info.row_bytes];
            let dst = &mut out[r * ne0..(r + 1) * ne0];
            quant::dequantize_row(info.ty, src, dst)?;
        }
        Ok(out)
    }

    /// Dequantizes selected rows `ids` of tensor `name` into `out` (`ids.len() * ne0` floats).
    pub fn rows_to_float(&self, name: &str, ids: &[i32], out: &mut [f32]) -> Result<(), String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("Missing tensor {}", name))?;
        let ne0 = info.ne[0] as usize;
        let ne1 = info.ne[1] as i64;
        if out.len() < ids.len() * ne0 {
            return Err("Output buffer too small".to_string());
        }
        let data = self.tensor_bytes(info);
        for (i, &row) in ids.iter().enumerate() {
            let dst = &mut out[i * ne0..(i + 1) * ne0];
            if row < 0 || (row as i64) >= ne1 {
                dst.fill(0.0);
                continue;
            }
            let r = row as usize;
            let src = &data[r * info.row_bytes..(r + 1) * info.row_bytes];
            quant::dequantize_row(info.ty, src, dst)?;
        }
        Ok(())
    }

    /// Parallel projection of all rows of tensor `name` onto an orthonormal 4D basis `U` (`ne0 x 4`):
    /// `out[v*4 + c] = unit(row_v ⊙ gamma) · U[:, c]`. Matches `uspace_signals.py` exactly.
    pub fn project_rows4(
        &self,
        name: &str,
        u: &[f32],
        gamma: Option<&[f32]>,
        out: &mut [f32],
        n_threads: usize,
    ) -> Result<(), String> {
        let info = self
            .tensor(name)
            .ok_or_else(|| format!("Missing tensor {}", name))?;
        let ne0 = info.ne[0] as usize;
        let ne1 = info.ne[1] as usize;
        if u.len() < ne0 * 4 || out.len() < ne1 * 4 {
            return Err("Invalid buffer dimensions in project_rows4".to_string());
        }
        if let Some(g) = gamma {
            if g.len() < ne0 {
                return Err("Gamma buffer too small in project_rows4".to_string());
            }
        }
        let data = self.tensor_bytes(info);
        let ty = info.ty;
        let row_bytes = info.row_bytes;

        let mut work = || -> Result<(), String> {
            out[..ne1 * 4]
                .par_chunks_mut(4)
                .enumerate()
                .try_for_each(|(v, o)| -> Result<(), String> {
                    let mut row = vec![0f32; ne0];
                    let src = &data[v * row_bytes..(v + 1) * row_bytes];
                    quant::dequantize_row(ty, src, &mut row)?;
                    let mut nrm = 0.0f64;
                    let (mut a0, mut a1, mut a2, mut a3) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    if let Some(g) = gamma {
                        for h in 0..ne0 {
                            let w = row[h] as f64 * g[h] as f64;
                            nrm += w * w;
                            let base = h * 4;
                            a0 += w * u[base] as f64;
                            a1 += w * u[base + 1] as f64;
                            a2 += w * u[base + 2] as f64;
                            a3 += w * u[base + 3] as f64;
                        }
                    } else {
                        for h in 0..ne0 {
                            let w = row[h] as f64;
                            nrm += w * w;
                            let base = h * 4;
                            a0 += w * u[base] as f64;
                            a1 += w * u[base + 1] as f64;
                            a2 += w * u[base + 2] as f64;
                            a3 += w * u[base + 3] as f64;
                        }
                    }
                    let inv = 1.0 / (nrm.sqrt() + 1e-9);
                    o[0] = (a0 * inv) as f32;
                    o[1] = (a1 * inv) as f32;
                    o[2] = (a2 * inv) as f32;
                    o[3] = (a3 * inv) as f32;
                    Ok(())
                })
        };

        if n_threads > 0 {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(n_threads.min(32)).build() {
                pool.install(work)
            } else {
                work()
            }
        } else {
            work()
        }
    }
}
