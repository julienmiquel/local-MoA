//! Pure-Rust GGUF tokenizer & detokenizer supporting:
//! - GPT-2 byte-level BPE (`qwen2`, `llama-bpe` / `llama3`)
//! - Gemma-4 SentencePiece-style BPE with `▁` space symbol and `<0xXX>` byte fallback
//! - Classic SentencePiece (`llama` score-based bigram merging)
//! - Control / user-defined special token splitting (leftmost-longest match)

use crate::backend::gguf::{GgufArray, GgufFile, GgufValue};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::cmp::Ordering;

pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_UNKNOWN: i32 = 2;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;
pub const TOKEN_TYPE_BYTE: i32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Gpt2ByteBpe,
    Gemma4Bpe,
    SpmScore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizer {
    Qwen2,
    LlamaBpe,
    Default,
}

struct SpecialTrieNode {
    children: HashMap<char, usize>,
    token_id: Option<i32>,
}

pub struct Tokenizer {
    pub kind: TokenizerKind,
    pub pre: PreTokenizer,
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    pub scores: Vec<f32>,
    pub token_to_id: HashMap<String, i32>,
    pub byte_tokens: [i32; 256],
    pub merges: HashMap<(String, String), usize>,
    /// Rank-based merge lookup on token IDs for fast BPE merging.
    pub id_merges: HashMap<(i32, i32), usize>,
    /// Map from (left_token_id, right_token_id) -> merged_token_id (if present in vocab).
    pub bos_id: i32,
    pub eos_id: i32,
    pub unk_id: i32,
    pub pad_id: i32,
    pub add_bos: bool,
    pub add_space_prefix: bool,
    pub eog_tokens: HashSet<i32>,
    pub chat_template: Option<String>,
    // Byte-level GPT-2 bijective tables
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    // Special / control token matching trie
    special_trie: Vec<SpecialTrieNode>,
}

#[derive(Eq, PartialEq)]
struct MergeCand {
    rank: usize,
    left: usize,
    right: usize,
}

impl Ord for MergeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by rank, then leftmost position
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for MergeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(PartialEq)]
struct ScoreCand {
    score: f32,
    left: usize,
    right: usize,
}

impl Eq for ScoreCand {}

impl Ord for ScoreCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap by score, then leftmost position
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for ScoreCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut present = [false; 256];
    for &b in &bs {
        present[b as usize] = true;
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !present[b as usize] {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c_code) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c_code).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let model_str = gguf.get_str("tokenizer.ggml.model").unwrap_or("gpt2");
        let pre_str = gguf.get_str("tokenizer.ggml.pre").unwrap_or("");
        let tokens = gguf
            .kv
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_str_array())
            .ok_or_else(|| "Missing tokenizer.ggml.tokens".to_string())?
            .to_vec();
        let n_vocab = tokens.len();

        let token_types = match gguf.kv.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Array(GgufArray::I32(v))) => v.clone(),
            Some(GgufValue::Array(GgufArray::U32(v))) => v.iter().map(|&x| x as i32).collect(),
            _ => vec![TOKEN_TYPE_NORMAL; n_vocab],
        };
        let scores = match gguf.kv.get("tokenizer.ggml.scores") {
            Some(GgufValue::Array(GgufArray::F32(v))) => v.clone(),
            _ => vec![0.0; n_vocab],
        };

        let mut token_to_id = HashMap::with_capacity(n_vocab);
        let mut byte_tokens = [-1i32; 256];
        for (i, tok) in tokens.iter().enumerate() {
            let id = i as i32;
            token_to_id.entry(tok.clone()).or_insert(id);
            if token_types.get(i).copied().unwrap_or(TOKEN_TYPE_NORMAL) == TOKEN_TYPE_BYTE {
                if let Some(hex) = tok.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        byte_tokens[b as usize] = id;
                    }
                }
            }
        }

        let merges_raw = gguf
            .kv
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_str_array());
        let has_merges = merges_raw.map(|m| !m.is_empty()).unwrap_or(false);

        let kind = match model_str {
            "gemma4" => TokenizerKind::Gemma4Bpe,
            "gpt2" | "bpe" => TokenizerKind::Gpt2ByteBpe,
            "llama" | "spm" => {
                if has_merges {
                    TokenizerKind::Gemma4Bpe
                } else {
                    TokenizerKind::SpmScore
                }
            }
            _ => {
                if has_merges {
                    TokenizerKind::Gpt2ByteBpe
                } else {
                    TokenizerKind::SpmScore
                }
            }
        };

        let pre = match pre_str {
            "qwen2" => PreTokenizer::Qwen2,
            "llama-bpe" | "llama3" | "llama-v3" => PreTokenizer::LlamaBpe,
            _ => {
                if gguf.arch() == "qwen2" || gguf.arch() == "qwen3" {
                    PreTokenizer::Qwen2
                } else if gguf.arch() == "llama" {
                    PreTokenizer::LlamaBpe
                } else {
                    PreTokenizer::Default
                }
            }
        };

        let mut merges = HashMap::new();
        let mut id_merges = HashMap::new();
        if let Some(list) = merges_raw {
            merges.reserve(list.len());
            id_merges.reserve(list.len());
            for (rank, entry) in list.iter().enumerate() {
                if let Some(sp) = entry.find(' ') {
                    let a = &entry[..sp];
                    let b = &entry[sp + 1..];
                    merges.insert((a.to_string(), b.to_string()), rank);
                    if let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) {
                        id_merges.insert((ia, ib), rank);
                    }
                }
            }
        }

        let bos_id = gguf
            .get_u32("tokenizer.ggml.bos_token_id")
            .map(|v| v as i32)
            .unwrap_or(-1);
        let eos_id = gguf
            .get_u32("tokenizer.ggml.eos_token_id")
            .map(|v| v as i32)
            .unwrap_or(-1);
        let unk_id = gguf
            .get_u32("tokenizer.ggml.unknown_token_id")
            .map(|v| v as i32)
            .unwrap_or(0);
        let pad_id = gguf
            .get_u32("tokenizer.ggml.padding_token_id")
            .map(|v| v as i32)
            .unwrap_or(-1);

        let default_add_bos = matches!(gguf.arch(), "llama" | "gemma4" | "gemma3" | "gemma2");
        let add_bos = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(default_add_bos);
        let default_add_space = matches!(kind, TokenizerKind::SpmScore);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(default_add_space);

        let mut eog_tokens = HashSet::new();
        if eos_id >= 0 {
            eog_tokens.insert(eos_id);
        }
        // Standard EOG tokens matching llama.cpp (never treat normal token "</s>" as EOG on gemma4!)
        const EOG_STRS: &[&str] = &[
            "<eos>",
            "<|eot_id|>",
            "<|eom_id|>",
            "<|end_of_text|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|end|>",
            "<turn|>",
            "<end_of_turn>",
            "<|tool_response>",
            "<|file_separator|>",
        ];
        for &s in EOG_STRS {
            if let Some(&id) = token_to_id.get(s) {
                eog_tokens.insert(id);
            }
        }
        // Check explicit "</s>" only if it is marked CONTROL
        if let Some(&id) = token_to_id.get("</s>") {
            let tt = token_types.get(id as usize).copied().unwrap_or(TOKEN_TYPE_NORMAL);
            if tt == TOKEN_TYPE_CONTROL {
                eog_tokens.insert(id);
            }
        }

        let chat_template = gguf.get_str("tokenizer.chat_template").map(|s| s.to_string());
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        // Build trie of CONTROL and USER_DEFINED tokens for `parse_special`
        let mut special_trie = vec![SpecialTrieNode {
            children: HashMap::new(),
            token_id: None,
        }];
        for (i, tok) in tokens.iter().enumerate() {
            if tok.is_empty() {
                continue;
            }
            let tt = token_types.get(i).copied().unwrap_or(TOKEN_TYPE_NORMAL);
            if tt == TOKEN_TYPE_CONTROL || tt == TOKEN_TYPE_USER_DEFINED {
                let mut cur = 0usize;
                for ch in tok.chars() {
                    let next = if let Some(&nxt) = special_trie[cur].children.get(&ch) {
                        nxt
                    } else {
                        let nxt = special_trie.len();
                        special_trie.push(SpecialTrieNode {
                            children: HashMap::new(),
                            token_id: None,
                        });
                        special_trie[cur].children.insert(ch, nxt);
                        nxt
                    };
                    cur = next;
                }
                special_trie[cur].token_id = Some(i as i32);
            }
        }

        Ok(Self {
            kind,
            pre,
            tokens,
            token_types,
            scores,
            token_to_id,
            byte_tokens,
            merges,
            id_merges,
            bos_id,
            eos_id,
            unk_id,
            pad_id,
            add_bos,
            add_space_prefix,
            eog_tokens,
            chat_template,
            byte_to_char,
            char_to_byte,
            special_trie,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_eog(&self, token: i32) -> bool {
        self.eog_tokens.contains(&token)
    }

    pub fn vocab_text(&self, token: i32) -> Option<&str> {
        if token < 0 {
            return None;
        }
        self.tokens.get(token as usize).map(|s| s.as_str())
    }

    pub fn token_to_piece_bytes(&self, token: i32, include_special: bool) -> Vec<u8> {
        if token < 0 || (token as usize) >= self.tokens.len() {
            return Vec::new();
        }
        let idx = token as usize;
        let tt = self.token_types.get(idx).copied().unwrap_or(TOKEN_TYPE_NORMAL);
        let text = &self.tokens[idx];

        match tt {
            TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_UNUSED => {
                if include_special {
                    text.as_bytes().to_vec()
                } else {
                    Vec::new()
                }
            }
            TOKEN_TYPE_BYTE => {
                if let Some(hex) = text.strip_prefix("<0x").and_then(|s| s.strip_suffix('>')) {
                    if let Ok(b) = u8::from_str_radix(hex, 16) {
                        return vec![b];
                    }
                }
                Vec::new()
            }
            TOKEN_TYPE_USER_DEFINED => text.as_bytes().to_vec(),
            _ => match self.kind {
                TokenizerKind::Gpt2ByteBpe => {
                    let mut out = Vec::with_capacity(text.len());
                    for ch in text.chars() {
                        if let Some(&b) = self.char_to_byte.get(&ch) {
                            out.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    out
                }
                TokenizerKind::Gemma4Bpe | TokenizerKind::SpmScore => {
                    text.replace('\u{2581}', " ").into_bytes()
                }
            },
        }
    }

    pub fn tokenize(&self, text: &str, add_special: bool, parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_special && self.add_bos && self.bos_id >= 0 {
            let starts_with_bos = parse_special
                && self
                    .tokens
                    .get(self.bos_id as usize)
                    .map(|b| !b.is_empty() && text.starts_with(b.as_str()))
                    .unwrap_or(false);
            if !starts_with_bos {
                out.push(self.bos_id);
            }
        }
        if text.is_empty() {
            return out;
        }

        let segments = if parse_special {
            self.split_special(text)
        } else {
            vec![(None, text)]
        };

        let mut is_first_text = true;
        for (special_id, seg) in segments {
            if let Some(id) = special_id {
                out.push(id);
                is_first_text = false;
                continue;
            }
            if seg.is_empty() {
                continue;
            }
            match self.kind {
                TokenizerKind::Gpt2ByteBpe => self.encode_gpt2_bpe(seg, &mut out),
                TokenizerKind::Gemma4Bpe => self.encode_gemma4_bpe(seg, is_first_text, &mut out),
                TokenizerKind::SpmScore => self.encode_spm(seg, is_first_text, &mut out),
            }
            is_first_text = false;
        }
        out
    }

    fn split_special<'a>(&self, text: &'a str) -> Vec<(Option<i32>, &'a str)> {
        let mut res = Vec::new();
        let mut plain_start = 0usize;
        let mut pos = 0usize;
        let len = text.len();

        while pos < len {
            let mut cur = 0usize;
            let mut best: Option<(usize, i32)> = None;
            for (rel_byte, ch) in text[pos..].char_indices() {
                if let Some(&nxt) = self.special_trie[cur].children.get(&ch) {
                    cur = nxt;
                    let end_byte = pos + rel_byte + ch.len_utf8();
                    if let Some(id) = self.special_trie[cur].token_id {
                        best = Some((end_byte, id));
                    }
                } else {
                    break;
                }
            }
            if let Some((end_byte, id)) = best {
                if pos > plain_start {
                    res.push((None, &text[plain_start..pos]));
                }
                res.push((Some(id), ""));
                pos = end_byte;
                plain_start = pos;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        if plain_start < len {
            res.push((None, &text[plain_start..]));
        }
        res
    }

    fn bpe_merge_str(&self, piece: &str, out: &mut Vec<i32>) {
        // Initialize symbol list as single-char strings (or byte tokens fallback)
        let mut syms: Vec<String> = piece.chars().map(|c| c.to_string()).collect();
        self.apply_str_merges(&mut syms);
        for s in syms {
            if let Some(&id) = self.token_to_id.get(&s) {
                out.push(id);
            } else {
                // Byte-token fallback
                for &b in s.as_bytes() {
                    let bid = self.byte_tokens[b as usize];
                    if bid >= 0 {
                        out.push(bid);
                    } else if self.unk_id >= 0 {
                        out.push(self.unk_id);
                    }
                }
            }
        }
    }

    fn apply_str_merges(&self, syms: &mut Vec<String>) {
        if syms.len() < 2 || self.merges.is_empty() {
            return;
        }
        // Fast linked-list + min-heap BPE merging matching llama.cpp
        let n = syms.len();
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n).map(|i| if i + 1 < n { (i + 1) as isize } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();

        for i in 0..n - 1 {
            if let Some(&rank) = self.merges.get(&(syms[i].clone(), syms[i + 1].clone())) {
                heap.push(MergeCand { rank, left: i, right: i + 1 });
            }
        }

        while let Some(cand) = heap.pop() {
            if !alive[cand.left] || !alive[cand.right] || next[cand.left] != cand.right as isize {
                continue;
            }
            // Verify rank matches current pair (stale entry guard)
            let cur_rank = match self.merges.get(&(syms[cand.left].clone(), syms[cand.right].clone())) {
                Some(&r) => r,
                None => continue,
            };
            if cur_rank != cand.rank {
                continue;
            }
            let r_str = std::mem::take(&mut syms[cand.right]);
            syms[cand.left].push_str(&r_str);
            alive[cand.right] = false;
            let nr = next[cand.right];
            next[cand.left] = nr;
            if nr >= 0 {
                prev[nr as usize] = cand.left as isize;
                if let Some(&r) = self.merges.get(&(syms[cand.left].clone(), syms[nr as usize].clone())) {
                    heap.push(MergeCand { rank: r, left: cand.left, right: nr as usize });
                }
            }
            let pl = prev[cand.left];
            if pl >= 0 {
                if let Some(&r) = self.merges.get(&(syms[pl as usize].clone(), syms[cand.left].clone())) {
                    heap.push(MergeCand { rank: r, left: pl as usize, right: cand.left });
                }
            }
        }

        let mut merged = Vec::with_capacity(n);
        let mut i = 0isize;
        while i >= 0 {
            let ui = i as usize;
            if alive[ui] {
                merged.push(std::mem::take(&mut syms[ui]));
            }
            i = next[ui];
        }
        *syms = merged;
    }

    fn encode_gpt2_bpe(&self, text: &str, out: &mut Vec<i32>) {
        let chunks = pretokenize_gpt2(text, self.pre);
        for chunk in chunks {
            let mut mapped = String::with_capacity(chunk.len() * 2);
            for &b in chunk.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }
            self.bpe_merge_str(&mapped, out);
        }
    }

    fn encode_gemma4_bpe(&self, text: &str, is_first_text: bool, out: &mut Vec<i32>) {
        let mut norm = String::with_capacity(text.len() + 4);
        if self.add_space_prefix && is_first_text && !text.starts_with(' ') {
            norm.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }
        // Gemma-4 uses digit splitting and whitespace/punctuation pre-splitting matching its merge table
        let chunks = pretokenize_gemma4(&norm);
        for chunk in chunks {
            if self.merges.is_empty() {
                self.encode_spm_chunk(chunk, out);
            } else {
                // Fast check if single char is missing -> byte fallback directly
                let mut syms: Vec<String> = Vec::new();
                for ch in chunk.chars() {
                    let s = ch.to_string();
                    if self.token_to_id.contains_key(&s) {
                        syms.push(s);
                    } else {
                        let mut buf = [0u8; 4];
                        for &b in ch.encode_utf8(&mut buf).as_bytes() {
                            let bid = self.byte_tokens[b as usize];
                            if bid >= 0 {
                                syms.push(self.tokens[bid as usize].clone());
                            } else {
                                syms.push(s.clone());
                            }
                        }
                    }
                }
                self.apply_str_merges(&mut syms);
                for s in syms {
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    } else {
                        for &b in s.as_bytes() {
                            let bid = self.byte_tokens[b as usize];
                            if bid >= 0 {
                                out.push(bid);
                            } else if self.unk_id >= 0 {
                                out.push(self.unk_id);
                            }
                        }
                    }
                }
            }
        }
    }

    fn encode_spm(&self, text: &str, is_first_text: bool, out: &mut Vec<i32>) {
        let mut norm = String::with_capacity(text.len() + 4);
        if self.add_space_prefix && is_first_text && !text.starts_with(' ') {
            norm.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }
        self.encode_spm_chunk(&norm, out);
    }

    fn encode_spm_chunk(&self, text: &str, out: &mut Vec<i32>) {
        let chars: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let n = chars.len();
        if n == 0 {
            return;
        }
        let mut syms = chars;
        let mut prev: Vec<isize> = (0..n).map(|i| i as isize - 1).collect();
        let mut next: Vec<isize> = (0..n).map(|i| if i + 1 < n { (i + 1) as isize } else { -1 }).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();

        for i in 0..n.saturating_sub(1) {
            let mut cat = syms[i].clone();
            cat.push_str(&syms[i + 1]);
            if let Some(&id) = self.token_to_id.get(&cat) {
                let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                heap.push(ScoreCand { score: sc, left: i, right: i + 1 });
            }
        }

        while let Some(cand) = heap.pop() {
            if !alive[cand.left] || !alive[cand.right] || next[cand.left] != cand.right as isize {
                continue;
            }
            let r_str = std::mem::take(&mut syms[cand.right]);
            syms[cand.left].push_str(&r_str);
            alive[cand.right] = false;
            let nr = next[cand.right];
            next[cand.left] = nr;
            if nr >= 0 {
                prev[nr as usize] = cand.left as isize;
                let mut cat = syms[cand.left].clone();
                cat.push_str(&syms[nr as usize]);
                if let Some(&id) = self.token_to_id.get(&cat) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    heap.push(ScoreCand { score: sc, left: cand.left, right: nr as usize });
                }
            }
            let pl = prev[cand.left];
            if pl >= 0 {
                let mut cat = syms[pl as usize].clone();
                cat.push_str(&syms[cand.left]);
                if let Some(&id) = self.token_to_id.get(&cat) {
                    let sc = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    heap.push(ScoreCand { score: sc, left: pl as usize, right: cand.left });
                }
            }
        }

        let mut i = 0isize;
        while i >= 0 {
            let ui = i as usize;
            if alive[ui] {
                if let Some(&id) = self.token_to_id.get(&syms[ui]) {
                    out.push(id);
                } else {
                    for &b in syms[ui].as_bytes() {
                        let bid = self.byte_tokens[b as usize];
                        if bid >= 0 {
                            out.push(bid);
                        } else if self.unk_id >= 0 {
                            out.push(self.unk_id);
                        }
                    }
                }
            }
            i = next[ui];
        }
    }
}

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_digit(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_crlf(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn match_contraction(chars: &[(usize, char)], i: usize) -> usize {
    if i >= chars.len() || chars[i].1 != '\'' {
        return 0;
    }
    let rem = chars.len() - i;
    if rem >= 3 {
        let c1 = chars[i + 1].1.to_ascii_lowercase();
        let c2 = chars[i + 2].1.to_ascii_lowercase();
        if matches!((c1, c2), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
            return 3;
        }
    }
    if rem >= 2 {
        let c1 = chars[i + 1].1.to_ascii_lowercase();
        if matches!(c1, 's' | 't' | 'm' | 'd') {
            return 2;
        }
    }
    0
}

/// Exact regex-free port of `qwen2` and `llama-bpe` pre-tokenizers:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// (with `\p{N}` for `qwen2` instead of `\p{N}{1,3}`).
fn pretokenize_gpt2(text: &str, pre: PreTokenizer) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let max_digits = match pre {
        PreTokenizer::Qwen2 => 1usize,
        PreTokenizer::LlamaBpe => 3usize,
        PreTokenizer::Default => 3usize,
    };

    let slice = |a: usize, b: usize| -> &str {
        let start = chars[a].0;
        let end = if b < n { chars[b].0 } else { text.len() };
        &text[start..end]
    };

    while i < n {
        let c = chars[i].1;
        // 1. Contraction
        let clen = match_contraction(&chars, i);
        if clen > 0 {
            out.push(slice(i, i + clen));
            i += clen;
            continue;
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
            continue;
        }
        if !is_crlf(c) && !is_digit(c) && i + 1 < n && is_letter(chars[i + 1].1) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
            continue;
        }
        // 3. \p{N}{1,max_digits}
        if is_digit(c) {
            let mut j = i + 1;
            while j < n && (j - i) < max_digits && is_digit(chars[j].1) {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
            continue;
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |ch: char| !ch.is_whitespace() && !is_letter(ch) && !is_digit(ch);
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1].1)) {
            let mut j = if c == ' ' { i + 2 } else { i + 1 };
            while j < n && is_punct(chars[j].1) {
                j += 1;
            }
            while j < n && is_crlf(chars[j].1) {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
            continue;
        }
        // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut j = i;
            let mut last_crlf: Option<usize> = None;
            while j < n && chars[j].1.is_whitespace() {
                if is_crlf(chars[j].1) {
                    last_crlf = Some(j + 1);
                }
                j += 1;
            }
            if let Some(end_crlf) = last_crlf {
                out.push(slice(i, end_crlf));
                i = end_crlf;
            } else if j < n && j > i + 1 {
                // \s+(?!\S): leave the single trailing space to attach to next token
                out.push(slice(i, j - 1));
                i = j - 1;
            } else {
                out.push(slice(i, j));
                i = j;
            }
            continue;
        }
        // Fallback single char
        out.push(slice(i, i + 1));
        i += 1;
    }
    out
}

/// Gemma-4 pre-tokenization on `▁`-normalized text: keeps words with optional leading `▁`,
/// splits digits individually, and keeps `▁` runs / newlines grouped cleanly.
fn pretokenize_gemma4(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    let slice = |a: usize, b: usize| -> &str {
        let start = chars[a].0;
        let end = if b < n { chars[b].0 } else { text.len() };
        &text[start..end]
    };
    while i < n {
        let c = chars[i].1;
        if is_digit(c) {
            out.push(slice(i, i + 1));
            i += 1;
        } else if c == '\u{2581}' {
            let mut j = i + 1;
            while j < n && chars[j].1 == '\u{2581}' {
                j += 1;
            }
            if j < n && is_letter(chars[j].1) && j == i + 1 {
                let mut k = j + 1;
                while k < n && is_letter(chars[k].1) {
                    k += 1;
                }
                out.push(slice(i, k));
                i = k;
            } else if j < n && is_letter(chars[j].1) && j > i + 1 {
                out.push(slice(i, j - 1));
                i = j - 1;
            } else {
                out.push(slice(i, j));
                i = j;
            }
        } else if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j].1) {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
        } else if is_crlf(c) || c == '\t' {
            let mut j = i + 1;
            while j < n && chars[j].1 == c {
                j += 1;
            }
            out.push(slice(i, j));
            i = j;
        } else {
            out.push(slice(i, i + 1));
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpt2_byte_map_bijective() {
        let (b2c, c2b) = build_gpt2_byte_maps();
        assert_eq!(c2b.len(), 256);
        for b in 0u8..=255 {
            assert_eq!(c2b[&b2c[b as usize]], b);
        }
        assert_eq!(b2c[b' ' as usize], '\u{0120}'); // 'Ġ'
        assert_eq!(b2c[b'\n' as usize], '\u{010A}'); // 'Ċ'
    }

    #[test]
    fn test_tokenizer_parity_local_models() {
        let cases = [
            (
                "/Users/Mac/models/Huihui-gemma-4-E4B-it-qat-q4_0-unquantized-abliterated-Q4_K.gguf",
                "Bonjour l'équipe! 12345 🚀",
                vec![2, 53406, 537, 236789, 64648, 236888, 236743, 236770, 236778, 236800, 236812, 236810, 236743, 242015],
            ),
            (
                "/Users/Mac/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf",
                "Bonjour l'équipe! 12345 🚀",
                vec![128000, 82681, 326, 31769, 61673, 0, 220, 4513, 1774, 11410, 248, 222],
            ),
            (
                "/Users/Mac/models/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                "Bonjour l'équipe! 12345 🚀",
                vec![81581, 326, 30669, 60573, 0, 220, 16, 17, 18, 19, 20, 11162, 248, 222],
            ),
        ];
        for (path, prompt, expected) in cases {
            if !std::path::Path::new(path).exists() {
                continue;
            }
            let gguf = GgufFile::open(path).unwrap();
            let tok = Tokenizer::from_gguf(&gguf).unwrap();
            let got = tok.tokenize(prompt, true, true);
            assert_eq!(got, expected, "Mismatch for {}", path);
            let mut decoded = Vec::new();
            for &id in &got {
                decoded.extend_from_slice(&tok.token_to_piece_bytes(id, false));
            }
            assert_eq!(String::from_utf8_lossy(&decoded), prompt, "Roundtrip mismatch for {}", path);
        }
    }
}
