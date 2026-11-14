//! GGUF tensor table only (names, shapes, file byte ranges); never reads weights. Split files (`-0000N-of-0000M`)
//! are read shard by shard.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<u64>,
    pub ggml_type: u32,
    /// shard index into `Gguf::paths`
    pub shard: usize,
    /// absolute file offset of the tensor data
    pub offset: u64,
    /// bytes up to the next tensor (includes alignment padding; exact for the last tensor of a shard)
    pub nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct Gguf {
    pub paths: Vec<PathBuf>,
    pub tensors: Vec<Tensor>,
}

struct R<T: Read> {
    r: T,
}

impl<T: Read> R<T> {
    fn bytes(&mut self, n: usize) -> std::io::Result<Vec<u8>> {
        let mut b = vec![0u8; n];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        let mut b = [0u8; 4];
        self.r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        let mut b = [0u8; 8];
        self.r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }
    fn string(&mut self) -> std::io::Result<String> {
        let n = self.u64()? as usize;
        if n > 1 << 24 {
            return Err(bad("string too long"));
        }
        Ok(String::from_utf8_lossy(&self.bytes(n)?).into_owned())
    }
    fn skip(&mut self, n: u64) -> std::io::Result<()> {
        std::io::copy(&mut (&mut self.r).take(n), &mut std::io::sink())?;
        Ok(())
    }
    /// Skips one value of type `t`; returns it if it is a u32/u64/i32 scalar (for general.alignment).
    fn value(&mut self, t: u32) -> std::io::Result<Option<u64>> {
        match t {
            0 | 1 | 7 => self.skip(1).map(|_| None),
            2 | 3 => self.skip(2).map(|_| None),
            4 | 5 => self.u32().map(|v| Some(v as u64)),
            6 => self.skip(4).map(|_| None),
            10 | 11 => self.u64().map(Some),
            12 => self.skip(8).map(|_| None),
            8 => self.string().map(|_| None),
            9 => {
                let et = self.u32()?;
                let n = self.u64()?;
                let fixed = match et {
                    0 | 1 | 7 => Some(1),
                    2 | 3 => Some(2),
                    4 | 5 | 6 => Some(4),
                    10 | 11 | 12 => Some(8),
                    _ => None,
                };
                match fixed {
                    Some(sz) => self.skip(n * sz)?,
                    None => {
                        for _ in 0..n {
                            self.value(et)?;
                        }
                    }
                }
                Ok(None)
            }
            _ => Err(bad("unknown GGUF value type")),
        }
    }
}

fn bad(m: &str) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string())
}

/// All shard paths of a (possibly split) GGUF, from the first shard's name.
pub fn shard_paths(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    // "<base>-00001-of-00002.gguf"
    if let Some(stem) = name.strip_suffix(".gguf") {
        let parts: Vec<&str> = stem.rsplitn(4, '-').collect();
        if parts.len() == 4 && parts[1] == "of" && parts[0].len() == 5 && parts[2].len() == 5 {
            if let Ok(n) = parts[0].parse::<usize>() {
                let dir = path.parent().unwrap_or(Path::new("."));
                return (1..=n).map(|i| dir.join(format!("{}-{:05}-of-{:05}.gguf", parts[3], i, n))).collect();
            }
        }
    }
    vec![path.to_path_buf()]
}

fn read_one(path: &Path, shard: usize) -> std::io::Result<Vec<Tensor>> {
    let f = File::open(path)?;
    let fsize = f.metadata()?.len();
    let mut r = R { r: BufReader::with_capacity(1 << 20, f) };
    if r.bytes(4)? != b"GGUF" {
        return Err(bad("not a GGUF file"));
    }
    let version = r.u32()?;
    if version < 2 {
        return Err(bad("GGUF v1 unsupported"));
    }
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut align = 32u64;
    for _ in 0..n_kv {
        let key = r.string()?;
        let t = r.u32()?;
        let v = r.value(t)?;
        if key == "general.alignment" {
            if let Some(a) = v {
                align = a.max(1);
            }
        }
    }
    let mut raw = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        if nd > 8 {
            return Err(bad("tensor rank > 8"));
        }
        let mut shape = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            shape.push(r.u64()?);
        }
        let ggml_type = r.u32()?;
        let off = r.u64()?;
        raw.push((name, shape, ggml_type, off));
    }
    let pos = r.r.stream_position()?;
    let data_start = pos.div_ceil(align) * align;
    let mut order: Vec<usize> = (0..raw.len()).collect();
    order.sort_by_key(|&i| raw[i].3);
    let mut out: Vec<Tensor> = Vec::with_capacity(raw.len());
    for (k, &i) in order.iter().enumerate() {
        let end = order.get(k + 1).map(|&j| raw[j].3).unwrap_or(fsize.saturating_sub(data_start));
        let (name, shape, ggml_type, off) = raw[i].clone();
        out.push(Tensor { name, shape, ggml_type, shard, offset: data_start + off, nbytes: end.saturating_sub(off) });
    }
    let _ = r.r.seek(SeekFrom::Start(0));
    Ok(out)
}

pub fn read(path: &Path) -> std::io::Result<Gguf> {
    let paths = shard_paths(path);
    let mut tensors = Vec::new();
    for (i, p) in paths.iter().enumerate() {
        tensors.extend(read_one(p, i)?);
    }
    Ok(Gguf { paths, tensors })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn s(b: &mut Vec<u8>, x: &str) {
        b.extend_from_slice(&(x.len() as u64).to_le_bytes());
        b.extend_from_slice(x.as_bytes());
    }

    /// A tiny GGUF: one u32 kv (alignment 32), one string-array kv, tensors (name, shape, data bytes).
    pub fn write_gguf(path: &Path, tensors: &[(&str, Vec<u64>, u64)]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        s(&mut b, "general.alignment");
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&32u32.to_le_bytes());
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend_from_slice(&9u32.to_le_bytes());
        b.extend_from_slice(&8u32.to_le_bytes());
        b.extend_from_slice(&2u64.to_le_bytes());
        s(&mut b, "a");
        s(&mut b, "bc");
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (name, shape, n) in tensors {
            s(&mut b, name);
            b.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in shape {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&0u32.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            offs.push(off);
            off += n.div_ceil(32) * 32;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.resize(b.len() + off as usize, 7);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn parses_table_and_split_names() {
        let d = std::env::temp_dir().join(format!("cachectl-gguf-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let p = d.join("m.gguf");
        write_gguf(&p, &[("a", vec![4], 100), ("blk.0.ffn_up_exps.weight", vec![2, 2, 4], 4096)]);
        let g = read(&p).unwrap();
        assert_eq!(g.tensors.len(), 2);
        assert_eq!(g.tensors[0].name, "a");
        assert_eq!(g.tensors[0].nbytes, 128);
        assert_eq!(g.tensors[1].nbytes, 4096);
        assert_eq!(g.tensors[1].offset - g.tensors[0].offset, 128);
        assert_eq!(g.tensors[1].offset % 32, 0);
        assert_eq!(g.tensors[1].shape, vec![2, 2, 4]);
        let sp = shard_paths(Path::new("/x/Model-IQ3-00001-of-00002.gguf"));
        assert_eq!(sp, vec![PathBuf::from("/x/Model-IQ3-00001-of-00002.gguf"), PathBuf::from("/x/Model-IQ3-00002-of-00002.gguf")]);
        assert_eq!(shard_paths(Path::new("/x/m.gguf")), vec![PathBuf::from("/x/m.gguf")]);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
