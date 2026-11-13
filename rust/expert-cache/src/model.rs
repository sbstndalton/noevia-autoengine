//! Expert byte sizes from the sink's `experts.tsv` (tensor, expert_idx, nbytes, source_path, offset).

use std::collections::BTreeMap;

#[derive(Debug, Clone, Default)]
pub struct Experts {
    /// bytes[layer][expert] = up + gate + down bytes of one expert (0 if the layer has no routed experts).
    pub bytes: Vec<Vec<u64>>,
}

impl Experts {
    pub fn parse(tsv: &str) -> Result<Self, String> {
        let mut acc: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for (i, line) in tsv.lines().enumerate() {
            if i == 0 || line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 {
                return Err(format!("experts.tsv line {}: {} fields", i + 1, f.len()));
            }
            let layer = f[0]
                .strip_prefix("blk.")
                .and_then(|s| s.split('.').next())
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| format!("experts.tsv line {}: tensor {}", i + 1, f[0]))?;
            let e: usize = f[1].parse().map_err(|_| format!("line {}: expert", i + 1))?;
            let b: u64 = f[2].parse().map_err(|_| format!("line {}: nbytes", i + 1))?;
            *acc.entry((layer, e)).or_default() += b;
        }
        let nl = acc.keys().map(|k| k.0 + 1).max().unwrap_or(0);
        let ne = acc.keys().map(|k| k.1 + 1).max().unwrap_or(0);
        let mut bytes = vec![vec![0u64; ne]; nl];
        for ((l, e), b) in acc {
            bytes[l][e] = b;
        }
        Ok(Experts { bytes })
    }

    pub fn load(path: &str) -> Result<Self, String> {
        Self::parse(&std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?)
    }

    pub fn get(&self, layer: usize, expert: usize) -> u64 {
        self.bytes.get(layer).and_then(|l| l.get(expert)).copied().unwrap_or(0)
    }

    pub fn n_layers(&self) -> usize {
        self.bytes.len()
    }

    pub fn n_experts(&self) -> usize {
        self.bytes.first().map_or(0, |l| l.len())
    }

    pub fn total(&self) -> u64 {
        self.bytes.iter().flatten().sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_roles() {
        let t = "tensor\texpert_idx\tnbytes\tsource_path\toffset\n\
                 blk.1.ffn_up_exps.weight\t0\t10\tf\t0\n\
                 blk.1.ffn_gate_exps.weight\t0\t10\tf\t0\n\
                 blk.1.ffn_down_exps.weight\t0\t12\tf\t0\n\
                 blk.1.ffn_down_exps.weight\t1\t12\tf\t0\n";
        let e = Experts::parse(t).unwrap();
        assert_eq!(e.n_layers(), 2);
        assert_eq!(e.get(1, 0), 32);
        assert_eq!(e.get(1, 1), 12);
        assert_eq!(e.get(0, 0), 0);
        assert_eq!(e.total(), 44);
    }
}
