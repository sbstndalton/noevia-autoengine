//! Where the MTP head's routed-expert block lives (`blk.<n>.ffn_*_exps`, ~1.6 GB for 512 experts).
//!
//! * `0` VRAM: `vram_free >= block + VRAM_MARGIN` (1.5 GiB stays free for KV growth, compute buffers and the tier).
//! * `1` RAM-resident: else `ram_free >= block + ram_reserve` (host RAM never drops below the reserve, default
//!   `RAM_RESERVE` = 18 GiB, which keeps the RAM expert cache, page cache for the SSD reads and the rest of the host).
//! * `2` through the sink: otherwise, and for invalid input (`n_experts <= 0`, `expert_bytes == 0`, overflow), since
//!   the sink path is always correct.

pub const VRAM_MARGIN: u64 = 3 << 29; // 1.5 GiB
pub const RAM_RESERVE: u64 = 18 << 30; // 18 GiB

pub const MTP_VRAM: i32 = 0;
pub const MTP_RAM: i32 = 1;
pub const MTP_SINK: i32 = 2;

pub fn mtp_policy(vram_free: u64, ram_free: u64, expert_bytes: u64, n_experts: i64, ram_reserve: u64) -> i32 {
    if n_experts <= 0 || expert_bytes == 0 {
        return MTP_SINK;
    }
    let Some(block) = expert_bytes.checked_mul(n_experts as u64) else { return MTP_SINK };
    if block.checked_add(VRAM_MARGIN).is_some_and(|need| vram_free >= need) {
        return MTP_VRAM;
    }
    if block.checked_add(ram_reserve).is_some_and(|need| ram_free >= need) {
        return MTP_RAM;
    }
    MTP_SINK
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1 << 30;
    const EB: u64 = 3_250_000; // ~3.1 MiB per expert
    const N: i64 = 512; // block = 1.664e9 B

    #[test]
    fn thresholds() {
        let block = EB * N as u64;
        // VRAM exactly at block + margin -> VRAM; one byte less -> next tier
        assert_eq!(mtp_policy(block + VRAM_MARGIN, 0, EB, N, RAM_RESERVE), MTP_VRAM);
        assert_eq!(mtp_policy(block + VRAM_MARGIN - 1, 64 * GIB, EB, N, RAM_RESERVE), MTP_RAM);
        // RAM exactly at block + 18 GiB -> RAM; one byte less -> sink
        assert_eq!(mtp_policy(GIB, block + RAM_RESERVE, EB, N, RAM_RESERVE), MTP_RAM);
        assert_eq!(mtp_policy(GIB, block + RAM_RESERVE - 1, EB, N, RAM_RESERVE), MTP_SINK);
        // a custom reserve
        assert_eq!(mtp_policy(0, block + 4 * GIB, EB, N, 4 * GIB), MTP_RAM);
        assert_eq!(mtp_policy(0, block + 4 * GIB, EB, N, 5 * GIB), MTP_SINK);
        // VRAM preferred when both fit
        assert_eq!(mtp_policy(16 * GIB, 128 * GIB, EB, N, RAM_RESERVE), MTP_VRAM);
        assert_eq!(VRAM_MARGIN, 1536 << 20);
        assert_eq!(RAM_RESERVE, 18 * GIB);
    }

    #[test]
    fn invalid_goes_through_sink() {
        assert_eq!(mtp_policy(u64::MAX, u64::MAX, 0, N, RAM_RESERVE), MTP_SINK);
        assert_eq!(mtp_policy(u64::MAX, u64::MAX, EB, 0, RAM_RESERVE), MTP_SINK);
        assert_eq!(mtp_policy(u64::MAX, u64::MAX, EB, -3, RAM_RESERVE), MTP_SINK);
        assert_eq!(mtp_policy(u64::MAX, u64::MAX, u64::MAX, 2, RAM_RESERVE), MTP_SINK);
        assert_eq!(mtp_policy(u64::MAX, u64::MAX, u64::MAX - VRAM_MARGIN + 1, 1, 0), MTP_RAM);
    }
}
