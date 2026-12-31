

use std::cell::Cell;
use std::fs;
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard};

use crate::bitboard::{FILE_A, KNIGHT_ATTACKS, MAGICS, NOT_FILE_A, NOT_FILE_H};
use crate::board::{Board, Color, Piece};

pub const L0: usize = 512;

pub const FT: usize = 2 * L0;

const HALFKA_BUCKETS: usize = 32;
const HALFKA_INPUTS: usize = 768 * HALFKA_BUCKETS;

const PAIR_INPUTS: usize = 96 * 95 / 2;

const THREAT_SIDE: usize = THREATS.offsets[4];
const PP_INPUTS: usize = PAIR_INPUTS + 2 * THREAT_SIDE;
const _: () = assert!(PP_INPUTS == 64_368, "threat table layout drifted from the trainer");
const _: () = assert!(PP_INPUTS <= u16::MAX as usize, "feature ids are stored as u16");

const MAX_PP: usize = 384;

const OUTPUT_BUCKETS: usize = 8;
const L1: usize = 32;
const L2: usize = 32;
const SKIP: usize = 2 * (L1 + L2);

const QA: i16 = 255;
const QB: f32 = 64.0;
const SCALE: f32 = 400.0;

const PROD_SHIFT: u32 = 4;
const L1_SCALE: f32 = (1u32 << PROD_SHIFT) as f32 / (QA as f32 * QA as f32 * QB);
const _: () = assert!(
    2 * ((255 * 255) >> PROD_SHIFT) * 128 * (L0 as i64) < i32::MAX as i64,
    "l1_forward's i32 lanes could overflow",
);

#[cfg(feature = "embed")]
fn embedded_net() -> std::borrow::Cow<'static, [u8]> {
    std::borrow::Cow::Borrowed(include_bytes!("../nets/net.nnue"))
}

#[cfg(not(feature = "embed"))]
fn embedded_net() -> std::borrow::Cow<'static, [u8]> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/net.nnue");
    std::borrow::Cow::Owned(fs::read(path).unwrap_or_else(|e| panic!("reading {path} (built without `embed`): {e}")))
}

pub struct Net {

    l0h: AlignedBuf<i16>,

    l0p: AlignedBuf<i16>,
    l0b: AlignedBuf<i16>,

    l1w: AlignedBuf<i16>,
    l1b: AlignedBuf<f32>,

    l2w: AlignedBuf<f32>,
    l2b: AlignedBuf<f32>,

    l3w: AlignedBuf<f32>,
    l3b: AlignedBuf<f32>,
}

static NET: RwLock<Option<Arc<Net>>> = RwLock::new(None);
static EMBEDDED: OnceLock<Arc<Net>> = OnceLock::new();

pub fn load_embedded() {
    let net = EMBEDDED
        .get_or_init(|| {
            Arc::new(parse_net(&embedded_net()).unwrap_or_else(|e| panic!("embedded NNUE net failed to parse: {e}")))
        })
        .clone();
    *NET.write().unwrap() = Some(net);
}

pub fn load(path: &str) -> Result<(), String> {
    let buf = fs::read(path).map_err(|e| format!("reading '{path}': {e}"))?;
    let net = parse_net(&buf)?;
    *NET.write().unwrap() = Some(Arc::new(net));
    Ok(())
}

pub fn current_net() -> Option<Arc<Net>> {
    NET.read().unwrap().clone()
}

pub fn read_lock() -> RwLockReadGuard<'static, Option<Arc<Net>>> {
    NET.read().unwrap()
}

// ================= Loading =================

/// A 64-byte aligned, fixed-length, zero-initialised buffer of plain numbers.
/// Weight rows then start on a cache line, so no SIMD load splits one.
///
/// Buffers of 2 MiB or more are 2 MiB aligned and, on Linux, marked for
/// transparent huge pages: the feature-transformer rows are scattered over
/// 180 MB, and with 4 KiB pages nearly every row fetch is also a TLB miss.
/// See `zero_huge` for what happens when the system is short of huge pages.
pub struct AlignedBuf<T: Copy> {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
    len: usize,
    _t: std::marker::PhantomData<T>,
}

// SAFETY: AlignedBuf owns its allocation exclusively, like a Vec<T> of plain data.
unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

const HUGE_PAGE: usize = 2 << 20;

#[cfg(target_os = "linux")]
fn advise_huge_pages(ptr: *mut u8, bytes: usize) {
    unsafe extern "C" {
        fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
    }
    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    // Best effort: if THP is disabled this fails harmlessly.
    // SAFETY: [ptr, ptr + bytes) is a live allocation we own, aligned to 2 MiB.
    unsafe { madvise(ptr as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE) };
}

#[cfg(not(target_os = "linux"))]
fn advise_huge_pages(_: *mut u8, _: usize) {}

/// Free huge pages (2 MiB blocks) the kernel can hand out without any work.
#[cfg(target_os = "linux")]
fn free_huge_pages() -> usize {
    fs::read_to_string("/proc/buddyinfo").map_or(0, |s| count_huge_blocks(&s))
}

#[cfg(not(target_os = "linux"))]
fn free_huge_pages() -> usize {
    0
}

/// `/proc/buddyinfo` has a line per memory zone, `Node 0, zone Normal n0 n1 ...`,
/// where `nk` counts the free blocks of 2^k pages. A huge page is 2^9 pages.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn count_huge_blocks(buddyinfo: &str) -> usize {
    let zone = |line: &str| -> usize {
        let counts = line.split_whitespace().skip(4).map(|n| n.parse().unwrap_or(0));
        counts.enumerate().skip(9).map(|(order, n): (usize, usize)| n << (order - 9)).sum()
    };
    buddyinfo.lines().map(zone).sum()
}

/// Leave this many free huge pages alone; the last ones may not be usable.
const HUGE_PAGE_RESERVE: usize = 32;

/// Zero a fresh 2 MiB-aligned buffer, on huge pages as far as there are free ones.
///
/// Without free ones the kernel would compact memory on every fault, which can stall
/// startup for minutes. The rest of the buffer then gets ordinary pages, and is only
/// marked afterwards, for the kernel to merge in the background.
///
/// # Safety
/// `[raw, raw + size)` must be a live allocation, with both a multiple of 2 MiB.
unsafe fn zero_huge(raw: *mut u8, size: usize) {
    // In steps of 16 MiB, as other processes take memory too.
    for off in (0..size).step_by(8 * HUGE_PAGE) {
        let step = (size - off).min(8 * HUGE_PAGE);
        // SAFETY: off < size.
        let part = unsafe { raw.add(off) };
        let huge = free_huge_pages() >= HUGE_PAGE_RESERVE + step / HUGE_PAGE;
        if huge {
            advise_huge_pages(part, step);
        }
        // SAFETY: [part, part + step) is inside the caller's allocation.
        unsafe { std::ptr::write_bytes(part, 0, step) };
        if !huge {
            advise_huge_pages(part, step);
        }
    }
}

impl<T: Copy> AlignedBuf<T> {
    fn zeroed(len: usize) -> Self {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        let huge = bytes >= HUGE_PAGE;
        let (size, align) = if huge { (bytes.next_multiple_of(HUGE_PAGE), HUGE_PAGE) } else { (bytes, 64) };
        let layout = std::alloc::Layout::from_size_align(size, align).expect("weight buffer layout");

        let raw = unsafe { std::alloc::alloc(layout) };
        let Some(ptr) = std::ptr::NonNull::new(raw) else { std::alloc::handle_alloc_error(layout) };

        unsafe { if huge { zero_huge(raw, size) } else { std::ptr::write_bytes(raw, 0, size) } };
        AlignedBuf { ptr, layout, len, _t: std::marker::PhantomData }
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {

        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

impl<T: Copy> From<Vec<T>> for AlignedBuf<T> {
    fn from(v: Vec<T>) -> Self {
        let mut out = Self::zeroed(v.len());
        out.copy_from_slice(&v);
        out
    }
}

impl<T: Copy> std::ops::Deref for AlignedBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {

        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr() as *const T, self.len) }
    }
}

impl<T: Copy> std::ops::DerefMut for AlignedBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {

        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr() as *mut T, self.len) }
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    off: usize,
}

impl Reader<'_> {
    fn take(&mut self, bytes: usize) -> &[u8] {
        let s = &self.buf[self.off..self.off + bytes];
        self.off += bytes;
        s
    }

    fn i16s(&mut self, n: usize) -> AlignedBuf<i16> {
        let mut out = AlignedBuf::zeroed(n);
        for (o, b) in out.iter_mut().zip(self.take(2 * n).chunks_exact(2)) {
            *o = i16::from_le_bytes([b[0], b[1]]);
        }
        out
    }

    fn i8s(&mut self, n: usize) -> Vec<i8> {
        self.take(n).iter().map(|&b| b as i8).collect()
    }

    fn f32s(&mut self, n: usize) -> Vec<f32> {
        self.take(4 * n).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }
}

/// Size of a bullet export of this architecture, before bullet's padding to 64 bytes.
const NET_BYTES: usize = 2 * (HALFKA_INPUTS * FT + PP_INPUTS * FT + FT)
    + OUTPUT_BUCKETS * (L1 * FT + 4 * L1 + L2 * 2 * L1 + 4 * L2 + SKIP + 4);

fn parse_net(buf: &[u8]) -> Result<Net, String> {
    if buf.len() < NET_BYTES || buf.len() >= NET_BYTES + 64 {
        return Err(format!(
            "net data is {} bytes, expected {NET_BYTES} (+ up to 63 bytes padding) for an erebus-large \
             net: (HalfKAv2_hm 768x{HALFKA_BUCKETS} + threats/pawn-pairs {PP_INPUTS} -> {FT}, pairwise) \
             x 2 -> {L1} -> {L2} -> 1 with {OUTPUT_BUCKETS} output buckets. This is a different \
             architecture (an older midlevel/mini net?) or a truncated file.",
            buf.len()
        ));
    }

    let mut r = Reader { buf, off: 0 };
    let l0h = r.i16s(HALFKA_INPUTS * FT);
    let l0p = r.i16s(PP_INPUTS * FT);
    let l0b = r.i16s(FT);
    let l1w = r.i8s(OUTPUT_BUCKETS * L1 * FT);
    let l1b = r.f32s(OUTPUT_BUCKETS * L1);
    let l2w = r.i8s(OUTPUT_BUCKETS * L2 * 2 * L1);
    let l2b = r.f32s(OUTPUT_BUCKETS * L2);
    let l3w = r.i8s(OUTPUT_BUCKETS * SKIP);
    let l3b = r.f32s(OUTPUT_BUCKETS);
    debug_assert_eq!(r.off, NET_BYTES);

    if [&l1b, &l2b, &l3b].iter().any(|v| v.iter().any(|x| !x.is_finite())) {
        return Err("the float biases contain NaN or infinity -- the net is corrupt or diverged in training".into());
    }

    let nz = l0h.iter().filter(|&&x| x != 0).count();
    let nz_frac = nz as f64 / l0h.len().max(1) as f64;
    if nz_frac < 0.01 {
        return Err(format!(
            "feature-transformer weights are {:.3}% non-zero ({nz}/{} values) -- this is not a \
             trained net. Every position would evaluate to the same constant.",
            nz_frac * 100.0,
            l0h.len(),
        ));
    }

    let mut l1w_pairs = AlignedBuf::<i16>::zeroed(l1w.len());
    for b in 0..OUTPUT_BUCKETS {
        for o in 0..L1 {
            for i in 0..FT {
                let (p, k) = (i / 2, i % 2);
                l1w_pairs[((b * FT / 2 + p) * L1 + o) * 2 + k] = l1w[(b * L1 + o) * FT + i] as i16;
            }
        }
    }

    let mut l2w_t = vec![0f32; l2w.len()];
    for b in 0..OUTPUT_BUCKETS {
        for j in 0..L2 {
            for k in 0..2 * L1 {
                l2w_t[(b * 2 * L1 + k) * L2 + j] = l2w[(b * L2 + j) * 2 * L1 + k] as f32 / QB;
            }
        }
    }
    let l3w: Vec<f32> = l3w.iter().map(|&w| w as f32 / QB).collect();

    Ok(Net {
        l0h,
        l0p,
        l0b,
        l1w: l1w_pairs,
        l1b: l1b.into(),
        l2w: l2w_t.into(),
        l2b: l2b.into(),
        l3w: l3w.into(),
        l3b: l3b.into(),
    })
}

#[inline(always)]
pub fn king_bucket(perspective: Color, king_sq: u8) -> u8 {
    match perspective {
        Color::White => king_sq,
        Color::Black => king_sq ^ 56,
    }
}

const KING_BASE: [usize; 64] = {
    let mut t = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = sq % 8;
        let mf = if f > 3 { 7 - f } else { f };
        t[sq] = 768 * ((sq / 8) * 4 + mf);
        sq += 1;
    }
    t
};

#[inline(always)]
fn halfka_index(perspective: Color, king: u8, piece: usize, color: usize, sq: u8) -> usize {
    let (rel_color, rel_sq) = match perspective {
        Color::White => (color, sq),
        Color::Black => (color ^ 1, sq ^ 56),
    };
    let flip = if king % 8 > 3 { 7 } else { 0 };
    KING_BASE[king as usize] + 384 * rel_color + 64 * piece + (rel_sq ^ flip) as usize
}

#[inline(always)]
pub fn output_bucket(piece_count: u32) -> usize {
    const DIV: u32 = 32u32.div_ceil(OUTPUT_BUCKETS as u32);
    ((piece_count.saturating_sub(2) / DIV) as usize).min(OUTPUT_BUCKETS - 1)
}

const NONE: u16 = u16::MAX;

struct ThreatTables {

    attacks: [[u64; 64]; 4],

    index: [[u16; 64]; 4],
    count: [usize; 4],

    targets: [[u16; 12]; 4],
    pawn_targets: [u16; 12],

    offsets: [usize; 5],
}

const fn knight_mask(sq: usize) -> u64 {
    let n = 1u64 << sq;
    let h1 = ((n >> 1) & 0x7f7f_7f7f_7f7f_7f7f) | ((n << 1) & 0xfefe_fefe_fefe_fefe);
    let h2 = ((n >> 2) & 0x3f3f_3f3f_3f3f_3f3f) | ((n << 2) & 0xfcfc_fcfc_fcfc_fcfc);
    (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8)
}

const fn ray_mask(sq: usize, dirs: [(i32, i32); 4]) -> u64 {
    let mut m = 0u64;
    let mut d = 0;
    while d < 4 {
        let (mut r, mut f) = ((sq / 8) as i32 + dirs[d].0, (sq % 8) as i32 + dirs[d].1);
        while r >= 0 && r < 8 && f >= 0 && f < 8 {
            m |= 1u64 << (r * 8 + f);
            r += dirs[d].0;
            f += dirs[d].1;
        }
        d += 1;
    }
    m
}

const fn make_targets(valid: &[usize]) -> [u16; 12] {
    let mut t = [NONE; 12];
    let mut i = 0;
    while i < valid.len() {
        t[valid[i]] = i as u16;
        t[valid[i] + 6] = (i + valid.len()) as u16;
        i += 1;
    }
    t
}

const fn build_threats() -> ThreatTables {
    const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
    const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const P: usize = 0;
    const N: usize = 1;
    const B: usize = 2;
    const R: usize = 3;
    const Q: usize = 4;

    let mut attacks = [[0u64; 64]; 4];
    let mut index = [[0u16; 64]; 4];
    let mut count = [0usize; 4];
    let mut sq = 0;
    while sq < 64 {
        let b = ray_mask(sq, DIAG);
        let r = ray_mask(sq, ORTH);
        let masks = [knight_mask(sq), b, r, b | r];
        let mut k = 0;
        while k < 4 {
            attacks[k][sq] = masks[k];
            index[k][sq] = count[k] as u16;
            count[k] += masks[k].count_ones() as usize;
            k += 1;
        }
        sq += 1;
    }

    let targets = [
        make_targets(&[P, N, B, R, Q]),
        make_targets(&[P, N, B, R]),
        make_targets(&[P, N, B, R]),
        make_targets(&[P, N, B, R, Q]),
    ];
    let slots = [10, 8, 8, 10];
    let mut offsets = [4 * 84; 5];
    let mut k = 0;
    while k < 4 {
        offsets[k + 1] = offsets[k] + slots[k] * count[k];
        k += 1;
    }

    ThreatTables { attacks, index, count, targets, pawn_targets: make_targets(&[N, R]), offsets }
}

static THREATS: ThreatTables = build_threats();

#[inline(always)]
fn threat_index(piece: usize, src: usize, dest: usize, target: usize) -> Option<usize> {
    let t = &THREATS;
    if piece == 0 {
        let slot = t.pawn_targets[target];
        if slot == NONE {
            return None;
        }

        let toward_a = if dest > src { 7 } else { 9 };
        let id = if dest.abs_diff(src) == toward_a { 0 } else { 1 };
        let attack = 2 * (src % 8) + id - 1;
        Some(slot as usize * 84 + (src / 8 - 1) * 14 + attack)
    } else {
        let k = piece - 1;
        let slot = t.targets[k][target];
        if slot == NONE || (dest > src && target % 6 == piece) {
            return None;
        }
        let idx = t.index[k][src] as usize + (t.attacks[k][src] & ((1u64 << dest) - 1)).count_ones() as usize;
        Some(t.offsets[k] + slot as usize * t.count[k] + idx)
    }
}

#[derive(Clone)]
pub struct FeatList {
    n: u16,
    f: [u16; MAX_PP],
}

impl FeatList {
    fn new() -> Self {
        FeatList { n: 0, f: [0; MAX_PP] }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u16] {
        &self.f[..self.n as usize]
    }

    #[inline(always)]
    fn push(&mut self, feat: usize) {

        if (self.n as usize) < MAX_PP {
            self.f[self.n as usize] = feat as u16;
            self.n += 1;
        }
    }
}

impl PartialEq for FeatList {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for FeatList {}

impl std::fmt::Debug for FeatList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

#[inline(always)]
fn mirror_files(bb: u64) -> u64 {
    bb.swap_bytes().reverse_bits()
}

/// Pawn pairs within three files (the trainer's `collect_pairs` with

fn collect_pairs(ours: u64, theirs: u64, out: &mut FeatList) {
    #[inline(always)]
    fn band(sq: usize) -> u64 {
        let f = sq & 7;
        let mut m = FILE_A << f;
        if f > 0 { m |= FILE_A << (f - 1); }
        if f < 7 { m |= FILE_A << (f + 1); }
        m
    }
    #[inline(always)]
    fn id(colour: usize, sq: usize) -> usize {
        colour * 48 + sq - 8
    }
    #[inline(always)]
    fn pair(a: usize, b: usize) -> usize {
        let (lo, hi) = (a.min(b), a.max(b));
        hi * (hi - 1) / 2 + lo
    }

    for (colour, bb) in [(0, ours), (1, theirs)] {
        let mut outer = bb;
        while outer != 0 {
            let a = outer.trailing_zeros() as usize;
            outer &= outer - 1;
            let mut inner = outer & band(a);
            while inner != 0 {
                let b = inner.trailing_zeros() as usize;
                inner &= inner - 1;
                out.push(pair(id(colour, a), id(colour, b)));
            }
        }
    }
    let mut us = ours;
    while us != 0 {
        let a = us.trailing_zeros() as usize;
        us &= us - 1;
        let mut them = theirs & band(a);
        while them != 0 {
            let b = them.trailing_zeros() as usize;
            them &= them - 1;
            out.push(pair(id(0, a), id(1, b)));
        }
    }
}

pub fn pp_features(pieces: &[[u64; 6]; 2], perspective: Color, out: &mut FeatList) {
    out.n = 0;

    let (us, flip) = match perspective {
        Color::White => (0, false),
        Color::Black => (1, true),
    };
    let mut bb = [[0u64; 6]; 2];
    for (side, row) in bb.iter_mut().enumerate() {
        for (pt, b) in row.iter_mut().enumerate() {
            let v = pieces[side ^ us][pt];
            *b = if flip { v.swap_bytes() } else { v };
        }
    }

    let king = bb[0][Piece::King as usize].trailing_zeros() as usize;
    let mirror = king % 8 > 3;
    let mask = if mirror { 7 } else { 0 };

    let mut code = [0u8; 64];
    let mut occ = 0u64;
    for (side, row) in bb.iter().enumerate() {
        for (pt, &b) in row.iter().enumerate() {
            occ |= b;
            let mut x = b;
            while x != 0 {
                code[x.trailing_zeros() as usize] = (6 * side + pt) as u8;
                x &= x - 1;
            }
        }
    }

    for (side, row) in bb.iter().enumerate() {
        let base = PAIR_INPUTS + THREAT_SIDE * side;
        for (pt, &pcs) in row.iter().enumerate().take(5) {
            let mut x = pcs;
            while x != 0 {
                let sq = x.trailing_zeros() as usize;
                x &= x - 1;
                let b = 1u64 << sq;
                let atk = match pt {
                    0 if side == 0 => ((b << 7) & NOT_FILE_H) | ((b << 9) & NOT_FILE_A),
                    0 => ((b >> 9) & NOT_FILE_H) | ((b >> 7) & NOT_FILE_A),
                    1 => KNIGHT_ATTACKS[sq],
                    2 => MAGICS.bishop_attacks(sq as u8, occ),
                    3 => MAGICS.rook_attacks(sq as u8, occ),
                    _ => MAGICS.queen_attacks(sq as u8, occ),
                } & occ;
                let mut a = atk;
                while a != 0 {
                    let dest = a.trailing_zeros() as usize;
                    a &= a - 1;
                    if let Some(i) = threat_index(pt, sq ^ mask, dest ^ mask, code[dest] as usize) {
                        out.push(base + i);
                    }
                }
            }
        }
    }

    let (mut ours, mut theirs) = (bb[0][Piece::Pawn as usize], bb[1][Piece::Pawn as usize]);
    if mirror {
        ours = mirror_files(ours);
        theirs = mirror_files(theirs);
    }
    collect_pairs(ours, theirs, out);
}

const EMPTY: u8 = 12;

#[derive(Clone)]
struct BoardView {
    pieces: [[u64; 6]; 2],
    occ: u64,
    code: [u8; 64],
}

impl BoardView {
    fn new(pieces: &[[u64; 6]; 2]) -> Self {
        let mut code = [EMPTY; 64];
        let mut occ = 0;
        for (c, row) in pieces.iter().enumerate() {
            for (pt, &b) in row.iter().enumerate() {
                occ |= b;
                let mut x = b;
                while x != 0 {
                    code[x.trailing_zeros() as usize] = (6 * c + pt) as u8;
                    x &= x - 1;
                }
            }
        }
        BoardView { pieces: *pieces, occ, code }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RawThreat {
    a: u8,
    t: u8,
    att: u8,
    tgt: u8,
}

#[inline(always)]
fn piece_attacks(colour: usize, pt: usize, sq: usize, occ: u64) -> u64 {
    let b = 1u64 << sq;
    match pt {
        0 if colour == 0 => ((b << 7) & NOT_FILE_H) | ((b << 9) & NOT_FILE_A),
        0 => ((b >> 9) & NOT_FILE_H) | ((b >> 7) & NOT_FILE_A),
        1 => KNIGHT_ATTACKS[sq],
        2 => MAGICS.bishop_attacks(sq as u8, occ),
        3 => MAGICS.rook_attacks(sq as u8, occ),
        4 => MAGICS.queen_attacks(sq as u8, occ),
        _ => 0,
    }
}

#[inline(always)]
fn threats_from(v: &BoardView, a: usize, out: &mut Vec<RawThreat>) {
    let att = v.code[a];
    if att == EMPTY || att % 6 == 5 {
        return;
    }
    let mut x = piece_attacks((att / 6) as usize, (att % 6) as usize, a, v.occ) & v.occ;
    while x != 0 {
        let t = x.trailing_zeros() as usize;
        x &= x - 1;
        let tgt = v.code[t];
        if tgt % 6 != 5 {
            out.push(RawThreat { a: a as u8, t: t as u8, att, tgt });
        }
    }
}

#[inline(always)]
fn changed_squares(old: &BoardView, new: &BoardView) -> u64 {
    let mut s = 0;
    for c in 0..2 {
        for pt in 0..6 {
            s |= old.pieces[c][pt] ^ new.pieces[c][pt];
        }
    }
    s
}

fn raw_threat_delta(old: &BoardView, new: &BoardView, changed: u64, subs: &mut Vec<RawThreat>, adds: &mut Vec<RawThreat>) {

    let p = &old.pieces;
    let diag = (p[0][2] | p[0][4] | p[1][2] | p[1][4]) & !changed;
    let orth = (p[0][3] | p[0][4] | p[1][3] | p[1][4]) & !changed;
    let mut sliders = 0;
    let mut x = changed;
    while x != 0 {
        let s = x.trailing_zeros() as u8;
        x &= x - 1;
        if diag != 0 {
            sliders |= (MAGICS.bishop_attacks(s, old.occ) | MAGICS.bishop_attacks(s, new.occ)) & diag;
        }
        if orth != 0 {
            sliders |= (MAGICS.rook_attacks(s, old.occ) | MAGICS.rook_attacks(s, new.occ)) & orth;
        }
    }
    let attackers = changed | sliders;

    for (v, out) in [(old, subs), (new, adds)] {
        let mut a = attackers & v.occ;
        while a != 0 {
            let sq = a.trailing_zeros() as usize;
            a &= a - 1;
            threats_from(v, sq, out);
        }

        let knights = (v.pieces[0][1] | v.pieces[1][1]) & !attackers;
        let wp = v.pieces[0][0] & !attackers;
        let bp = v.pieces[1][0] & !attackers;
        let mut t = changed & v.occ;
        while t != 0 {
            let sq = t.trailing_zeros() as usize;
            t &= t - 1;
            let tgt = v.code[sq];
            if tgt % 6 == 5 {
                continue;
            }
            let b = 1u64 << sq;
            let from_white = ((b >> 7) & NOT_FILE_A) | ((b >> 9) & NOT_FILE_H);
            let from_black = ((b << 7) & NOT_FILE_H) | ((b << 9) & NOT_FILE_A);
            let mut src = (KNIGHT_ATTACKS[sq] & knights) | (from_white & wp) | (from_black & bp);
            while src != 0 {
                let a = src.trailing_zeros() as usize;
                src &= src - 1;
                out.push(RawThreat { a: a as u8, t: sq as u8, att: v.code[a], tgt });
            }
        }
    }
}

#[inline(always)]
fn map_threat(r: RawThreat, perspective: Color, mask: usize) -> Option<u16> {
    let pc = perspective as u8;
    let x = mask ^ if perspective == Color::Black { 56 } else { 0 };
    let side = (r.att / 6 != pc) as usize;
    let target = 6 * (r.tgt / 6 != pc) as usize + (r.tgt % 6) as usize;
    threat_index((r.att % 6) as usize, r.a as usize ^ x, r.t as usize ^ x, target)
        .map(|i| (PAIR_INPUTS + THREAT_SIDE * side + i) as u16)
}

fn pair_delta(v: &BoardView, changed: u64, perspective: Color, mirror: bool, out: &mut Vec<u16>) {
    let tf = |b: u64| {
        let b = if perspective == Color::Black { b.swap_bytes() } else { b };
        if mirror { mirror_files(b) } else { b }
    };
    let us = perspective as usize;
    let pawns = [tf(v.pieces[us][0]), tf(v.pieces[us ^ 1][0])];
    let all = pawns[0] | pawns[1];
    let ch = tf(changed);
    let id = |sq: usize| (if pawns[0] >> sq & 1 != 0 { 0 } else { 48 }) + sq - 8;
    let mut x = all & ch;
    while x != 0 {
        let a = x.trailing_zeros() as usize;
        x &= x - 1;
        let f = a & 7;
        let mut band = FILE_A << f;
        if f > 0 { band |= FILE_A << (f - 1); }
        if f < 7 { band |= FILE_A << (f + 1); }

        let mut y = all & band & !(1u64 << a) & !(ch & ((1u64 << a) - 1)) ;
        let ia = id(a);
        while y != 0 {
            let b = y.trailing_zeros() as usize;
            y &= y - 1;
            let ib = id(b);
            let (lo, hi) = (ia.min(ib), ia.max(ib));
            out.push((hi * (hi - 1) / 2 + lo) as u16);
        }
    }
}

#[derive(Clone, Default)]
pub struct DeltaScratch {

    views: [Option<BoardView>; 2],
    raw_old: Vec<RawThreat>,
    raw_new: Vec<RawThreat>,
    subs: Vec<u16>,
    adds: Vec<u16>,
}

fn cancel_common<T: Ord + Copy>(a: &mut Vec<T>, b: &mut Vec<T>) {
    a.sort_unstable();
    b.sort_unstable();
    let (mut i, mut j, mut wa, mut wb) = (0, 0, 0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            a[wa] = a[i];
            wa += 1;
            i += 1;
        } else {
            b[wb] = b[j];
            wb += 1;
            j += 1;
        }
    }
    while i < a.len() { a[wa] = a[i]; wa += 1; i += 1; }
    while j < b.len() { b[wb] = b[j]; wb += 1; j += 1; }
    a.truncate(wa);
    b.truncate(wb);
}

#[derive(Clone, PartialEq, Eq, Debug)]
#[repr(C, align(64))]
pub struct Accumulator {

    pub psq: [i16; FT],

    pub thr: [i16; FT],

    pub bucket: u8,
}

impl Accumulator {
    pub fn zeroed() -> Self {
        Accumulator { psq: [0; FT], thr: [0; FT], bucket: 0 }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DualAccumulator {
    pub white: Accumulator,
    pub black: Accumulator,
}

impl DualAccumulator {
    pub fn zeroed() -> Self {
        DualAccumulator { white: Accumulator::zeroed(), black: Accumulator::zeroed() }
    }

    #[inline(always)]
    pub fn get(&self, perspective: Color) -> &Accumulator {
        match perspective {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }

    #[inline(always)]
    pub fn get_mut(&mut self, perspective: Color) -> &mut Accumulator {
        match perspective {
            Color::White => &mut self.white,
            Color::Black => &mut self.black,
        }
    }
}

pub type FeatDelta = (Piece, Color, u8, bool);

#[derive(Clone)]
struct Pending {
    feats:   [FeatDelta; 4],
    n:       u8,

    refresh: u8,
    buckets: [u8; 2],

    pieces:  [[u64; 6]; 2],
}

impl Pending {
    fn empty() -> Self {
        Pending {
            feats:   [(Piece::Pawn, Color::White, 0, false); 4],
            n:       0,
            refresh: 0,
            buckets: [0; 2],
            pieces:  [[0; 6]; 2],
        }
    }
}

#[derive(Clone)]
pub struct AccStack {
    accs: Vec<DualAccumulator>,
    meta: Vec<Pending>,
    top: usize,
    clean: usize,
    scratch: DeltaScratch,
}

impl AccStack {
    pub fn new() -> Self {
        AccStack {
            accs: vec![DualAccumulator::zeroed()],
            meta: vec![Pending::empty()],
            top: 0,
            clean: 0,
            scratch: DeltaScratch::default(),
        }
    }

    pub fn reset(&mut self, net: &Net, sq_piece: &[Option<(Piece, Color)>; 64]) {
        self.top = 0;
        self.clean = 0;
        refresh_all(net, sq_piece, &mut self.accs[0]);
        self.meta[0].buckets = [self.accs[0].white.bucket, self.accs[0].black.bucket];
        self.meta[0].pieces = pieces_from_squares(sq_piece);
    }

    #[inline(always)]
    pub fn bucket(&self, perspective: Color) -> u8 {
        self.meta[self.top].buckets[perspective as usize]
    }

    #[inline]
    pub fn push(&mut self, feats: &[FeatDelta], refresh: u8, buckets: [u8; 2], pieces: &[[u64; 6]; 2]) {
        if self.top + 1 == self.accs.len() {
            self.accs.push(DualAccumulator::zeroed());
            self.meta.push(Pending::empty());
        }
        self.top += 1;
        let m = &mut self.meta[self.top];
        m.feats[..feats.len()].copy_from_slice(feats);
        m.n = feats.len() as u8;
        m.refresh = refresh;
        m.buckets = buckets;
        m.pieces = *pieces;
    }

    #[inline]
    pub fn pop(&mut self) -> bool {
        if self.top == 0 {
            return false;
        }
        self.top -= 1;
        self.clean = self.clean.min(self.top);
        true
    }

    #[inline]
    pub fn current(&mut self, net: &Net, cache: &mut BucketCache) -> &DualAccumulator {
        while self.clean < self.top {
            let i = self.clean + 1;
            let (done, pending) = self.accs.split_at_mut(i);
            let (parent, child) = (&done[i - 1], &mut pending[0]);
            let (pm, m) = (&self.meta[i - 1], &self.meta[i]);
            let sc = &mut self.scratch;
            let old = match sc.views.iter_mut().find(|v| v.as_ref().is_some_and(|v| v.pieces == pm.pieces)) {
                Some(v) => v.take().unwrap(),
                None => BoardView::new(&pm.pieces),
            };
            let new = BoardView::new(&m.pieces);
            let changed = changed_squares(&old, &new);
            sc.raw_old.clear();
            sc.raw_new.clear();
            let mut have_raw = false;
            for persp in [Color::White, Color::Black] {
                let acc = child.get_mut(persp);
                let par = parent.get(persp);
                if m.refresh & (1 << persp as u8) != 0 {
                    refresh_cached(net, cache, &m.pieces, persp, acc);
                } else {
                    update_psq(net, persp, par, acc, &m.feats[..m.n as usize]);
                }

                let king = |v: &BoardView| v.pieces[persp as usize][Piece::King as usize].trailing_zeros() % 8 > 3;
                let mirror = king(&new);
                if mirror != king(&old) {

                    rebuild_thr(net, &m.pieces, persp, acc);
                    continue;
                }
                if !have_raw {
                    raw_threat_delta(&old, &new, changed, &mut sc.raw_old, &mut sc.raw_new);

                    cancel_common(&mut sc.raw_old, &mut sc.raw_new);
                    have_raw = true;
                }
                let mask = if mirror { 7 } else { 0 };
                sc.subs.clear();
                sc.adds.clear();
                sc.subs.extend(sc.raw_old.iter().filter_map(|&r| map_threat(r, persp, mask)));
                sc.adds.extend(sc.raw_new.iter().filter_map(|&r| map_threat(r, persp, mask)));
                if (old.pieces[0][0] | old.pieces[1][0] | new.pieces[0][0] | new.pieces[1][0]) & changed != 0 {
                    pair_delta(&old, changed, persp, mirror, &mut sc.subs);
                    pair_delta(&new, changed, persp, mirror, &mut sc.adds);
                }
                apply_rows(acc.thr.as_mut_ptr(), par.thr.as_ptr(), &net.l0p, &sc.adds, &sc.subs);
            }
            sc.views = [Some(old), Some(new)];
            self.clean = i;
        }
        &self.accs[self.top]
    }
}

const EVAL_CACHE_BITS: u32 = 16;

#[derive(Clone)]
pub struct EvalCache {
    slots: Box<[Cell<u64>]>,
}

impl EvalCache {
    pub fn new() -> Self {
        EvalCache { slots: (0..1usize << EVAL_CACHE_BITS).map(|_| Cell::new(0)).collect() }
    }

    pub fn clear(&mut self) {
        for s in self.slots.iter() {
            s.set(0);
        }
    }

    #[inline(always)]
    fn slot(&self, hash: u64) -> &Cell<u64> {
        &self.slots[hash as usize & ((1usize << EVAL_CACHE_BITS) - 1)]
    }

    #[inline(always)]
    fn probe(&self, hash: u64) -> Option<i32> {
        let e = self.slot(hash).get();
        (e >> 32 == hash >> 32 && e != 0).then_some(e as u32 as i32)
    }

    #[inline(always)]
    fn store(&self, hash: u64, eval: i32) {
        self.slot(hash).set((hash & 0xFFFF_FFFF_0000_0000) | eval as u32 as u64);
    }
}

#[inline]
fn apply_rows(dst: *mut i16, src: *const i16, table: &[i16], adds: &[u16], subs: &[u16]) {
    debug_assert!(adds.iter().chain(subs).all(|&f| (f as usize + 1) * FT <= table.len()));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe { return apply_rows_avx2(dst, src, table.as_ptr(), adds, subs) }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::is_x86_feature_detected!("avx2") {
        unsafe { return apply_rows_avx2(dst, src, table.as_ptr(), adds, subs) }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe { return apply_rows_neon(dst, src, table.as_ptr(), adds, subs) }
    #[allow(unreachable_code)]
    unsafe { apply_rows_scalar(dst, src, table.as_ptr(), adds, subs) }
}

const TILE: usize = 128;

#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn apply_rows_scalar(dst: *mut i16, src: *const i16, table: *const i16, adds: &[u16], subs: &[u16]) {
    for t in (0..FT).step_by(TILE) {
        let mut r = [0i16; TILE];
        std::ptr::copy_nonoverlapping(src.add(t), r.as_mut_ptr(), TILE);
        for &f in adds {
            let row = std::slice::from_raw_parts(table.add(f as usize * FT + t), TILE);
            for (a, &w) in r.iter_mut().zip(row) { *a = a.wrapping_add(w); }
        }
        for &f in subs {
            let row = std::slice::from_raw_parts(table.add(f as usize * FT + t), TILE);
            for (a, &w) in r.iter_mut().zip(row) { *a = a.wrapping_sub(w); }
        }
        std::ptr::copy_nonoverlapping(r.as_ptr(), dst.add(t), TILE);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn apply_rows_avx2(dst: *mut i16, src: *const i16, table: *const i16, adds: &[u16], subs: &[u16]) {
    use std::arch::x86_64::*;
    const REGS: usize = TILE / 16;
    for t in (0..FT).step_by(TILE) {
        let mut r = [_mm256_setzero_si256(); REGS];
        for (k, v) in r.iter_mut().enumerate() {
            *v = _mm256_loadu_si256(src.add(t + 16 * k) as *const __m256i);
        }
        for &f in adds {
            let row = table.add(f as usize * FT + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_add_epi16(*v, _mm256_load_si256(row.add(16 * k) as *const __m256i));
            }
        }
        for &f in subs {
            let row = table.add(f as usize * FT + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = _mm256_sub_epi16(*v, _mm256_load_si256(row.add(16 * k) as *const __m256i));
            }
        }
        for (k, v) in r.iter().enumerate() {
            _mm256_storeu_si256(dst.add(t + 16 * k) as *mut __m256i, *v);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn apply_rows_neon(dst: *mut i16, src: *const i16, table: *const i16, adds: &[u16], subs: &[u16]) {
    use std::arch::aarch64::*;

    const REGS: usize = TILE / 8;
    for t in (0..FT).step_by(TILE) {
        let mut r = [vdupq_n_s16(0); REGS];
        for (k, v) in r.iter_mut().enumerate() {
            *v = vld1q_s16(src.add(t + 8 * k));
        }
        for &f in adds {
            let row = table.add(f as usize * FT + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = vaddq_s16(*v, vld1q_s16(row.add(8 * k)));
            }
        }
        for &f in subs {
            let row = table.add(f as usize * FT + t);
            for (k, v) in r.iter_mut().enumerate() {
                *v = vsubq_s16(*v, vld1q_s16(row.add(8 * k)));
            }
        }
        for (k, v) in r.iter().enumerate() {
            vst1q_s16(dst.add(t + 8 * k), *v);
        }
    }
}

fn pieces_from_squares(sq_piece: &[Option<(Piece, Color)>; 64]) -> [[u64; 6]; 2] {
    let mut pieces = [[0u64; 6]; 2];
    for (sq, slot) in sq_piece.iter().enumerate() {
        if let Some((piece, color)) = *slot {
            pieces[color as usize][piece as usize] |= 1u64 << sq;
        }
    }
    pieces
}

fn halfka_features(pieces: &[[u64; 6]; 2], perspective: Color, king: u8, out: &mut [u16; 32]) -> usize {
    let mut n = 0;
    for (color, row) in pieces.iter().enumerate() {
        for (piece, &bb) in row.iter().enumerate() {
            let mut x = bb;
            while x != 0 && n < 32 {
                let sq = x.trailing_zeros() as u8;
                x &= x - 1;
                out[n] = halfka_index(perspective, king, piece, color, sq) as u16;
                n += 1;
            }
        }
    }
    n
}

fn perspective_king(pieces: &[[u64; 6]; 2], perspective: Color) -> u8 {
    let sq = pieces[perspective as usize][Piece::King as usize].trailing_zeros().min(63) as u8;
    king_bucket(perspective, sq)
}

fn rebuild_thr(net: &Net, pieces: &[[u64; 6]; 2], perspective: Color, acc: &mut Accumulator) {
    let mut feats = FeatList::new();
    pp_features(pieces, perspective, &mut feats);
    apply_rows(acc.thr.as_mut_ptr(), net.l0b.as_ptr(), &net.l0p, feats.as_slice(), &[]);
}

pub fn refresh_one(
    net: &Net,
    sq_piece: &[Option<(Piece, Color)>; 64],
    perspective: Color,
    acc: &mut Accumulator,
) {
    let pieces = pieces_from_squares(sq_piece);
    let king = perspective_king(&pieces, perspective);
    acc.bucket = king;

    let mut feats = [0u16; 32];
    let n = halfka_features(&pieces, perspective, king, &mut feats);
    let zero = [0i16; FT];
    apply_rows(acc.psq.as_mut_ptr(), zero.as_ptr(), &net.l0h, &feats[..n], &[]);

    rebuild_thr(net, &pieces, perspective, acc);

    #[cfg(debug_assertions)]
    {
        let mut psq = [0i32; FT];
        let mut thr = [0i32; FT];
        for h in 0..FT {
            thr[h] = net.l0b[h] as i32;
        }
        for &f in &feats[..n] {
            for h in 0..FT { psq[h] += net.l0h[f as usize * FT + h] as i32; }
        }
        let mut pp = FeatList::new();
        pp_features(&pieces, perspective, &mut pp);
        for &f in pp.as_slice() {
            for h in 0..FT { thr[h] += net.l0p[f as usize * FT + h] as i32; }
        }
        for h in 0..FT {
            for (name, wide, got) in [("psq", psq[h], acc.psq[h]), ("thr", thr[h], acc.thr[h])] {
                debug_assert!(
                    wide.abs() < i16::MAX as i32 - 256,
                    "NNUE {name}[{h}] = {wide} is within 256 of the i16 boundary -- this net is too hot \
                     for i16 accumulators",
                );
                debug_assert_eq!(wide as i16, got, "i16 {name} accumulator diverged at unit {h}");
            }
        }
    }
}

#[derive(Clone)]
pub struct BucketCache {
    entries: Box<[CacheEntry; 2 * 64]>,
}

#[derive(Clone)]
#[repr(C, align(64))]
struct CacheEntry {
    acc: [i16; FT],
    pieces: [[u64; 6]; 2],
    valid: bool,
}

impl BucketCache {
    pub fn new() -> Self {
        let empty = CacheEntry { acc: [0; FT], pieces: [[0; 6]; 2], valid: false };
        BucketCache { entries: Box::new(std::array::from_fn(|_| empty.clone())) }
    }

    pub fn clear(&mut self) {
        for e in self.entries.iter_mut() {
            e.valid = false;
        }
    }
}

pub fn refresh_cached(
    net: &Net,
    cache: &mut BucketCache,
    pieces: &[[u64; 6]; 2],
    perspective: Color,
    acc: &mut Accumulator,
) {
    let king = perspective_king(pieces, perspective);
    let e = &mut cache.entries[perspective as usize * 64 + king as usize];
    if !e.valid {
        e.acc = [0; FT];
        e.pieces = [[0; 6]; 2];
        e.valid = true;
    }
    let (mut adds, mut subs) = ([0u16; 32], [0u16; 32]);
    let (mut na, mut ns) = (0, 0);
    for color in 0..2 {
        for piece in 0..6 {
            let (now, old) = (pieces[color][piece], e.pieces[color][piece]);
            let mut added = now & !old;
            while added != 0 && na < 32 {
                let sq = added.trailing_zeros() as u8;
                added &= added - 1;
                adds[na] = halfka_index(perspective, king, piece, color, sq) as u16;
                na += 1;
            }
            let mut removed = old & !now;
            while removed != 0 && ns < 32 {
                let sq = removed.trailing_zeros() as u8;
                removed &= removed - 1;
                subs[ns] = halfka_index(perspective, king, piece, color, sq) as u16;
                ns += 1;
            }
        }
    }
    e.pieces = *pieces;
    let p = e.acc.as_mut_ptr();
    apply_rows(p, p, &net.l0h, &adds[..na], &subs[..ns]);
    acc.psq = e.acc;
    acc.bucket = king;
}

fn update_psq(net: &Net, perspective: Color, parent: &Accumulator, child: &mut Accumulator, feats: &[FeatDelta]) {
    let king = parent.bucket;
    let (mut adds, mut subs) = ([0u16; 4], [0u16; 4]);
    let (mut na, mut ns) = (0, 0);
    for &(p, c, sq, add) in feats {
        let f = halfka_index(perspective, king, p as usize, c as usize, sq) as u16;
        if add {
            adds[na] = f;
            na += 1;
        } else {
            subs[ns] = f;
            ns += 1;
        }
    }
    child.bucket = king;
    apply_rows(child.psq.as_mut_ptr(), parent.psq.as_ptr(), &net.l0h, &adds[..na], &subs[..ns]);
}

pub fn refresh_all(
    net: &Net,
    sq_piece: &[Option<(Piece, Color)>; 64],
    dual: &mut DualAccumulator,
) {
    refresh_one(net, sq_piece, Color::White, &mut dual.white);
    refresh_one(net, sq_piece, Color::Black, &mut dual.black);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
static NZ_LUT: [[u16; 8]; 256] = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut k, mut b) = (0, 0);
        while b < 8 {
            if (m >> b) & 1 == 1 {
                t[m][k] = b as u16;
                k += 1;
            }
            b += 1;
        }
        m += 1;
    }
    t
};

#[inline]
fn pairwise(acc: &Accumulator, out: &mut [i16]) {
    for i in 0..L0 {
        let a = acc.psq[i].saturating_add(acc.thr[i]).clamp(0, QA) as u32;
        let b = acc.psq[i + L0].saturating_add(acc.thr[i + L0]).clamp(0, QA) as u32;
        out[i] = ((a * b) >> PROD_SHIFT) as i16;
    }
}

fn l1_scalar(c: &[i16; FT], w: &[i16], out: &mut [i32; L1]) {
    *out = [0; L1];
    for p in 0..FT / 2 {
        let (a, b) = (c[2 * p] as i32, c[2 * p + 1] as i32);
        if a == 0 && b == 0 {
            continue;
        }
        let row = &w[p * 2 * L1..(p + 1) * 2 * L1];
        for o in 0..L1 {
            out[o] += a * row[2 * o] as i32 + b * row[2 * o + 1] as i32;
        }
    }
}

#[inline]
fn l1_forward(us: &Accumulator, them: &Accumulator, w: &[i16], out: &mut [i32; L1]) {
    debug_assert!(w.len() >= FT * L1);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe { return l1_forward_avx2(us, them, w, out) }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::is_x86_feature_detected!("avx2") {
        unsafe { return l1_forward_avx2(us, them, w, out) }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe { return l1_forward_neon(us, them, w, out) }
    #[allow(unreachable_code)]
    {
        let mut c = [0i16; FT];
        pairwise(us, &mut c[..L0]);
        pairwise(them, &mut c[L0..]);
        l1_scalar(&c, w, out)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn l1_forward_avx2(us: &Accumulator, them: &Accumulator, w: &[i16], out: &mut [i32; L1]) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;
    let zero = _mm256_setzero_si256();
    let qa = _mm256_set1_epi16(QA);

    #[repr(C, align(64))]
    struct Buf([i16; FT]);
    let mut buf = MaybeUninit::<Buf>::uninit();
    let bp = buf.as_mut_ptr() as *mut i16;
    let mut list = MaybeUninit::<[u16; FT / 2 + 8]>::uninit();
    let lp = list.as_mut_ptr() as *mut u16;

    let mut count = 0usize;
    for (half, acc) in [us, them].into_iter().enumerate() {
        let (ps, ts) = (acc.psq.as_ptr(), acc.thr.as_ptr());
        for i in (0..L0).step_by(16) {
            let a = _mm256_adds_epi16(
                _mm256_load_si256(ps.add(i) as *const __m256i),
                _mm256_load_si256(ts.add(i) as *const __m256i),
            );
            let b = _mm256_adds_epi16(
                _mm256_load_si256(ps.add(i + L0) as *const __m256i),
                _mm256_load_si256(ts.add(i + L0) as *const __m256i),
            );
            let a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
            let b = _mm256_min_epi16(_mm256_max_epi16(b, zero), qa);

            let v = _mm256_srli_epi16::<{ PROD_SHIFT as i32 }>(_mm256_mullo_epi16(a, b));
            let at = half * L0 + i;
            _mm256_store_si256(bp.add(at) as *mut __m256i, v);

            let m = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(v, zero))) as usize;
            let idx = _mm_add_epi16(_mm_loadu_si128(NZ_LUT[m].as_ptr() as *const __m128i), _mm_set1_epi16((at / 2) as i16));
            _mm_storeu_si128(lp.add(count) as *mut __m128i, idx);
            count += m.count_ones() as usize;
        }
    }

    let pairs = bp as *const i32;
    let wp = w.as_ptr();
    let mut s = [zero; 4];
    for k in 0..count {
        let p = *lp.add(k) as usize;
        let cp = _mm256_set1_epi32(*pairs.add(p));
        let row = wp.add(p * 2 * L1) as *const __m256i;
        for (j, sj) in s.iter_mut().enumerate() {
            *sj = _mm256_add_epi32(*sj, _mm256_madd_epi16(cp, _mm256_load_si256(row.add(j))));
        }
    }
    for (j, sj) in s.iter().enumerate() {
        _mm256_storeu_si256(out.as_mut_ptr().add(8 * j) as *mut __m256i, *sj);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn l1_forward_neon(us: &Accumulator, them: &Accumulator, w: &[i16], out: &mut [i32; L1]) {
    use std::arch::aarch64::*;
    use std::mem::MaybeUninit;
    let zero = vdupq_n_s16(0);
    let qa = vdupq_n_s16(QA);
    let bits = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());

    #[repr(C, align(64))]
    struct Buf([i16; FT]);
    let mut buf = MaybeUninit::<Buf>::uninit();
    let bp = buf.as_mut_ptr() as *mut u16;
    let mut list = MaybeUninit::<[u16; FT / 2 + 8]>::uninit();
    let lp = list.as_mut_ptr() as *mut u16;

    let mut count = 0usize;
    for (half, acc) in [us, them].into_iter().enumerate() {
        let (ps, ts) = (acc.psq.as_ptr(), acc.thr.as_ptr());
        for i in (0..L0).step_by(16) {

            let act = |j: usize| {
                let v = vqaddq_s16(vld1q_s16(ps.add(j)), vld1q_s16(ts.add(j)));
                vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(v, zero), qa))
            };
            let prod = |j: usize| vshrq_n_u16::<{ PROD_SHIFT as i32 }>(vmulq_u16(act(j), act(j + L0)));
            let (v0, v1) = (prod(i), prod(i + 8));
            let at = half * L0 + i;
            vst1q_u16(bp.add(at), v0);
            vst1q_u16(bp.add(at + 8), v1);

            let (p0, p1) = (vreinterpretq_u32_u16(v0), vreinterpretq_u32_u16(v1));
            let nz = vcombine_u16(vmovn_u32(vtstq_u32(p0, p0)), vmovn_u32(vtstq_u32(p1, p1)));
            let m = vaddvq_u16(vandq_u16(nz, bits)) as usize;
            let idx = vaddq_u16(vld1q_u16(NZ_LUT[m].as_ptr()), vdupq_n_u16((at / 2) as u16));
            vst1q_u16(lp.add(count), idx);
            count += m.count_ones() as usize;
        }
    }

    const VECS: usize = L1 / 8;
    let pairs = bp as *const i32;
    let wp = w.as_ptr();
    let mut lo = [vdupq_n_s32(0); VECS];
    let mut hi = [vdupq_n_s32(0); VECS];
    for k in 0..count {
        let p = *lp.add(k) as usize;
        let c = vreinterpret_s16_s32(vdup_n_s32(*pairs.add(p)));
        let row = wp.add(p * 2 * L1);
        for j in 0..VECS {
            let int16x8x2_t(a, b) = vld2q_s16(row.add(16 * j));
            lo[j] = vmlal_lane_s16::<1>(vmlal_lane_s16::<0>(lo[j], vget_low_s16(a), c), vget_low_s16(b), c);
            hi[j] = vmlal_high_lane_s16::<1>(vmlal_high_lane_s16::<0>(hi[j], a, c), b, c);
        }
    }
    for j in 0..VECS {
        vst1q_s32(out.as_mut_ptr().add(8 * j), lo[j]);
        vst1q_s32(out.as_mut_ptr().add(8 * j + 4), hi[j]);
    }
}

#[inline]
fn float_layers(net: &Net, ob: usize, s: &[i32; L1]) -> i32 {
    let mut act = [0f32; SKIP];

    let l1b = &net.l1b[ob * L1..(ob + 1) * L1];
    for o in 0..L1 {
        let c = (s[o] as f32 * L1_SCALE + l1b[o]).clamp(0.0, 1.0);
        act[o] = c * c;
        act[L1 + o] = c;
    }

    let mut h2 = [0f32; L2];
    h2.copy_from_slice(&net.l2b[ob * L2..(ob + 1) * L2]);
    let l2w = &net.l2w[ob * 2 * L1 * L2..(ob + 1) * 2 * L1 * L2];
    for (k, row) in l2w.chunks_exact(L2).enumerate() {
        let a = act[k];
        if a == 0.0 {
            continue;
        }
        for j in 0..L2 {
            h2[j] += row[j] * a;
        }
    }
    for j in 0..L2 {
        let c = h2[j].clamp(0.0, 1.0);
        act[2 * L1 + j] = c * c;
        act[2 * L1 + L2 + j] = c;
    }

    let l3w = &net.l3w[ob * SKIP..(ob + 1) * SKIP];
    let mut lanes = [0f32; 8];
    for (w8, a8) in l3w.chunks_exact(8).zip(act.chunks_exact(8)) {
        for k in 0..8 {
            lanes[k] += w8[k] * a8[k];
        }
    }
    let out = net.l3b[ob] + lanes.iter().sum::<f32>();

    (out * SCALE) as i32
}

pub fn evaluate_with_net(net: &Net, acc: &DualAccumulator, stm: Color, piece_count: u32) -> i32 {
    let (us, them) = match stm {
        Color::White => (&acc.white, &acc.black),
        Color::Black => (&acc.black, &acc.white),
    };
    let ob = output_bucket(piece_count);

    let mut s = [0i32; L1];
    l1_forward(us, them, &net.l1w[ob * FT * L1..(ob + 1) * FT * L1], &mut s);
    float_layers(net, ob, &s)
}

pub fn evaluate(board: &mut Board) -> i32 {
    let hash = board.hash;
    if let Some(e) = board.eval_cache().probe(hash) {
        return e;
    }
    let stm = board.side;
    let piece_count = board.occupied().count_ones();
    let (net, acc) = board.nnue_state().expect("NNUE net not loaded");
    let e = evaluate_with_net(net, acc, stm, piece_count);
    board.eval_cache().store(hash, e);
    e
}

#[cfg(test)]
pub fn dump_features(sq_piece: &[Option<(Piece, Color)>; 64]) -> [Vec<usize>; 2] {
    let pieces = pieces_from_squares(sq_piece);
    [Color::White, Color::Black].map(|persp| {
        let king = perspective_king(&pieces, persp);
        let mut hk = [0u16; 32];
        let n = halfka_features(&pieces, persp, king, &mut hk);
        let mut pp = FeatList::new();
        pp_features(&pieces, persp, &mut pp);
        let mut v: Vec<usize> = hk[..n].iter().map(|&f| f as usize).collect();
        v.sort_unstable();
        let mut t: Vec<usize> = pp.as_slice().iter().map(|&f| HALFKA_INPUTS + f as usize).collect();
        t.sort_unstable();
        v.extend(t);
        v
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn board_from(fen: &str) -> Board {
        Board::from_fen(fen).expect("valid fen")
    }

    fn xorshift(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    #[test]
    fn huge_blocks_are_counted_from_buddyinfo() {
        let info = "Node 0, zone      DMA      0      0      0      0      0      0      0      0      1      1      2 \n\
                    Node 0, zone   Normal    100     50     20     10      9      8      7      6      5      4      3 \n";
        assert_eq!(count_huge_blocks(info), (1 + 2 * 2) + (4 + 2 * 3));
        assert_eq!(count_huge_blocks(""), 0);
    }

    #[test]
    fn embedded_net_parses() {
        let raw = embedded_net();
        assert!(parse_net(&raw).is_ok());
        assert!(parse_net(&raw[..NET_BYTES - 1]).is_err());
    }

    #[test]
    fn threat_layout_matches_trainer() {

        assert_eq!(THREATS.count, [336, 560, 896, 1456]);
        assert_eq!(THREAT_SIDE, 29_904);
        assert_eq!(PAIR_INPUTS, 4_560);
    }

    #[test]
    fn output_bucket_matches_material_count() {
        for count in 2..=32u32 {
            assert_eq!(output_bucket(count), ((count - 2) / 4) as usize, "count {count}");
        }
    }

    #[test]
    fn king_bucket_is_perspective_relative() {
        for sq in 0..64u8 {
            assert_eq!(king_bucket(Color::White, sq), king_bucket(Color::Black, sq ^ 56));
        }

        assert_eq!(KING_BASE[4], KING_BASE[3]);
        assert_eq!(KING_BASE[63], 768 * 28);
    }

    #[test]
    fn features_are_colour_symmetric() {

        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        ] {
            let b = board_from(fen);
            let mut flipped = [None; 64];
            for sq in 0..64 {
                flipped[sq ^ 56] = b.sq_piece[sq].map(|(p, c)| (p, c.flip()));
            }
            let [w, bl] = dump_features(&b.sq_piece);
            let [fw, fb] = dump_features(&flipped);
            assert_eq!(w, fb, "{fen}");
            assert_eq!(bl, fw, "{fen}");
            let pieces = b.sq_piece.iter().flatten().count();
            assert!(w.len() - pieces <= MAX_PP && bl.len() - pieces <= MAX_PP);
        }
    }

    #[test]
    fn apply_rows_matches_scalar() {
        let mut next = xorshift(0x9E37_79B9_7F4A_7C15);
        let table: AlignedBuf<i16> = (0..8 * FT).map(|_| (next() % 1024) as i16 - 512).collect::<Vec<_>>().into();
        for trial in 0..32 {
            let src: Vec<i16> = (0..FT).map(|_| (next() % 8192) as i16 - 4096).collect();
            let adds: Vec<u16> = (0..trial % 5).map(|_| (next() % 8) as u16).collect();
            let subs: Vec<u16> = (0..trial % 3).map(|_| (next() % 8) as u16).collect();
            let mut want = [0i16; FT];
            let mut got = [0i16; FT];
            unsafe { apply_rows_scalar(want.as_mut_ptr(), src.as_ptr(), table.as_ptr(), &adds, &subs) };
            apply_rows(got.as_mut_ptr(), src.as_ptr(), &table, &adds, &subs);
            assert_eq!(want, got, "trial {trial}");
        }
    }

    #[test]
    fn l1_forward_matches_scalar() {
        let mut next = xorshift(0x2545_F491_4F6C_DD1D);
        let w: AlignedBuf<i16> = (0..FT * L1).map(|_| (next() % 256) as i16 - 128).collect::<Vec<_>>().into();
        for trial in 0..40 {
            let zero_pct = [0u64, 50, 88, 99, 100][trial % 5];
            let mut accs = [Accumulator::zeroed(), Accumulator::zeroed()];
            for acc in accs.iter_mut() {
                for h in 0..FT {
                    let v = if next() % 100 < zero_pct { -40 } else { (next() % 600) as i16 - 100 };
                    acc.psq[h] = v / 2;
                    acc.thr[h] = v - v / 2;
                }
            }
            let mut c = [0i16; FT];
            pairwise(&accs[0], &mut c[..L0]);
            pairwise(&accs[1], &mut c[L0..]);
            let mut want = [0i32; L1];
            l1_scalar(&c, &w, &mut want);
            let mut got = [0i32; L1];
            l1_forward(&accs[0], &accs[1], &w, &mut got);
            assert_eq!(got, want, "trial {trial}");
        }
    }

    #[test]
    fn forward_pass_matches_reference() {

        load_embedded();
        let raw = &*embedded_net();
        let i8_at = |off: usize| raw[off] as i8 as f32;
        let f32_at = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let l1w_off = 2 * (HALFKA_INPUTS * FT + PP_INPUTS * FT + FT);
        let l1b_off = l1w_off + OUTPUT_BUCKETS * L1 * FT;
        let l2w_off = l1b_off + 4 * OUTPUT_BUCKETS * L1;
        let l2b_off = l2w_off + OUTPUT_BUCKETS * L2 * 2 * L1;
        let l3w_off = l2b_off + 4 * OUTPUT_BUCKETS * L2;
        let l3b_off = l3w_off + OUTPUT_BUCKETS * SKIP;

        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ] {
            let mut b = board_from(fen);
            let stm = b.side;
            let ob = output_bucket(b.occupied().count_ones());
            let (_, acc) = b.nnue_state().unwrap();
            let (us, them) = match stm {
                Color::White => (&acc.white, &acc.black),
                Color::Black => (&acc.black, &acc.white),
            };
            let mut x = vec![0f32; FT];
            for (half, a) in [us, them].into_iter().enumerate() {
                for i in 0..L0 {
                    let v = |h: usize| ((a.psq[h] as i32 + a.thr[h] as i32).clamp(0, 255) as f32) / 255.0;
                    x[half * L0 + i] = v(i) * v(i + L0);
                }
            }
            let mut act = vec![0f32; SKIP];
            for o in 0..L1 {
                let mut h = f32_at(l1b_off + 4 * (ob * L1 + o));
                for i in 0..FT {
                    h += i8_at(l1w_off + (ob * L1 + o) * FT + i) / 64.0 * x[i];
                }
                let c = h.clamp(0.0, 1.0);
                act[o] = c * c;
                act[L1 + o] = c;
            }
            for j in 0..L2 {
                let mut h = f32_at(l2b_off + 4 * (ob * L2 + j));
                for k in 0..2 * L1 {
                    h += i8_at(l2w_off + (ob * L2 + j) * 2 * L1 + k) / 64.0 * act[k];
                }
                let c = h.clamp(0.0, 1.0);
                act[2 * L1 + j] = c * c;
                act[2 * L1 + L2 + j] = c;
            }
            let mut out = f32_at(l3b_off + 4 * ob);
            for k in 0..SKIP {
                out += i8_at(l3w_off + ob * SKIP + k) / 64.0 * act[k];
            }
            let want = out * SCALE;
            let got = evaluate(&mut b);
            assert!((got as f32 - want).abs() <= 3.0, "{fen}: engine {got}, float reference {want}");
        }
    }

    #[test]
    #[ignore]
    fn bench_eval() {
        use std::hint::black_box;
        load_embedded();
        let path = std::env::var("EREBUS_BENCH_FENS").expect("set EREBUS_BENCH_FENS");
        let mut boards: Vec<Board> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .filter_map(Board::from_fen)
            .take(64)
            .collect();
        let net_arc = current_net().unwrap();
        let net = &*net_arc;
        let reps = 2000;
        let n = (reps * boards.len()) as f64;
        let mut time = |name: &str, f: &mut dyn FnMut(&mut Board)| {
            let t = std::time::Instant::now();
            for _ in 0..reps {
                for b in boards.iter_mut() {
                    f(black_box(b));
                }
            }
            println!("{name:<13}: {:7.1} ns", t.elapsed().as_nanos() as f64 / n);
        };

        time("forward pass", &mut |b| {
            let stm = b.side;
            let pc = b.occupied().count_ones();
            let (net, acc) = b.nnue_state().unwrap();
            black_box(evaluate_with_net(net, acc, stm, pc));
        });
        time("pp features", &mut |b| {
            let mut f = FeatList::new();
            pp_features(&b.pieces, Color::White, &mut f);
            black_box(&f);
        });
        time("full rebuild", &mut |b| {
            let mut acc = Accumulator::zeroed();
            refresh_one(net, &b.sq_piece, Color::White, &mut acc);
            black_box(&acc);
        });
    }

    #[test]
    #[ignore]
    fn dump_random_positions() {
        use crate::movegen::MoveGen;
        use crate::moves::MoveList;
        use std::fmt::Write;
        load_embedded();
        let path = std::env::var("EREBUS_DUMP").expect("set EREBUS_DUMP");
        let games: usize = std::env::var("EREBUS_DUMP_GAMES").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
        let mut next = xorshift(0xD1B5_4A32_D192_ED03);
        let mut out = String::new();
        let join = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        for _ in 0..games {
            let mut b = board_from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            for ply in 0..300 {
                let mut l = MoveList::new();
                MoveGen::generate_all(&b, &mut l);
                if l.is_empty() || b.halfmove >= 100 {
                    break;
                }
                if ply % 3 == 0 {
                    let e = evaluate(&mut b);
                    let [w, bl] = dump_features(&b.sq_piece);
                    writeln!(out, "{}\t{}\t{}\t{e}", b.to_fen(), join(&w), join(&bl)).unwrap();
                }

                let caps: Vec<_> = l.iter().copied().filter(|m| m.is_capture() || m.is_promotion()).collect();
                let mv = if !caps.is_empty() && next() % 3 == 0 {
                    caps[(next() % caps.len() as u64) as usize]
                } else {
                    l[(next() % l.len() as u64) as usize]
                };
                b.make_move(mv);
            }
        }
        std::fs::write(path, out).unwrap();
    }

    fn assert_acc_fresh(b: &mut Board) {
        let sq_piece = b.sq_piece;
        let (net, acc) = b.nnue_state().unwrap();
        let mut want = DualAccumulator::zeroed();
        refresh_all(net, &sq_piece, &mut want);
        assert!(*acc == want, "lazy accumulator differs from a full refresh");
    }

    fn lazy_walk(b: &mut Board, depth: u32, visited: &mut u64) {
        use crate::movegen::MoveGen;
        use crate::moves::MoveList;

        *visited += 1;
        if depth == 0 || visited.is_multiple_of(3) {
            assert_acc_fresh(b);
        }
        if depth == 0 {
            return;
        }
        let mut moves = MoveList::new();
        MoveGen::generate_all(b, &mut moves);
        for i in 0..moves.len() {
            b.make_move(moves[i]);
            lazy_walk(b, depth - 1, visited);
            b.unmake_move();
        }
        if visited.is_multiple_of(5) {
            assert_acc_fresh(b);
        }
    }

    #[test]
    fn lazy_accumulators_match_refresh() {
        load_embedded();
        for (fen, depth) in [
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 2),
            ("8/8/3k4/8/8/4K3/8/R6r w - - 0 1", 3),
        ] {
            let mut b = board_from(fen);
            let mut visited = 0;
            lazy_walk(&mut b, depth, &mut visited);
            assert_acc_fresh(&mut b);
        }
    }

    #[test]
    fn lazy_accumulators_survive_a_long_line() {
        load_embedded();
        let mut b = board_from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"];
        let plies = 300;
        for i in 0..plies {
            let mv = b.find_uci_move(shuffle[i % 4]).expect("legal shuffle move");
            b.make_move(mv);
            if i % 50 == 0 {
                assert_acc_fresh(&mut b);
            }
        }
        assert_acc_fresh(&mut b);
        for i in 0..plies {
            b.unmake_move();
            if i % 7 == 0 {
                assert_acc_fresh(&mut b);
            }
        }
        assert_acc_fresh(&mut b);
    }

    #[test]
    fn startpos_eval_is_small_and_symmetric_ish() {
        load_embedded();
        let mut start = board_from("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        let e = evaluate(&mut start);
        assert!(e.abs() < 150, "startpos eval {e} out of sane range");
    }

    #[test]
    fn massive_material_advantage_is_detected() {
        load_embedded();
        let mut w = board_from("4k3/8/8/8/8/8/8/QQQQK3 w - - 0 1");
        let e = evaluate(&mut w);
        assert!(e > 800, "QQQQ vs k should be winning for White, got {e}");

        let mut b = board_from("4k3/8/8/8/8/8/8/QQQQK3 b - - 0 1");
        let e = evaluate(&mut b);
        assert!(e < -800, "QQQQ vs k, Black to move, got {e}");
    }

    #[test]
    fn color_flip_symmetry() {
        load_embedded();
        let a = evaluate(&mut board_from("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 1"));
        let b = evaluate(&mut board_from("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R b KQkq - 0 1"));
        assert!(a.abs() < 200 && b.abs() < 200, "symmetric position evals {a} / {b} not small");
    }
}
