//! Render a 1024 × 1024 grayscale PNG using only the standard library.
//!
//! Run `cargo run --release --example render -- preview.png`.

use std::fs::File;
use std::io::Write;
use std::path::Path;

use hypernoise::HyperNoise;

// Minimal PNG encoder with uncompressed DEFLATE blocks.

fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

fn crc32(data: &[u8]) -> u32 {
    let table = crc32_table();
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = table[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(tag);
    crc_input.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_input).to_be_bytes());
}

fn write_png_gray(path: &Path, w: u32, h: u32, data: &[u8]) -> std::io::Result<()> {
    assert_eq!(data.len(), (w * h) as usize);
    // Prefix each scanline with filter type 0 (None).
    let mut raw = Vec::with_capacity(((w as usize) + 1) * h as usize);
    for r in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(
            &data[(r as usize * w as usize)..(r as usize * w as usize + w as usize)],
        );
    }
    // Wrap the stored DEFLATE blocks in a zlib stream.
    let mut z = vec![0x78u8, 0x01];
    let mut off = 0usize;
    while off < raw.len() {
        let n = (raw.len() - off).min(65535);
        let last = (off + n >= raw.len()) as u8;
        z.push(last);
        z.extend_from_slice(&(n as u16).to_le_bytes());
        z.extend_from_slice(&(!(n as u16)).to_le_bytes());
        z.extend_from_slice(&raw[off..off + n]);
        off += n;
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut png = vec![0x89u8, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 0, 0, 0, 0]); // 8-bit grayscale
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &z);
    push_chunk(&mut png, b"IEND", &[]);

    let mut f = File::create(path)?;
    f.write_all(&png)?;
    Ok(())
}

fn main() {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "hypernoise_preview.png".to_string());

    let banner = std::env::args().nth(2).as_deref() == Some("--banner");
    let (w, h) = if banner { (960, 192) } else { (1024, 1024) };
    let noise = HyperNoise::new();
    let mut out = vec![0.0f32; w * h];
    let frequency = if banner { 0.02 } else { 8.0 / 1024.0 };
    noise.gen_uniform_grid2d(&mut out, 0.0, 0.0, w, h, frequency);

    let mut pixels = vec![0u8; w * h];
    let mut vmax = f32::MIN;
    let mut vmin = f32::MAX;
    for (p, &v) in pixels.iter_mut().zip(out.iter()) {
        vmax = vmax.max(v);
        vmin = vmin.min(v);
        let t = (v * 0.5 + 0.5).clamp(0.0, 1.0);
        *p = (t * 255.0) as u8;
    }
    write_png_gray(Path::new(&out_path), w as u32, h as u32, &pixels).expect("write png");
    println!("Wrote PNG to {out_path} (min={vmin:.4}, max={vmax:.4})");
}
