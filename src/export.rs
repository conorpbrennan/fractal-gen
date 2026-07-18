//! Image export (M8 screenshot / export). Encodes a rendered RGBA8 frame to a
//! 24-bit BMP -- dependency-free (Windows opens BMP natively), so no new crate
//! is pulled in for a PNG encoder. Shared by the `snapshot` bin and the
//! interactive app's screenshot key; both feed frames from the same headless
//! `render_to_rgba` path, so the export matches what is on screen.

#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

/// Encode RGBA8 pixels (top-left origin, tightly packed `w*h*4` bytes) as a
/// 24-bit BMP byte stream (BGR, bottom-up, rows padded to a 4-byte boundary).
/// Alpha is dropped. Pure and target-agnostic; [`write_bmp`] wraps it for file
/// output on native targets.
pub fn encode_bmp(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        (w * h * 4) as usize,
        "rgba length must be w*h*4"
    );
    let row_bytes = (w * 3).div_ceil(4) * 4; // padded to 4-byte boundary
    let img_size = row_bytes * h;
    let file_size = 54 + img_size;

    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved
    out.extend_from_slice(&54u32.to_le_bytes()); // pixel data offset
                                                 // BITMAPINFOHEADER
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as i32).to_le_bytes());
    out.extend_from_slice(&(h as i32).to_le_bytes()); // positive -> bottom-up
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&24u16.to_le_bytes()); // bpp
    out.extend_from_slice(&0u32.to_le_bytes()); // compression
    out.extend_from_slice(&img_size.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes()); // 72 dpi
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let pad = (row_bytes - w * 3) as usize;
    for y in (0..h).rev() {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            // BGR
            out.push(rgba[i + 2]);
            out.push(rgba[i + 1]);
            out.push(rgba[i]);
        }
        out.extend(std::iter::repeat(0u8).take(pad));
    }
    out
}

/// Write RGBA8 pixels (top-left origin) to `path` as a 24-bit BMP.
#[cfg(not(target_arch = "wasm32"))]
pub fn write_bmp(path: &Path, w: u32, h: u32, rgba: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, encode_bmp(w, h, rgba))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse a 24-bit BMP produced by [`encode_bmp`] back to `(w, h, rgb)` with
    /// top-left origin, for round-trip assertions.
    fn decode_bmp(bytes: &[u8]) -> (u32, u32, Vec<[u8; 3]>) {
        assert_eq!(&bytes[0..2], b"BM", "not a BMP");
        let le_i32 = |o: usize| i32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let w = le_i32(18) as u32;
        let h = le_i32(22) as u32;
        let row_bytes = ((w * 3).div_ceil(4) * 4) as usize;
        let mut px = vec![[0u8; 3]; (w * h) as usize];
        for row in 0..h {
            // BMP rows are bottom-up: file row 0 is the bottom image row.
            let y = h - 1 - row;
            let base = offset + row as usize * row_bytes;
            for x in 0..w {
                let i = base + (x * 3) as usize;
                let (b, g, r) = (bytes[i], bytes[i + 1], bytes[i + 2]);
                px[(y * w + x) as usize] = [r, g, b];
            }
        }
        (w, h, px)
    }

    #[test]
    fn encode_bmp_roundtrips_dimensions_and_pixels() {
        // 3x2 image with distinct per-pixel colours (top-left origin).
        let (w, h) = (3u32, 2u32);
        let mut rgba = Vec::new();
        for i in 0..(w * h) {
            rgba.extend_from_slice(&[(i * 10) as u8, (i * 10 + 1) as u8, (i * 10 + 2) as u8, 255]);
        }
        let bmp = encode_bmp(w, h, &rgba);
        assert_eq!(&bmp[0..2], b"BM", "missing BMP magic");
        let (dw, dh, px) = decode_bmp(&bmp);
        assert_eq!((dw, dh), (w, h), "dimensions must round-trip");
        for i in 0..(w * h) as usize {
            assert_eq!(
                px[i],
                [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2]],
                "pixel {i} must round-trip"
            );
        }
    }

    #[test]
    fn write_bmp_creates_readable_file() {
        let path = std::env::temp_dir().join(format!("fractal-export-{}.bmp", std::process::id()));
        let rgba = vec![255u8; (2 * 2 * 4) as usize];
        write_bmp(&path, 2, 2, &rgba).expect("write bmp");
        assert!(path.exists(), "export file must exist");
        let bytes = std::fs::read(&path).expect("read back");
        let (w, h, px) = decode_bmp(&bytes);
        assert_eq!((w, h), (2, 2));
        assert_eq!(px[0], [255, 255, 255]);
        let _ = std::fs::remove_file(&path);
    }
}
