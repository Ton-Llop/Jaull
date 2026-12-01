//! QR codes for a phone, as the TUI shows them (`jaull.presentation.qr`): the chat page's
//! address when the server is shared on the network, and the API key on request. Always the
//! classic code, dark modules on white with a quiet zone, so every scanner reads it.

use qrcode::{Color, EcLevel, QrCode};
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};

/// Pixels per module; the window scales the image, drawn pixelated, so it stays sharp.
const SCALE: u32 = 4;
/// The light margin scanners expect around the code, in modules.
const QUIET: u32 = 4;

/// The modules of `text` as rows of dark (true) and light (false), without the margin.
fn modules(text: &str) -> Option<(u32, Vec<bool>)> {
    let code = QrCode::with_error_correction_level(text.as_bytes(), EcLevel::M).ok()?;
    let width = code.width() as u32;
    Some((width, code.to_colors().into_iter().map(|c| c == Color::Dark).collect()))
}

/// `text` as a QR image, or None when it cannot be encoded (or is empty).
pub fn image(text: &str) -> Option<Image> {
    if text.is_empty() {
        return None;
    }
    let (width, dark) = modules(text)?;
    let side = (width + 2 * QUIET) * SCALE;
    let mut buffer = SharedPixelBuffer::<Rgba8Pixel>::new(side, side);
    let white = Rgba8Pixel { r: 255, g: 255, b: 255, a: 255 };
    let black = Rgba8Pixel { r: 0, g: 0, b: 0, a: 255 };
    for (index, pixel) in buffer.make_mut_slice().iter_mut().enumerate() {
        let (x, y) = (index as u32 % side / SCALE, index as u32 / side / SCALE);
        let inside = (QUIET..QUIET + width).contains(&x) && (QUIET..QUIET + width).contains(&y);
        *pixel = if inside && dark[((y - QUIET) * width + (x - QUIET)) as usize] { black } else { white };
    }
    Some(Image::from_rgba8(buffer))
}

#[cfg(test)]
mod tests {
    use super::{image, modules};

    #[test]
    fn an_address_becomes_a_square_code_with_its_finder_patterns() {
        let (width, dark) = modules("https://192.168.1.20:8090/").expect("encodes");
        assert_eq!(dark.len(), (width * width) as usize);
        // Every QR code has a dark 7x7 finder in its top-left corner, framed by a dark border.
        assert!((0..7).all(|i| dark[i as usize] && dark[(i * width) as usize]));
        assert!(image("").is_none());
    }
}
