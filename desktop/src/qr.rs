//! QR codes for a phone, as the TUI shows them (`jaull.presentation.qr`): the chat page's
//! address when the server is shared on the network, and the API key on request.
//!
//! Two styles, as in the TUI. Transparent (the default): the dark modules in the text colour on
//! the window's own background, with no white box; phone cameras usually read it, some scanners
//! do not. White box: the classic code, dark on white with a quiet zone, that every scanner reads.

use qrcode::{Color, EcLevel, QrCode};
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};

/// Pixels per module; the window scales the image, drawn pixelated, so it stays sharp.
const SCALE: u32 = 4;
/// Margin in modules: the quiet zone scanners expect (white box), or a thin one (transparent).
const QUIET_WHITE: u32 = 4;
const QUIET_TRANSPARENT: u32 = 2;
/// Theme.fg in ui/theme.slint: the transparent style draws the code in the text colour.
const INK: Rgba8Pixel = Rgba8Pixel { r: 0xdd, g: 0xe1, b: 0xea, a: 255 };

/// The modules of `text` as rows of dark (true) and light (false), without the margin.
fn modules(text: &str) -> Option<(u32, Vec<bool>)> {
    let code = QrCode::with_error_correction_level(text.as_bytes(), EcLevel::M).ok()?;
    let width = code.width() as u32;
    Some((width, code.to_colors().into_iter().map(|c| c == Color::Dark).collect()))
}

/// `text` as a QR image in one style, or None when it cannot be encoded (or is empty).
pub fn image(text: &str, white_box: bool) -> Option<Image> {
    if text.is_empty() {
        return None;
    }
    let (width, dark) = modules(text)?;
    let quiet = if white_box { QUIET_WHITE } else { QUIET_TRANSPARENT };
    let (on, off) = if white_box {
        (Rgba8Pixel { r: 0, g: 0, b: 0, a: 255 }, Rgba8Pixel { r: 255, g: 255, b: 255, a: 255 })
    } else {
        (INK, Rgba8Pixel { r: 0, g: 0, b: 0, a: 0 })
    };
    let side = (width + 2 * quiet) * SCALE;
    let mut buffer = SharedPixelBuffer::<Rgba8Pixel>::new(side, side);
    for (index, pixel) in buffer.make_mut_slice().iter_mut().enumerate() {
        let (x, y) = (index as u32 % side / SCALE, index as u32 / side / SCALE);
        let inside = (quiet..quiet + width).contains(&x) && (quiet..quiet + width).contains(&y);
        *pixel = if inside && dark[((y - quiet) * width + (x - quiet)) as usize] { on } else { off };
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
        assert!(image("", true).is_none() && image("", false).is_none());
    }

    #[test]
    fn the_transparent_style_leaves_the_background_and_the_white_box_fills_it() {
        let corner = |white_box: bool| {
            let shown = image("https://192.168.1.20:8090/", white_box).expect("encodes");
            let buffer = shown.to_rgba8().expect("pixels");
            buffer.as_slice()[0]
        };
        assert_eq!(corner(false).a, 0); // the margin shows the window behind it
        assert_eq!((corner(true).r, corner(true).a), (255, 255)); // white, opaque
    }
}
