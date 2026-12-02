//! Converting between palettized images and PNGs.
//!
//! A palettized image stores, for every pixel, an index into a palette rather
//! than a colour. [`IndexedPng`] holds such an image together with its
//! palette and any PNG text entries. [`write_png`] always writes it as an
//! 8-bit indexed PNG, so pixel indices and palette are stored verbatim.
//!
//! [`read_png`] reads any PNG. An indexed PNG comes back as
//! [`DecodedPng::Indexed`], with its indices untouched; any other PNG comes
//! back as [`DecodedPng::Truecolour`]. [`DecodedPng::to_palette`] then gives
//! the image as indices into a palette of the caller's choosing: verbatim
//! when the PNG's own palette matches, and by colour matching otherwise.

use log::{debug, info, warn};
use std::collections::HashMap;
use std::fmt::{self, Debug, Display};
use std::fs::File;
use std::io::{BufWriter, Cursor, Read};
use std::path::Path;

/// Most bytes [`read_png`] lets the PNG decoder allocate (512 MiB).
const READ_LIMIT_BYTES: usize = 512 * 1024 * 1024;

/// Errors produced by the public API of `palpngrs`.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// I/O failure while reading or writing a file.
    Io(std::io::Error),
    /// The PNG could not be decoded.
    Decode(png::DecodingError),
    /// The PNG could not be encoded.
    Encode(png::EncodingError),
    /// A palette file did not contain exactly `expected` bytes.
    PaletteFileWrongLength { actual: usize, expected: usize },
    /// The palette has fewer entries than the operation requires.
    PaletteTooShort { actual: usize, required: usize },
    /// The palette has more entries than the operation allows.
    PaletteTooLong { actual: usize, max: usize },
    /// The palette is empty.
    EmptyPalette,
    /// A pixel references a palette entry that does not exist.
    PaletteIndexOutOfRange { index: usize, palette_len: usize },
    /// A text keyword is not 1–79 printable Latin-1 characters without
    /// leading, trailing or consecutive spaces, as the PNG specification
    /// requires.
    InvalidTextKeyword(String),
    /// Input validation failure that is not one of the more specific
    /// variants above. Covers numeric out-of-range casts, arithmetic
    /// overflow on buffer-size computations, buffer-length mismatches, and
    /// images positioned outside their canvas. The wrapped message is
    /// intended for display and includes the relevant runtime values.
    Validation(String),
}

impl Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e)     => write!(f, "I/O error: {e}"),
            Self::Decode(e) => write!(f, "PNG decoding error: {e}"),
            Self::Encode(e) => write!(f, "PNG encoding error: {e}"),
            Self::PaletteFileWrongLength { actual, expected } => write!(
                f, "palette file is {actual} bytes, expected {expected} (256 RGB entries * 3 bytes)",
            ),
            Self::PaletteTooShort { actual, required } => write!(
                f, "palette has {actual} entries, at least {required} required",
            ),
            Self::PaletteTooLong { actual, max } => write!(
                f, "palette has {actual} entries, at most {max} allowed",
            ),
            Self::EmptyPalette => write!(f, "palette is empty"),
            Self::PaletteIndexOutOfRange { index, palette_len } => write!(
                f, "image contains index {index} but palette has only {palette_len} entries",
            ),
            Self::InvalidTextKeyword(keyword) => write!(
                f, "invalid PNG text keyword {keyword:?}: must be 1-79 printable Latin-1 \
                    characters without leading, trailing or consecutive spaces",
            ),
            Self::Validation(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e)     => Some(e),
            Self::Decode(e) => Some(e),
            Self::Encode(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error>      for Error { fn from(e: std::io::Error)      -> Self { Self::Io(e)     } }
impl From<png::DecodingError> for Error { fn from(e: png::DecodingError) -> Self { Self::Decode(e) } }
impl From<png::EncodingError> for Error { fn from(e: png::EncodingError) -> Self { Self::Encode(e) } }

/// Numeric type usable as an offset or size. Blanket-implemented for every
/// `Copy` type that round-trips through `u32` (`u8`, `u16`, `u32`, `u64`,
/// `i32`, `usize`, ...).
pub trait Coord: Copy + TryFrom<u32> + TryInto<u32, Error: Debug> {}

impl<T> Coord for T
where
    T: Copy + TryFrom<u32> + TryInto<u32, Error: Debug>,
{}

/// A 2-D offset in coordinate type `T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Offset<T: Coord> {
    pub x: T,
    pub y: T,
}

impl<T: Coord> Offset<T> {
    pub fn new(x: T, y: T) -> Self {
        Self { x, y }
    }
}

/// A 2-D size (width by height) in coordinate type `T`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Size<T: Coord> {
    pub width:  T,
    pub height: T,
}

impl<T: Coord> Size<T> {
    pub fn new(width: T, height: T) -> Self {
        Self { width, height }
    }
}

/// A PNG text entry: a keyword and its text.
///
/// [`write_png`] writes each entry as an uncompressed iTXt chunk, so the text
/// may be any UTF-8. The keyword must be 1–79 printable Latin-1 characters
/// without leading, trailing or consecutive spaces.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TextEntry {
    pub keyword: String,
    pub text:    String,
}

impl TextEntry {
    pub fn new(keyword: impl Into<String>, text: impl Into<String>) -> Self {
        Self { keyword: keyword.into(), text: text.into() }
    }
}

/// A palettized image: one palette index per pixel, plus the palette, an
/// optional transparent index and PNG text entries.
///
/// No index has a special meaning unless `transparent_index` is set. When it
/// is, [`write_png`] writes a tRNS chunk that makes that index fully
/// transparent and every other index fully opaque.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct IndexedPng<S: Coord> {
    pub width:  S,
    pub height: S,
    /// One palette index per pixel, row by row, with no padding.
    pub pixels: Vec<u8>,
    /// The palette, 1 to 256 entries. Entries may repeat.
    pub palette: Vec<[u8; 3]>,
    /// The palette index that is fully transparent, if any.
    pub transparent_index: Option<u8>,
    /// Text entries. [`read_png`] gives them in file order within each chunk
    /// type: tEXt first, then zTXt, then iTXt.
    pub text: Vec<TextEntry>,
}

impl<S: Coord> IndexedPng<S> {
    /// Constructs an image with no transparent index and no text. Use this
    /// instead of struct-literal syntax: the struct is `#[non_exhaustive]`,
    /// so fields may be added in future without a SemVer break.
    pub fn new(size: Size<S>, pixels: Vec<u8>, palette: Vec<[u8; 3]>) -> Self {
        Self {
            width:  size.width,
            height: size.height,
            pixels,
            palette,
            transparent_index: None,
            text: Vec::new(),
        }
    }

    /// Sets `index` as the fully transparent palette index.
    pub fn with_transparent_index(mut self, index: u8) -> Self {
        self.transparent_index = Some(index);
        self
    }

    /// Appends a text entry.
    pub fn with_text(mut self, keyword: impl Into<String>, text: impl Into<String>) -> Self {
        self.text.push(TextEntry::new(keyword, text));
        self
    }

    /// The text of the first entry with this keyword, if any.
    pub fn text(&self, keyword: &str) -> Option<&str> {
        find_text(&self.text, keyword)
    }

    /// Crops away the rows and columns along the edges in which every pixel
    /// is `index`, and returns the cropped image together with the offset of
    /// the cropped image within the original.
    ///
    /// If every pixel is `index`, the result is a 0×0 image at offset (0, 0).
    /// Palette, transparent index and text are kept.
    pub fn trim<O: Coord>(&self, index: u8) -> Result<(Self, Offset<O>), Error> {
        let (width, height) = self.dimensions()?;
        let (new_width, new_height, left, top) = find_trim(&self.pixels, width, height, index);

        let mut pixels = Vec::with_capacity(new_width * new_height);
        for y in top..top + new_height {
            let start = y * width + left;
            pixels.extend_from_slice(&self.pixels[start..start + new_width]);
        }
        let trimmed = Self {
            width:  cast(new_width as u32,  "trimmed width")?,
            height: cast(new_height as u32, "trimmed height")?,
            pixels,
            palette: self.palette.clone(),
            transparent_index: self.transparent_index,
            text: self.text.clone(),
        };
        let offset = Offset::new(cast(left as u32, "x_offset")?, cast(top as u32, "y_offset")?);
        Ok((trimmed, offset))
    }

    /// Returns a canvas of `size`, filled with `fill`, with this image copied
    /// onto it at `offset`. The inverse of [`IndexedPng::trim`]. Palette,
    /// transparent index and text are kept.
    pub fn place_on_canvas<O: Coord>(&self, offset: Offset<O>, size: Size<S>, fill: u8) -> Result<Self, Error> {
        let canvas_width  = to_u32(size.width,  "canvas width")?  as usize;
        let canvas_height = to_u32(size.height, "canvas height")? as usize;
        let len = canvas_width.checked_mul(canvas_height).ok_or_else(|| Error::Validation(format!(
            "canvas dimensions overflow usize ({canvas_width}x{canvas_height})",
        )))?;
        let mut canvas = Self {
            width:  size.width,
            height: size.height,
            pixels: vec![fill; len],
            palette: self.palette.clone(),
            transparent_index: self.transparent_index,
            text: self.text.clone(),
        };
        canvas.blit(self, offset)?;
        Ok(canvas)
    }

    /// Copies every pixel of `src` onto this image at `offset`. Returns
    /// [`Error::Validation`] if `src` does not fit entirely inside this
    /// image. Only pixel indices are copied; palettes are not compared.
    pub fn blit<O: Coord>(&mut self, src: &IndexedPng<S>, offset: Offset<O>) -> Result<(), Error> {
        let (width, height)         = self.dimensions()?;
        let (src_width, src_height) = src.dimensions()?;
        let x = to_u32(offset.x, "x_offset")? as usize;
        let y = to_u32(offset.y, "y_offset")? as usize;

        if x.checked_add(src_width).is_none_or(|v| v > width) {
            return Err(Error::Validation(format!(
                "x_offset ({x}) + width ({src_width}) exceeds canvas width ({width})",
            )));
        }
        if y.checked_add(src_height).is_none_or(|v| v > height) {
            return Err(Error::Validation(format!(
                "y_offset ({y}) + height ({src_height}) exceeds canvas height ({height})",
            )));
        }
        for row in 0..src_height {
            let dst = (y + row) * width + x;
            self.pixels[dst..dst + src_width]
                .copy_from_slice(&src.pixels[row * src_width..(row + 1) * src_width]);
        }
        Ok(())
    }

    /// Width and height as `usize`, after checking that `pixels` holds
    /// exactly `width * height` entries.
    fn dimensions(&self) -> Result<(usize, usize), Error> {
        let width  = to_u32(self.width,  "width")?  as usize;
        let height = to_u32(self.height, "height")? as usize;
        let expected = width.checked_mul(height).ok_or_else(|| Error::Validation(format!(
            "image dimensions overflow usize ({width}x{height})",
        )))?;
        if self.pixels.len() != expected {
            return Err(Error::Validation(format!(
                "pixels has {} entries, expected {} ({}x{})",
                self.pixels.len(), expected, width, height,
            )));
        }
        Ok((width, height))
    }
}

/// A PNG that is not stored as indices into a palette, decoded to 8-bit
/// RGBA. Produced by [`read_png`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct TruecolourPng<S: Coord> {
    pub width:  S,
    pub height: S,
    /// One RGBA value per pixel, row by row.
    pub pixels: Vec<[u8; 4]>,
    /// Text entries, as for [`IndexedPng::text`].
    pub text: Vec<TextEntry>,
}

impl<S: Coord> TruecolourPng<S> {
    /// The text of the first entry with this keyword, if any.
    pub fn text(&self, keyword: &str) -> Option<&str> {
        find_text(&self.text, keyword)
    }
}

/// A PNG as read by [`read_png`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum DecodedPng<S: Coord> {
    /// An indexed PNG, with its indices and palette exactly as stored.
    Indexed(IndexedPng<S>),
    /// Any other PNG; also an indexed PNG whose tRNS chunk gives alpha values
    /// other than 0 and 255, or more than one index alpha 0, since
    /// [`IndexedPng`] cannot represent that.
    Truecolour(TruecolourPng<S>),
}

/// How [`DecodedPng::to_palette`] treats palette index `0` when it has to
/// match colours. Fully transparent pixels always become index `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Index0 {
    /// Index `0` is an ordinary colour: opaque pixels are matched against
    /// every palette entry, including `palette[0]`.
    Colour,
    /// Index `0` is reserved for transparency: opaque pixels are matched
    /// against the other entries only, even if they exactly match
    /// `palette[0]`.
    Transparent,
    /// Index `0` is reserved for transparency, and opaque pixels that exactly
    /// match `palette[0]` are taken to be transparent too. Other opaque
    /// pixels are matched against the other entries only. Use this to read
    /// back images whose transparent pixels were drawn as `palette[0]`.
    TransparentOrPalette0,
}

/// How [`DecodedPng::to_palette`] arrived at its indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Conversion {
    /// The PNG was indexed and its palette equals the start of the target
    /// palette, so its indices were kept exactly.
    Verbatim,
    /// Colours were matched against the target palette.
    /// `inexact_colours` is the number of distinct colours without an exact
    /// match, and `max_squared_distance` the largest squared RGB distance
    /// among them (both `0` when every colour matched exactly).
    ColourMatched { inexact_colours: usize, max_squared_distance: u32 },
}

impl<S: Coord> DecodedPng<S> {
    pub fn width(&self) -> S {
        match self {
            Self::Indexed(img)    => img.width,
            Self::Truecolour(img) => img.width,
        }
    }

    pub fn height(&self) -> S {
        match self {
            Self::Indexed(img)    => img.height,
            Self::Truecolour(img) => img.height,
        }
    }

    /// All text entries.
    pub fn text_entries(&self) -> &[TextEntry] {
        match self {
            Self::Indexed(img)    => &img.text,
            Self::Truecolour(img) => &img.text,
        }
    }

    /// The text of the first entry with this keyword, if any.
    pub fn text(&self, keyword: &str) -> Option<&str> {
        find_text(self.text_entries(), keyword)
    }

    /// Gives the image as indices into `palette`, which becomes the palette
    /// of the returned image. Text entries are kept.
    ///
    /// * If the PNG is indexed and its palette equals the first entries of
    ///   `palette`, its indices and transparent index are kept exactly, and
    ///   `index0` is not used. This is the case for images written by
    ///   [`write_png`] with the same palette, even if the palette has
    ///   duplicate colours.
    /// * If the PNG is indexed with some other palette (for instance one an
    ///   image editor reordered or shrank), each of its palette entries is
    ///   matched to `palette` by colour.
    /// * Otherwise each pixel is matched to `palette` by colour.
    ///
    /// Colour matching picks the entry with the smallest squared Euclidean
    /// distance on the raw 8-bit RGB channels, the lowest index winning ties.
    /// Fully transparent pixels become index `0`; `index0` decides how opaque
    /// pixels relate to index `0`. Alpha values other than 0 and 255 are
    /// treated as opaque, with a warning. When `index0` reserves index `0`,
    /// the result has a transparent index of `0`; with [`Index0::Colour`] it
    /// has none.
    ///
    /// Returns [`Error::EmptyPalette`] for an empty palette,
    /// [`Error::PaletteTooLong`] for one with more than 256 entries, and
    /// [`Error::PaletteTooShort`] for one with fewer than two entries when
    /// `index0` reserves index `0` and colours must be matched.
    pub fn to_palette(self, palette: &[[u8; 3]], index0: Index0) -> Result<(IndexedPng<S>, Conversion), Error> {
        if palette.is_empty() {
            return Err(Error::EmptyPalette);
        }
        if palette.len() > 256 {
            return Err(Error::PaletteTooLong { actual: palette.len(), max: 256 });
        }

        if let Self::Indexed(img) = &self {
            let own = &img.palette;
            if own.len() <= palette.len() && own[..] == palette[..own.len()] {
                let Self::Indexed(mut img) = self else { unreachable!() };
                img.palette = palette.to_vec();
                return Ok((img, Conversion::Verbatim));
            }
        }

        if index0 != Index0::Colour && palette.len() < 2 {
            return Err(Error::PaletteTooShort { actual: palette.len(), required: 2 });
        }
        let mut matcher = ColourMatcher::new(palette, index0);
        let (width, height, pixels, text) = match self {
            Self::Indexed(img) => {
                let lookup: Vec<u8> = img.palette.iter().enumerate()
                    .map(|(i, &rgb)| {
                        let alpha = if img.transparent_index == Some(i as u8) { 0 } else { 255 };
                        matcher.index_of(rgb, alpha)
                    })
                    .collect();
                let pixels = img.pixels.iter().map(|&p| lookup[p as usize]).collect();
                (img.width, img.height, pixels, img.text)
            }
            Self::Truecolour(img) => {
                let pixels = img.pixels.iter()
                    .map(|&[r, g, b, a]| matcher.index_of([r, g, b], a))
                    .collect();
                (img.width, img.height, pixels, img.text)
            }
        };
        if matcher.inexact_colours != 0 {
            debug!(
                "{} unique colour(s) mapped non-exactly (max squared distance = {})",
                matcher.inexact_colours, matcher.max_squared_distance,
            );
        }

        let transparent_index = if index0 == Index0::Colour { None } else { Some(0) };
        let image = IndexedPng { width, height, pixels, palette: palette.to_vec(), transparent_index, text };
        let conversion = Conversion::ColourMatched {
            inexact_colours:      matcher.inexact_colours,
            max_squared_distance: matcher.max_squared_distance,
        };
        Ok((image, conversion))
    }
}

/// Writes `image` as an 8-bit indexed PNG: the palette as the PLTE chunk, a
/// tRNS chunk if `image.transparent_index` is set, each text entry as an
/// uncompressed iTXt chunk, and the pixel indices exactly as given.
///
/// Compression and filtering are fixed, so the same image always gives the
/// same file with the same version of the `png` crate.
///
/// Returns [`Error::Validation`] if the image is 0 pixels wide or high or
/// `pixels` does not hold `width * height` entries, [`Error::EmptyPalette`]
/// or [`Error::PaletteTooLong`] if the palette does not have 1 to 256
/// entries, [`Error::PaletteIndexOutOfRange`] if a pixel or the transparent
/// index is not an index into the palette, and
/// [`Error::InvalidTextKeyword`] for an invalid text keyword.
pub fn write_png<S: Coord>(image: &IndexedPng<S>, output_path: impl AsRef<Path>) -> Result<(), Error> {
    let (width, height) = image.dimensions()?;
    if width == 0 || height == 0 {
        return Err(Error::Validation(format!(
            "cannot write a PNG of {width}x{height} pixels: both dimensions must be at least 1",
        )));
    }
    if image.palette.is_empty() {
        return Err(Error::EmptyPalette);
    }
    if image.palette.len() > 256 {
        return Err(Error::PaletteTooLong { actual: image.palette.len(), max: 256 });
    }
    let max_index = image.pixels.iter().copied().max().unwrap_or(0) as usize;
    if max_index >= image.palette.len() {
        return Err(Error::PaletteIndexOutOfRange { index: max_index, palette_len: image.palette.len() });
    }
    if let Some(t) = image.transparent_index && t as usize >= image.palette.len() {
        return Err(Error::PaletteIndexOutOfRange { index: t as usize, palette_len: image.palette.len() });
    }
    for entry in &image.text {
        if !is_valid_keyword(&entry.keyword) {
            return Err(Error::InvalidTextKeyword(entry.keyword.clone()));
        }
    }

    let output_path = output_path.as_ref();
    let file = BufWriter::new(File::create(output_path)?);
    let mut encoder = png::Encoder::new(file, width as u32, height as u32);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_palette(image.palette.as_flattened().to_vec());
    if let Some(t) = image.transparent_index {
        let mut trns = vec![255u8; t as usize + 1];
        trns[t as usize] = 0;
        encoder.set_trns(trns);
    }
    encoder.set_compression(png::Compression::Balanced);
    encoder.set_filter(png::Filter::Adaptive);
    for entry in &image.text {
        encoder.add_itxt_chunk(entry.keyword.clone(), entry.text.clone())?;
    }
    let mut writer = encoder.write_header()?;
    writer.write_image_data(&image.pixels)?;
    writer.finish()?;
    debug!("Wrote {}x{} indexed PNG to {}", width, height, output_path.display());
    Ok(())
}

/// Reads a PNG.
///
/// An indexed PNG becomes [`DecodedPng::Indexed`], with its indices and
/// palette exactly as stored; 1-, 2- and 4-bit images are expanded to one
/// index per pixel. Any other PNG becomes [`DecodedPng::Truecolour`], with
/// greyscale expanded to RGB, 16-bit channels reduced to 8 bits, and tRNS
/// applied as alpha. Text entries from tEXt, zTXt and iTXt chunks are read
/// wherever they are in the file. For an animated PNG, only the default
/// image is read.
///
/// Returns [`Error::Validation`] if the width or height does not fit in `S`,
/// and [`Error::PaletteIndexOutOfRange`] if an indexed PNG has pixels that
/// are not indices into its palette.
///
/// # Resource use on untrusted input
///
/// The decoder is allowed to allocate up to 512 MiB; larger images are
/// refused with [`Error::Decode`].
pub fn read_png<S: Coord>(png_file_name: impl AsRef<Path>) -> Result<DecodedPng<S>, Error> {
    let png_file_name = png_file_name.as_ref();
    let mut bytes = Vec::new();
    File::open(png_file_name)?.read_to_end(&mut bytes)?;

    let mut decoder = new_decoder(&bytes);
    let header = decoder.read_header_info()?;
    let (width, height, colour_type) = (header.width, header.height, header.color_type);
    info!(
        "Reading image {}. Colour type: {:?}. Dimensions: 0x{:0>2X} * 0x{:0>2X} ({} * {})",
        png_file_name.display(), colour_type, width, height, width, height,
    );
    let width_s:  S = cast(width,  "width")?;
    let height_s: S = cast(height, "height")?;

    if colour_type == png::ColorType::Indexed {
        decoder.set_transformations(png::Transformations::IDENTITY);
        let mut reader = decoder.read_info()?;
        let palette: Vec<[u8; 3]> = reader.info().palette.as_deref().unwrap_or_default()
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        if let Some(transparent_index) = transparent_index_from_trns(reader.info().trns.as_deref()) {
            let bit_depth = reader.info().bit_depth as usize;
            let mut buffer = vec![0u8; reader.output_buffer_size().ok_or_else(|| Error::Validation(
                format!("{width}x{height} image is too large to decode"),
            ))?];
            let frame = reader.next_frame(&mut buffer)?;
            reader.finish()?;

            let pixels = unpack_indices(&buffer, frame.line_size, width as usize, height as usize, bit_depth);
            if let Some(&max) = pixels.iter().max() && max as usize >= palette.len() {
                return Err(Error::PaletteIndexOutOfRange { index: max as usize, palette_len: palette.len() });
            }
            return Ok(DecodedPng::Indexed(IndexedPng {
                width:  width_s,
                height: height_s,
                pixels,
                palette,
                transparent_index,
                text: collect_text(reader.info())?,
            }));
        }
        debug!("{}: tRNS cannot be represented as one transparent index; reading as truecolour", png_file_name.display());
        decoder = new_decoder(&bytes);
    }

    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info()?;
    let mut buffer = vec![0u8; reader.output_buffer_size().ok_or_else(|| Error::Validation(
        format!("{width}x{height} image is too large to decode"),
    ))?];
    let frame = reader.next_frame(&mut buffer)?;
    reader.finish()?;

    let pixel_count = width as usize * height as usize;
    let data = &buffer[..frame.buffer_size()];
    let pixels: Vec<[u8; 4]> = match frame.color_type {
        png::ColorType::Rgba           => data.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect(),
        png::ColorType::Rgb            => data.chunks_exact(3).map(|c| [c[0], c[1], c[2], 255]).collect(),
        png::ColorType::GrayscaleAlpha => data.chunks_exact(2).map(|c| [c[0], c[0], c[0], c[1]]).collect(),
        png::ColorType::Grayscale      => data.iter().map(|&v| [v, v, v, 255]).collect(),
        png::ColorType::Indexed        => unreachable!("EXPAND turns indexed images into RGB(A)"),
    };
    debug_assert_eq!(pixels.len(), pixel_count);
    Ok(DecodedPng::Truecolour(TruecolourPng {
        width:  width_s,
        height: height_s,
        pixels,
        text: collect_text(reader.info())?,
    }))
}

/// Reads a Palette file. Expects exactly 768 bytes (256 RGB entries * 3
/// bytes); returns [`Error::PaletteFileWrongLength`] if the file is shorter
/// or longer than that. Underlying file-system failures are returned as
/// [`Error::Io`].
pub fn read_rgb_palette(pal_path: impl AsRef<Path>) -> Result<Vec<[u8; 3]>, Error> {
    const PALETTE_BYTES: usize = 768; // 256 RGB entries * 3 bytes
    let pal_path = pal_path.as_ref();
    let mut file = File::open(pal_path)?;
    let mut buffer = Vec::with_capacity(PALETTE_BYTES);
    file.read_to_end(&mut buffer)?;
    if buffer.len() != PALETTE_BYTES {
        return Err(Error::PaletteFileWrongLength {
            actual:   buffer.len(),
            expected: PALETTE_BYTES,
        });
    }

    Ok(buffer.chunks(3).map(|c| [c[0], c[1], c[2]]).collect())
}

/// Returns greyscale palette with 256 entries
pub fn greyscale_palette() -> Vec<[u8; 3]> {
    let mut palette = [[0u8; 3]; 256];
    for (i, rgb) in palette.iter_mut().enumerate() {
        rgb[0] = i as u8;
        rgb[1] = i as u8;
        rgb[2] = i as u8;
    }
    Vec::from(palette)
}


fn new_decoder(bytes: &[u8]) -> png::Decoder<Cursor<&[u8]>> {
    png::Decoder::new_with_limits(Cursor::new(bytes), png::Limits { bytes: READ_LIMIT_BYTES })
}

/// The transparent index described by an indexed PNG's tRNS chunk:
/// `Some(None)` without one or when every entry is opaque, `Some(Some(i))`
/// when entry `i` is the only one with alpha 0 and the rest are 255, and
/// `None` for anything [`IndexedPng`] cannot represent.
fn transparent_index_from_trns(trns: Option<&[u8]>) -> Option<Option<u8>> {
    let trns = trns.unwrap_or_default();
    if trns.iter().any(|&a| a != 0 && a != 255) {
        return None;
    }
    let mut transparent = trns.iter().enumerate().filter(|&(_, &a)| a == 0).map(|(i, _)| i as u8);
    match (transparent.next(), transparent.next()) {
        (first, None) => Some(first),
        _ => None,
    }
}

/// Unpacks rows of `bit_depth`-bit indices (most significant bits first)
/// into one byte per pixel.
fn unpack_indices(buffer: &[u8], line_size: usize, width: usize, height: usize, bit_depth: usize) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width * height);
    for row in buffer.chunks(line_size).take(height) {
        if bit_depth == 8 {
            pixels.extend_from_slice(&row[..width]);
        } else {
            let per_byte = 8 / bit_depth;
            let mask = (1u8 << bit_depth) - 1;
            pixels.extend((0..width).map(|x| {
                let shift = 8 - bit_depth * (x % per_byte + 1);
                (row[x / per_byte] >> shift) & mask
            }));
        }
    }
    pixels
}

fn collect_text(info: &png::Info) -> Result<Vec<TextEntry>, Error> {
    let mut text: Vec<TextEntry> = info.uncompressed_latin1_text.iter()
        .map(|c| TextEntry::new(&c.keyword, &c.text))
        .collect();
    for chunk in &info.compressed_latin1_text {
        text.push(TextEntry::new(&chunk.keyword, chunk.get_text()?));
    }
    for chunk in &info.utf8_text {
        text.push(TextEntry::new(&chunk.keyword, chunk.get_text()?));
    }
    Ok(text)
}

fn find_text<'a>(entries: &'a [TextEntry], keyword: &str) -> Option<&'a str> {
    entries.iter().find(|e| e.keyword == keyword).map(|e| e.text.as_str())
}

/// Whether `keyword` is 1–79 printable Latin-1 characters with no leading,
/// trailing or consecutive spaces, as the PNG specification requires.
fn is_valid_keyword(keyword: &str) -> bool {
    let printable = |c: char| matches!(c as u32, 0x20..=0x7E | 0xA1..=0xFF);
    let len = keyword.chars().count();
    (1..=79).contains(&len)
        && keyword.chars().all(printable)
        && !keyword.starts_with(' ')
        && !keyword.ends_with(' ')
        && !keyword.contains("  ")
}

/// Maps colours to palette indices, caching each colour's result and
/// keeping count of colours without an exact match.
struct ColourMatcher<'a> {
    palette: &'a [[u8; 3]],
    index0:  Index0,
    cache:   HashMap<([u8; 3], u8), u8>,
    inexact_colours:      usize,
    max_squared_distance: u32,
}

impl<'a> ColourMatcher<'a> {
    fn new(palette: &'a [[u8; 3]], index0: Index0) -> Self {
        Self { palette, index0, cache: HashMap::new(), inexact_colours: 0, max_squared_distance: 0 }
    }

    fn index_of(&mut self, colour: [u8; 3], alpha: u8) -> u8 {
        if let Some(&index) = self.cache.get(&(colour, alpha)) {
            return index;
        }
        let (index, distance) = self.nearest(colour, alpha);
        if distance != 0 {
            self.inexact_colours += 1;
            self.max_squared_distance = self.max_squared_distance.max(distance);
        }
        self.cache.insert((colour, alpha), index);
        index
    }

    /// Returns `(palette_index, squared_distance)`; see
    /// [`DecodedPng::to_palette`] for the rules.
    fn nearest(&self, colour: [u8; 3], alpha: u8) -> (u8, u32) {
        if alpha == 0 {
            return (0, 0);
        }
        if alpha != 255 {
            warn!(
                "Pixel [{}, {}, {}, {}] is neither fully transparent nor fully opaque. Will drop the alpha channel.",
                colour[0], colour[1], colour[2], alpha,
            );
        }
        if self.index0 == Index0::TransparentOrPalette0 && colour == self.palette[0] {
            return (0, 0);
        }
        let first = if self.index0 == Index0::Colour { 0 } else { 1 };
        let mut best_index = first;
        let mut best_distance = u32::MAX;
        for (i, &entry) in self.palette.iter().enumerate().skip(first) {
            let dr = colour[0] as i32 - entry[0] as i32;
            let dg = colour[1] as i32 - entry[1] as i32;
            let db = colour[2] as i32 - entry[2] as i32;
            let distance = (dr * dr + dg * dg + db * db) as u32;
            if distance < best_distance {
                best_distance = distance;
                best_index = i;
            }
        }
        (best_index as u8, best_distance)
    }
}

/// Returns `(new_width, new_height, left, top)` after cropping away edge rows
/// and columns in which every pixel is `index`.
fn find_trim(pixels: &[u8], width: usize, height: usize, index: u8) -> (usize, usize, usize, usize) {
    let row_is_empty = |y: usize| pixels[y * width..(y + 1) * width].iter().all(|&p| p == index);
    let column_is_empty = |x: usize| (0..height).all(|y| pixels[y * width + x] == index);

    let Some(top) = (0..height).find(|&y| !row_is_empty(y)) else {
        debug!("Image is entirely index {index}; trimming to 0x0");
        return (0, 0, 0, 0);
    };
    let bottom = (0..height).rev().find(|&y| !row_is_empty(y)).unwrap_or(top);
    let left   = (0..width).find(|&x| !column_is_empty(x)).unwrap_or(0);
    let right  = (0..width).rev().find(|&x| !column_is_empty(x)).unwrap_or(left);

    let (new_width, new_height) = (right - left + 1, bottom - top + 1);
    debug!(
        "Trimming {} rows from top, {} from bottom, {} columns from left, {} from right; {}x{} -> {}x{}",
        top, height - 1 - bottom, left, width - 1 - right, width, height, new_width, new_height,
    );
    (new_width, new_height, left, top)
}

fn cast<T: TryFrom<u32>>(value: u32, name: &'static str) -> Result<T, Error> {
    T::try_from(value).map_err(|_| Error::Validation(format!("{name} ({value}) out of range")))
}

fn to_u32<T: TryInto<u32>>(value: T, name: &'static str) -> Result<u32, Error> {
    value.try_into().map_err(|_| Error::Validation(format!("{name} out of u32 range")))
}


#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use tempfile::{tempdir, TempDir};

    /// Returns a fresh temporary directory plus a path inside it. The
    /// directory is removed when the returned `TempDir` is dropped.
    fn tmp_path(name: &str) -> (TempDir, PathBuf) {
        let dir = tempdir().unwrap();
        let path = dir.path().join(name);
        (dir, path)
    }

    /// Writes a PNG with the `png` crate directly, for inputs `write_png`
    /// cannot produce.
    fn write_raw_png(
        path: &Path,
        (width, height): (u32, u32),
        colour: png::ColorType,
        depth: png::BitDepth,
        data: &[u8],
        palette: Option<&[u8]>,
        trns: Option<&[u8]>,
    ) {
        let mut encoder = png::Encoder::new(BufWriter::new(File::create(path).unwrap()), width, height);
        encoder.set_color(colour);
        encoder.set_depth(depth);
        if let Some(p) = palette { encoder.set_palette(p.to_vec()); }
        if let Some(t) = trns    { encoder.set_trns(t.to_vec()); }
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(data).unwrap();
        writer.finish().unwrap();
    }

    fn rgb_png(path: &Path, size: (u32, u32), pixels: &[[u8; 3]]) {
        write_raw_png(path, size, png::ColorType::Rgb, png::BitDepth::Eight, pixels.as_flattened(), None, None);
    }

    fn rgba_png(path: &Path, size: (u32, u32), pixels: &[[u8; 4]]) {
        write_raw_png(path, size, png::ColorType::Rgba, png::BitDepth::Eight, pixels.as_flattened(), None, None);
    }

    /// A small palette in which entries 1 and 3 have the same colour, and
    /// entry 0 is an ordinary colour.
    fn palette_with_duplicates() -> Vec<[u8; 3]> {
        vec![[10, 20, 30], [200, 0, 0], [0, 200, 0], [200, 0, 0], [0, 0, 200]]
    }

    fn image(width: u16, height: u16, pixels: Vec<u8>, palette: Vec<[u8; 3]>) -> IndexedPng<u16> {
        IndexedPng::new(Size::new(width, height), pixels, palette)
    }

    fn indexed(decoded: DecodedPng<u16>) -> IndexedPng<u16> {
        match decoded {
            DecodedPng::Indexed(img) => img,
            DecodedPng::Truecolour(_) => panic!("expected an indexed PNG"),
        }
    }

    fn truecolour(decoded: DecodedPng<u16>) -> TruecolourPng<u16> {
        match decoded {
            DecodedPng::Truecolour(img) => img,
            DecodedPng::Indexed(_) => panic!("expected a truecolour PNG"),
        }
    }

    // ── Indexed round trip ────────────────────────────────────────────────

    #[test]
    fn indexed_round_trip_keeps_indices_palette_and_text() -> Result<(), Error> {
        let (_dir, path) = tmp_path("rt.png");
        let original = image(3, 2, vec![0, 1, 3, 3, 1, 0], palette_with_duplicates())
            .with_text("ironimage:pcx", "v=1;dpi=640,480")
            .with_text("Comment", "åäö – UTF-8 survives");
        write_png(&original, &path)?;

        let read = indexed(read_png(&path)?);
        assert_eq!(read, original);
        assert_eq!(read.text("ironimage:pcx"), Some("v=1;dpi=640,480"));
        assert_eq!(read.text("missing"), None);
        Ok(())
    }

    #[test]
    fn to_palette_is_verbatim_for_matching_palette_with_duplicates() -> Result<(), Error> {
        let (_dir, path) = tmp_path("dup.png");
        let palette = palette_with_duplicates();
        let pixels = vec![1, 3, 1, 3, 0, 0];
        write_png(&image(2, 3, pixels.clone(), palette.clone()), &path)?;

        for index0 in [Index0::Colour, Index0::Transparent, Index0::TransparentOrPalette0] {
            let (img, conversion) = read_png::<u16>(&path)?.to_palette(&palette, index0)?;
            assert_eq!(conversion, Conversion::Verbatim);
            assert_eq!(img.pixels, pixels, "{index0:?}");
            assert_eq!(img.transparent_index, None);
        }
        Ok(())
    }

    #[test]
    fn to_palette_is_verbatim_when_png_palette_is_a_prefix() -> Result<(), Error> {
        let (_dir, path) = tmp_path("prefix.png");
        let full = greyscale_palette();
        write_png(&image(2, 1, vec![0, 3], full[..4].to_vec()), &path)?;

        let (img, conversion) = read_png::<u16>(&path)?.to_palette(&full, Index0::Transparent)?;
        assert_eq!(conversion, Conversion::Verbatim);
        assert_eq!(img.pixels, vec![0, 3]);
        assert_eq!(img.palette, full);
        Ok(())
    }

    #[test]
    fn transparent_index_round_trips_through_trns() -> Result<(), Error> {
        let (_dir, path) = tmp_path("trns.png");
        let original = image(2, 1, vec![2, 4], palette_with_duplicates()).with_transparent_index(2);
        write_png(&original, &path)?;
        assert_eq!(indexed(read_png(&path)?), original);
        Ok(())
    }

    #[test]
    fn writing_is_deterministic() -> Result<(), Error> {
        let dir = tempdir()?;
        let img = image(4, 4, (0..16).map(|i| i % 5).collect(), palette_with_duplicates()).with_text("k", "v");
        write_png(&img, dir.path().join("a.png"))?;
        write_png(&img, dir.path().join("b.png"))?;
        assert_eq!(fs::read(dir.path().join("a.png"))?, fs::read(dir.path().join("b.png"))?);
        Ok(())
    }

    #[test]
    fn public_api_accepts_pathbuf() -> Result<(), Error> {
        let (_dir, path) = tmp_path("pathbuf.png");
        let path: PathBuf = path;
        write_png(&image(1, 1, vec![0], vec![[0, 0, 0]]), path.clone())?;
        read_png::<u16>(path)?;
        Ok(())
    }

    // ── Reading other indexed PNGs ────────────────────────────────────────

    #[test]
    fn reads_low_bit_depth_indexed_pngs() -> Result<(), Error> {
        let (_dir, path) = tmp_path("4bit.png");
        let palette: Vec<u8> = (0..16u8).flat_map(|i| [i, i, i]).collect();
        // 3 pixels per row at 4 bits: indices 1, 2, 15 then 14, 0, 7; rows padded to whole bytes.
        write_raw_png(&path, (3, 2), png::ColorType::Indexed, png::BitDepth::Four,
            &[0x12, 0xF0, 0xE0, 0x70], Some(&palette), None);
        assert_eq!(indexed(read_png(&path)?).pixels, vec![1, 2, 15, 14, 0, 7]);

        let (_dir, path) = tmp_path("1bit.png");
        write_raw_png(&path, (10, 1), png::ColorType::Indexed, png::BitDepth::One,
            &[0b1010_0001, 0b1100_0000], Some(&[0, 0, 0, 255, 255, 255]), None);
        assert_eq!(indexed(read_png(&path)?).pixels, vec![1, 0, 1, 0, 0, 0, 0, 1, 1, 1]);
        Ok(())
    }

    #[test]
    fn indexed_png_with_partial_alpha_is_read_as_truecolour() -> Result<(), Error> {
        let (_dir, path) = tmp_path("partial.png");
        write_raw_png(&path, (2, 1), png::ColorType::Indexed, png::BitDepth::Eight,
            &[0, 1], Some(&[1, 2, 3, 4, 5, 6]), Some(&[0, 128]));
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[1, 2, 3, 0], [4, 5, 6, 128]]);
        Ok(())
    }

    #[test]
    fn indexed_png_with_two_transparent_entries_is_read_as_truecolour() -> Result<(), Error> {
        let (_dir, path) = tmp_path("two.png");
        write_raw_png(&path, (2, 1), png::ColorType::Indexed, png::BitDepth::Eight,
            &[0, 1], Some(&[1, 2, 3, 4, 5, 6]), Some(&[0, 0]));
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[1, 2, 3, 0], [4, 5, 6, 0]]);
        Ok(())
    }

    #[test]
    fn rejects_indexed_png_with_index_outside_palette() {
        let (_dir, path) = tmp_path("oob.png");
        write_raw_png(&path, (2, 1), png::ColorType::Indexed, png::BitDepth::Eight,
            &[0, 2], Some(&[1, 2, 3, 4, 5, 6]), None);
        let err = read_png::<u16>(&path).unwrap_err();
        assert!(matches!(err, Error::PaletteIndexOutOfRange { index: 2, palette_len: 2 }), "{err:?}");
    }

    #[test]
    fn reordered_png_palette_is_remapped_by_colour() -> Result<(), Error> {
        let (_dir, path) = tmp_path("reordered.png");
        let palette = vec![[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]];
        // An editor saved the image with the palette reversed and shrunk to three entries.
        let saved_palette = vec![[0, 0, 255], [0, 255, 0], [255, 0, 0]];
        write_png(&image(3, 1, vec![2, 1, 0], saved_palette), &path)?;

        let (img, conversion) = read_png::<u16>(&path)?.to_palette(&palette, Index0::Colour)?;
        assert_eq!(img.pixels, vec![1, 2, 3]);
        assert_eq!(img.palette, palette);
        assert_eq!(conversion, Conversion::ColourMatched { inexact_colours: 0, max_squared_distance: 0 });
        Ok(())
    }

    #[test]
    fn remapping_carries_png_transparent_index_to_index_zero() -> Result<(), Error> {
        let (_dir, path) = tmp_path("remap_trns.png");
        let palette = vec![[0, 0, 0], [255, 0, 0]];
        write_png(&image(2, 1, vec![1, 0], vec![[9, 9, 9], [255, 0, 0]]).with_transparent_index(0), &path)?;

        let (img, _) = read_png::<u16>(&path)?.to_palette(&palette, Index0::Transparent)?;
        assert_eq!(img.pixels, vec![1, 0]);
        assert_eq!(img.transparent_index, Some(0));
        Ok(())
    }

    // ── Reading truecolour PNGs ───────────────────────────────────────────

    #[test]
    fn reads_rgb_rgba_greyscale_and_16_bit_pngs() -> Result<(), Error> {
        let (_dir, path) = tmp_path("rgb.png");
        rgb_png(&path, (2, 1), &[[1, 2, 3], [4, 5, 6]]);
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[1, 2, 3, 255], [4, 5, 6, 255]]);

        let (_dir, path) = tmp_path("rgba.png");
        rgba_png(&path, (1, 1), &[[1, 2, 3, 0]]);
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[1, 2, 3, 0]]);

        let (_dir, path) = tmp_path("grey.png");
        write_raw_png(&path, (2, 1), png::ColorType::GrayscaleAlpha, png::BitDepth::Eight, &[7, 255, 9, 0], None, None);
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[7, 7, 7, 255], [9, 9, 9, 0]]);

        let (_dir, path) = tmp_path("rgb16.png");
        write_raw_png(&path, (1, 1), png::ColorType::Rgb, png::BitDepth::Sixteen, &[0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC], None, None);
        assert_eq!(truecolour(read_png(&path)?).pixels, vec![[0x12, 0x56, 0x9A, 255]]);
        Ok(())
    }

    #[test]
    fn reads_text_written_after_the_image_data() -> Result<(), Error> {
        let (_dir, path) = tmp_path("late_text.png");
        let mut encoder = png::Encoder::new(BufWriter::new(File::create(&path)?), 1, 1);
        encoder.set_color(png::ColorType::Rgb);
        encoder.add_text_chunk("early".into(), "tEXt".into())?;
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&[0, 0, 0])?;
        writer.write_text_chunk(&png::text_metadata::ZTXtChunk::new("late", "zTXt"))?;
        writer.finish()?;

        let decoded = read_png::<u16>(&path)?;
        assert_eq!(decoded.text("early"), Some("tEXt"));
        assert_eq!(decoded.text("late"), Some("zTXt"));
        Ok(())
    }

    #[test]
    fn truecolour_matching_counts_inexact_colours() -> Result<(), Error> {
        let (_dir, path) = tmp_path("inexact.png");
        rgb_png(&path, (3, 1), &[[200, 0, 0], [198, 0, 0], [0, 0, 190]]);

        let (img, conversion) = read_png::<u16>(&path)?.to_palette(&palette_with_duplicates(), Index0::Transparent)?;
        // Ties go to the lowest index, so the duplicated red is always 1.
        assert_eq!(img.pixels, vec![1, 1, 4]);
        assert_eq!(conversion, Conversion::ColourMatched { inexact_colours: 2, max_squared_distance: 100 });
        Ok(())
    }

    #[test]
    fn semi_transparent_pixels_are_treated_as_opaque() -> Result<(), Error> {
        let (_dir, path) = tmp_path("semi.png");
        rgba_png(&path, (2, 1), &[[200, 0, 0, 128], [0, 0, 0, 0]]);
        let (img, _) = read_png::<u16>(&path)?.to_palette(&palette_with_duplicates(), Index0::Transparent)?;
        assert_eq!(img.pixels, vec![1, 0]);
        Ok(())
    }

    #[test]
    fn index0_decides_how_opaque_pixels_relate_to_index_zero() -> Result<(), Error> {
        let (_dir, path) = tmp_path("index0.png");
        let palette = vec![[0, 0, 0], [10, 10, 10], [255, 255, 255]];
        // Transparent, exactly palette[0], and near palette[0].
        rgba_png(&path, (3, 1), &[[50, 50, 50, 0], [0, 0, 0, 255], [1, 1, 1, 255]]);

        let pixels = |index0| -> Result<(Vec<u8>, Option<u8>), Error> {
            let (img, _) = read_png::<u16>(&path)?.to_palette(&palette, index0)?;
            Ok((img.pixels, img.transparent_index))
        };
        assert_eq!(pixels(Index0::Colour)?,                (vec![0, 0, 0], None));
        assert_eq!(pixels(Index0::Transparent)?,           (vec![0, 1, 1], Some(0)));
        assert_eq!(pixels(Index0::TransparentOrPalette0)?, (vec![0, 0, 1], Some(0)));
        Ok(())
    }

    #[test]
    fn to_palette_validates_palette_length() -> Result<(), Error> {
        let (_dir, path) = tmp_path("pal.png");
        rgb_png(&path, (1, 1), &[[0, 0, 0]]);
        let decoded = read_png::<u16>(&path)?;

        assert!(matches!(decoded.clone().to_palette(&[], Index0::Colour), Err(Error::EmptyPalette)));
        assert!(matches!(
            decoded.clone().to_palette(&[[0, 0, 0]; 257], Index0::Colour),
            Err(Error::PaletteTooLong { actual: 257, max: 256 }),
        ));
        assert!(matches!(
            decoded.clone().to_palette(&[[0, 0, 0]], Index0::Transparent),
            Err(Error::PaletteTooShort { actual: 1, required: 2 }),
        ));
        assert_eq!(decoded.to_palette(&[[0, 0, 0]], Index0::Colour)?.0.pixels, vec![0]);
        Ok(())
    }

    #[test]
    fn rejects_dimensions_that_do_not_fit_in_s() {
        let (_dir, path) = tmp_path("wide.png");
        rgb_png(&path, (256, 1), &[[0, 0, 0]; 256]);
        assert!(matches!(read_png::<u8>(&path), Err(Error::Validation(_))));
        assert!(read_png::<u16>(&path).is_ok());
    }

    // ── write_png validation ──────────────────────────────────────────────

    #[test]
    fn write_png_validates_its_input() {
        let (_dir, path) = tmp_path("invalid.png");
        let palette = palette_with_duplicates();
        let write = |img: IndexedPng<u16>| write_png(&img, &path).unwrap_err();

        assert!(matches!(write(image(2, 2, vec![0; 3], palette.clone())), Error::Validation(_)));
        assert!(matches!(write(image(0, 2, vec![], palette.clone())), Error::Validation(_)));
        assert!(matches!(write(image(1, 1, vec![0], vec![])), Error::EmptyPalette));
        assert!(matches!(
            write(image(1, 1, vec![0], vec![[0, 0, 0]; 257])),
            Error::PaletteTooLong { actual: 257, max: 256 },
        ));
        assert!(matches!(
            write(image(1, 1, vec![5], palette.clone())),
            Error::PaletteIndexOutOfRange { index: 5, palette_len: 5 },
        ));
        assert!(matches!(
            write(image(1, 1, vec![0], palette.clone()).with_transparent_index(7)),
            Error::PaletteIndexOutOfRange { index: 7, palette_len: 5 },
        ));
        for keyword in ["", " lead", "trail ", "two  spaces", "tab\there", "emoji😀", &"k".repeat(80)] {
            assert!(
                matches!(write(image(1, 1, vec![0], palette.clone()).with_text(keyword, "x")), Error::InvalidTextKeyword(_)),
                "{keyword:?}",
            );
        }
        assert!(write_png(&image(1, 1, vec![0], palette).with_text("Ünïcode ok", "x"), &path).is_ok());
    }

    // ── Canvas helpers ────────────────────────────────────────────────────

    #[test]
    fn trim_crops_edges_of_the_given_index() -> Result<(), Error> {
        #[rustfmt::skip]
        let pixels = vec![
            0, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 2, 0,
        ];
        let img = image(4, 3, pixels, greyscale_palette()).with_text("k", "v");
        let (trimmed, offset) = img.trim::<u8>(0)?;
        assert_eq!((trimmed.width, trimmed.height), (2, 2));
        assert_eq!(trimmed.pixels, vec![1, 0, 0, 2]);
        assert_eq!(offset, Offset::new(1, 1));
        assert_eq!(trimmed.text("k"), Some("v"));

        assert_eq!(trimmed.place_on_canvas(offset, Size::new(4, 3), 0)?, img);
        Ok(())
    }

    #[test]
    fn trim_of_uniform_image_is_empty_at_origin() -> Result<(), Error> {
        let (trimmed, offset) = image(3, 2, vec![7; 6], greyscale_palette()).trim::<u16>(7)?;
        assert_eq!((trimmed.width, trimmed.height, trimmed.pixels.len()), (0, 0, 0));
        assert_eq!(offset, Offset::new(0, 0));
        assert_eq!(trimmed.place_on_canvas(offset, Size::new(3, 2), 7)?.pixels, vec![7; 6]);
        Ok(())
    }

    #[test]
    fn trim_keeps_inner_rows_and_columns_of_the_index() -> Result<(), Error> {
        let (trimmed, offset) = image(3, 3, vec![1, 0, 1, 0, 0, 0, 1, 0, 1], greyscale_palette()).trim::<u16>(0)?;
        assert_eq!((trimmed.width, trimmed.height), (3, 3));
        assert_eq!(offset, Offset::new(0, 0));
        Ok(())
    }

    #[test]
    fn blit_copies_into_place_and_rejects_overflow() -> Result<(), Error> {
        let mut canvas = image(3, 2, vec![9; 6], greyscale_palette());
        let tile = image(2, 1, vec![1, 2], greyscale_palette());
        canvas.blit(&tile, Offset::new(1u8, 1))?;
        assert_eq!(canvas.pixels, vec![9, 9, 9, 9, 1, 2]);

        assert!(matches!(canvas.blit(&tile, Offset::new(2u8, 0)), Err(Error::Validation(_))));
        assert!(matches!(canvas.blit(&tile, Offset::new(0u8, 2)), Err(Error::Validation(_))));
        assert!(matches!(
            canvas.blit(&image(2, 2, vec![0; 3], greyscale_palette()), Offset::new(0u8, 0)),
            Err(Error::Validation(_)),
        ));
        Ok(())
    }

    // ── Palettes ──────────────────────────────────────────────────────────

    #[test]
    fn read_rgb_palette_reads_exactly_768_bytes() -> Result<(), Error> {
        let (_dir, path) = tmp_path("pal.pal");
        let bytes: Vec<u8> = (0..768u32).map(|i| (i % 256) as u8).collect();
        fs::write(&path, &bytes)?;
        let palette = read_rgb_palette(&path)?;
        assert_eq!(palette.len(), 256);
        assert_eq!(palette[0], [0, 1, 2]);
        assert_eq!(palette[255], [253, 254, 255]);
        Ok(())
    }

    #[test]
    fn read_rgb_palette_rejects_wrong_length() -> Result<(), Error> {
        for len in [767, 769] {
            let (_dir, path) = tmp_path("pal.pal");
            fs::write(&path, vec![0u8; len])?;
            assert!(matches!(
                read_rgb_palette(&path),
                Err(Error::PaletteFileWrongLength { actual, expected: 768 }) if actual == len,
            ));
        }
        Ok(())
    }

    #[test]
    fn greyscale_palette_is_256_grey_entries() {
        let palette = greyscale_palette();
        assert_eq!(palette.len(), 256);
        assert!(palette.iter().enumerate().all(|(i, &c)| c == [i as u8; 3]));
    }
}
