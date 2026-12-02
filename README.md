# palpngrs
Rust library for converting between Palettized images and PNGs.
Palettized images are images that use an external colour palette
to define their colours. This reduces the size of the images and
is frequently used in older games. Rather than containing RGB
pixels, Palettized images contain indices into a palette.

This library writes palettized images as indexed PNGs, so the
palette indices and the palette itself are stored exactly, even
when the palette contains the same colour more than once. PNGs can
also carry text entries, for metadata that has to survive the
round trip. It can read 256-colour RGB palette files.

Any PNG can be read back. An indexed PNG whose palette matches the
one you give is taken verbatim. Other PNGs (truecolour images, or
indexed ones an image editor has reordered) are converted by
matching each colour to the nearest palette entry.

```rust
use palpngrs::{read_png, write_png, greyscale_palette, Index0, IndexedPng, Size};

fn main() -> Result<(), palpngrs::Error> {
    let palette = greyscale_palette();
    let image = IndexedPng::new(Size::new(2u16, 1), vec![0, 255], palette.clone())
        .with_text("Comment", "Made with palpngrs");
    write_png(&image, "image.png")?;

    let (read, _conversion) = read_png::<u16>("image.png")?.to_palette(&palette, Index0::Colour)?;
    assert_eq!(read.pixels, image.pixels);
    Ok(())
}
```

## Transparency
No palette index is transparent unless you say so with
`IndexedPng::with_transparent_index`, which makes that index fully
transparent in the written PNG.

When reading a PNG that has to be colour-matched, fully transparent
pixels always become index `0`, and `Index0` decides how opaque
pixels relate to index `0`:

* `Index0::Colour`: index `0` is an ordinary colour.
* `Index0::Transparent`: index `0` is reserved for transparency, and
  opaque pixels are never mapped to it.
* `Index0::TransparentOrPalette0`: as `Transparent`, but opaque pixels
  that exactly match `palette[0]` are taken to be transparent too.
  Use this for images whose transparent pixels were drawn as
  `palette[0]`.

## Trimming and canvases
`IndexedPng::trim` crops away edge rows and columns of a given index
and returns the offset of what remains. `IndexedPng::place_on_canvas`
does the reverse, and `IndexedPng::blit` copies one image onto
another, for instance to build a sprite sheet.

## Building
Requires Rust 1.88 or newer (for let chains in the 2024 edition).

```sh
cargo build              # debug build
cargo build --release    # optimised build
cargo test               # run the test suite
```
