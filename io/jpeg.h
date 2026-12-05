#pragma once
// JPEG decoder for phone photos, written to give the same pixels as libjpeg-turbo's defaults (what Pillow, OpenCV and
// every browser use): ISLOW integer IDCT (jidctint.c), "fancy" triangle-filter upsampling for h2v1 / h2v2 / h1v2 and
// sample replication otherwise (jdsample.c), fixed-point YCbCr->RGB tables (jdcolor.c).
//
// Supported: baseline sequential, extended sequential 8-bit (SOF1) and progressive (SOF2, all four scan types: DC first,
// DC refinement, AC first, AC refinement); several DHT/DQT tables (also redefined between scans), DRI restart intervals,
// 8-bit samples, any sampling factors 1..4 per axis as long as libjpeg itself could upsample them (the largest factor
// must be a multiple of every other one), interleaved and non-interleaved scans; 1 component (gray), 3 (YCbCr or RGB)
// and 4 (CMYK / YCCK) components; JFIF, Adobe APP14 and the EXIF orientation tag (both byte orders, ICC ignored).
// Colour: 1 component -> 1 channel, everything else -> 3 channels (RGB). CMYK and YCCK follow Pillow's convention
// (Adobe polarity: stored 255 = no ink) and Pillow's CMYK->RGB formula, i.e. the result equals Image.convert("RGB").
//
// Rejected with std::runtime_error (never a crash, never garbage): arithmetic coding (SOF9..15), lossless, hierarchical,
// 12-bit or other precisions than 8, unknown or malformed markers and segments, missing quantisation / Huffman tables,
// missing scans, a progressive image whose scans do not bring every coefficient to full precision, entropy data that is
// truncated or corrupt, width * height above max_pixels (checked before anything is allocated), and files that are far
// too short to hold the pixels they announce (a few bytes may not claim a 100 megapixel image).
//
// scale_denom 2, 4, 8 decodes directly at 1/2, 1/4, 1/8 size with libjpeg's reduced IDCTs (4x4, 2x2, 1x1; subsampled
// chroma gets the larger IDCT size libjpeg picks so that it needs no upsampling): the output is ceil(w/denom) x
// ceil(h/denom) and equals Pillow's Image.draft() decode, so a 12 MP photo can be thumbnailed in a fraction of the time.
//
// Not applied: the EXIF orientation is only reported (exif_orientation, 1 when absent or invalid); the caller rotates.
// ICC profiles, thumbnails and MPF secondary images are ignored (decoding stops at the first EOI; a missing EOI is fine
// when all scan data is there).
// Memory: baseline decodes block by block (no coefficient buffer) into one sample plane per component and then converts
// row by row: planes + output, i.e. 1.5x the output for 4:2:0 (12 MP: 51 MiB heap for the 36 MB RGB result), 2x for
// 4:4:4. Progressive keeps 2 bytes per coefficient until the last scan, then frees them before the colour conversion.
// The work and the memory are bounded by max_pixels (a few bytes per pixel) and by the file size: a scan costs at least one
// bit per block, so a file too short for the size it announces is refused before the planes are allocated, and at most 256
// scans are read. Single-threaded, no SIMD, no global state (thread-safe; the colour tables are built once on first use).
// Measured here (-O2, no SIMD): 12 MP 4:2:0 baseline 0.12 s (clang) / 0.17 s (gcc), progressive 0.25 s, scale 1/8 0.06 s.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aic::io {

struct JpegImage {
  int width = 0, height = 0;    // of the decoded (possibly scaled) image
  int channels = 0;             // 1 (gray) or 3 (RGB)
  std::vector<uint8_t> pixels;  // interleaved HWC, width * height * channels bytes
  int exif_orientation = 1;     // 1..8 as in the EXIF spec, 1 when absent
};

// What jpeg_info finds in the headers (nothing after the first SOS is read).
struct JpegInfo {
  int width = 0, height = 0;    // full size, as stored in the frame header
  int channels = 0;             // what decode_jpeg would return: 1 or 3
  int components = 0;           // components in the file: 1, 3 or 4 (CMYK / YCCK)
  bool progressive = false;
  int exif_orientation = 1;
};

// Throws std::runtime_error on anything listed in the header comment. scale_denom must be 1, 2, 4 or 8.
JpegImage decode_jpeg(const uint8_t* data, size_t size, int scale_denom = 1, size_t max_pixels = 150000000);

// Reads only the marker segments before the first scan. Throws for what decode_jpeg would reject while parsing the headers
// (not a JPEG, arithmetic / lossless / 12-bit frames, malformed segments), but does not look at the entropy-coded data.
JpegInfo jpeg_info(const uint8_t* data, size_t size);

}  // namespace aic::io
