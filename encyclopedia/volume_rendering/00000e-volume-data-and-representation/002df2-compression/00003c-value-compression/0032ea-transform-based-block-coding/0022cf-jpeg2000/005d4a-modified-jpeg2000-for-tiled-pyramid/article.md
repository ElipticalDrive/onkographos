# Modified JPEG2000 for Tiled Pyramid

Also called: New Compression Scheme

## Overview
A modified JPEG2000 compression scheme adapted for tiled pyramid terrain visualization [S1, unofficial]. It modifies the image tiling process and wavelet transform application to allow efficient transmission and reconstruction of terrain data using tiled pyramids [S1, unofficial]. It sets itself apart from standard JPEG2000 by ensuring perfect tile reconstruction without visual artifacts at region frontiers, achieved by using the same coefficients for both synthesis and analysis processes [S1, unofficial].

## How it works
**Inputs:** A terrain image (or volume slice) to be compressed [S1, unofficial].
**Outputs:** Compressed data for a tiled pyramid structure, allowing progressive reconstruction of tiles [S1, unofficial].

**Data Structures:**
*   **Tiles:** The input image is split into several tiles of fixed size [S1, unofficial].
*   **Sub-bands:** Each tile undergoes a 2D analysis filter generating four coefficient sub-bands: LL (lowpass), HL, LH, HH (high-pass) [S1, unofficial].
*   **Codeblocks:** High-pass sub-band coefficients (HL, LH, HH) are grouped into codeblocks [S1, unofficial].
*   **LL Pyramid:** The LL sub-bands from all tiles at a given resolution are grouped to form a lower-resolution version of the image, which serves as the input for the next decomposition level [S1, unofficial].

**Steps:**

1.  **Tiling:** Split the input image into several tiles of fixed size [S1, unofficial].
2.  **Wavelet Transform (Analysis):** Apply a 2D analysis filter (Discrete Wavelet Transform, DWT) to each tile [S1, unofficial]. This generates four coefficient sub-bands: LL, HL, LH, and HH [S1, unofficial].
3.  **Codeblock Formation:** Group the high-pass sub-band coefficients (HL, LH, HH) into codeblocks [S1, unofficial].
4.  **Quantization and Entropy Encoding:** Quantize and entropy encode each codeblock independently [S1, unofficial].
5.  **LL Sub-band Recombination:** Before applying the next wavelet transform step, group all LL sub-bands from the current level's tiles to form a lower-resolution version of the image [S1, unofficial].
6.  **Recursive Decomposition:** Repeat steps 2–5 on the new lower-resolution LL image until its size is smaller than the tile size [S1, unofficial].

**Decompression (Synthesis):**
1.  **Progressive Inverse Process:** Apply the inverse process progressively [S1, unofficial].
2.  **Modified Inverse DWT:** Use a modified inverse DWT module that applies only one step at a time [S1, unofficial].
3.  **Tile Reconstruction:** To reconstruct a specific tile, decompress its data and apply one wavelet transform step [S1, unofficial]. This step joins the coefficients of the children tiles' sub-bands (HL, LH, HH) with the data of the father tile's sub-band (LL) [S1, unofficial].

**Pitfalls and Edge Cases:**
*   **Boundary Artifacts:** Standard JPEG2000 without tiling generates visual artifacts at the borders of reconstructed regions because the analysis and synthesis processes use different information [S1, unofficial]. This scheme avoids this by ensuring the same coefficients are used for both synthesis and analysis, avoiding the use of coefficients from neighboring tiles in both processes [S1, unofficial].
*   **Tile Size Constraint:** The decomposition continues until the lower-resolution version size is smaller than the tile size [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def compress_tiled_pyramid(image, tile_size):
    """
    Compresses an image into a tiled pyramid structure using the Modified JPEG2000 scheme.
    Args:
        image: 2D array representing the terrain data.
        tile_size: Fixed size for each tile (width, height).
    Returns:
        A list of levels, where each level is a list of tile dictionaries.
    """
    pyramid_levels = []
    current_image = image

    # Step 6: Repeat until lower resolution version size is smaller than tile size
    while current_image.shape[0] >= tile_size[0] and current_image.shape[1] >= tile_size[1]:
        # Step 1: Split the image into several tiles of fixed size
        tiles = split_into_tiles(current_image, tile_size)
        level_data = []

        for tile in tiles:
            # Step 2: Apply a 2D analysis filter to each tile, generating four coefficient sub-bands
            ll, hl, lh, hh = apply_dwt(tile)  # Standard 2D DWT [G]

            # Step 3: Group high-pass sub-band coefficients into codeblocks
            codeblocks = group_into_codeblocks(hl, lh, hh)  # Standard codeblock formation [G]

            # Step 4: Quantize and entropy encode codeblocks independently
            compressed_codeblocks = []
            for cb in codeblocks:
                quantized = quantize(cb)  # Standard scalar quantization [G]
                encoded = entropy_encode(quantized)  # Standard entropy coding (e.g., MQ coder) [G]
                compressed_codeblocks.append(encoded)

            level_data.append({
                'tile_id': len(level_data),
                'compressed_codeblocks': compressed_codeblocks,
                'll_subband': ll
            })

        pyramid_levels.append(level_data)

        # Step 5: Before the next wavelet transform step, group all LL sub-bands into a lower resolution version
        next_image = recombine_ll_subbands(level_data, tile_size)  # Standard LL subband assembly [G]

        current_image = next_image

    return pyramid_levels

def decompress_tile(pyramid_levels, target_tile_id, target_level):
    """
    Decompresses a specific tile from the tiled pyramid.
    Args:
        pyramid_levels: The compressed pyramid structure.
        target_tile_id: The ID of the tile to reconstruct.
        target_level: The level in the pyramid where the tile resides.
    Returns:
        The reconstructed tile data.
    """
    level_data = pyramid_levels[target_level]
    tile_data = level_data[target_tile_id]

    # Decode and dequantize codeblocks
    decoded_codeblocks = []
    for encoded_cb in tile_data['compressed_codeblocks']:
        quantized = entropy_decode(encoded_cb)  # Standard inverse entropy coding [G]
        dequantized = dequantize(quantized)  # Standard inverse quantization [G]
        decoded_codeblocks.append(dequantized)

    # Reconstruct HL, LH, HH from codeblocks
    hl, lh, hh = reconstruct_subbands_from_codeblocks(decoded_codeblocks)  # Standard codeblock to subband mapping [G]

    # The LL subband is stored directly
    ll = tile_data['ll_subband']

    # Step 2 (Decomp): Use a modified inverse DWT module that applies only one step at a time
    # Step 3 (Decomp): Join the coefficients of the children tiles' sub-bands (HL, LH, HH) with the data of the father tile's sub-band (LL)
    reconstructed_tile = apply_inverse_dwt(ll, hl, lh, hh)  # Standard 2D Inverse DWT [G]

    return reconstructed_tile

def split_into_tiles(image, tile_size):
    tiles = []
    h, w = image.shape
    for y in range(0, h, tile_size[0]):
        for x in range(0, w, tile_size[1]):
            tiles.append(image[y:y+tile_size[0], x:x+tile_size[1]])
    return tiles
```

## Operating characteristics
*   **Compression Time:** Slightly increases compared to the original scheme due to the process of recombining LL sub-bands [S1, unofficial].
*   **Decompression Time:** Similar to the original compression scheme [S1, unofficial]. The difference is that inverse DWT steps are applied independently rather than consecutively [S1, unofficial].
*   **Performance Impact:** Compression is done off-line, so it does not affect real-time visualization performance [S1, unofficial].
*   **Strengths:** Perfect tile reconstruction without visual artifacts at region frontiers [S1, unofficial]. Allows the number of generated tiles to fit in the tiled pyramid [S1, unofficial].
*   **Limitations:** Slightly increased compression time due to LL recombination [S1, unofficial].

## Background
This strategy was used by Hayat et al. (2010) for online 3D terrain visualization [S1, unofficial]. It was proposed to solve problems found in previous strategies, such as visual artifacts at borders when using JPEG2000 without tiling [S1, unofficial].

## Sources
[S1] A NEW TERRAIN DATA COMPRESSION SCHEME FOR INTERACTIVE TERRAIN VISUALIZATION SYSTEMS, https://www.scitepress.org/PublishedPapers/2011/33244/, fetched 2026-10-27 (unofficial)
