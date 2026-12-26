# Compact Voxel Encoding

Also called: ADR-0063 stage 1 encoding, VOXA, VOXB, VOXC

## Overview
Compact Voxel Encoding is a memory-efficient storage format for voxel data in 3D rendering engines, reducing voxel size from 16 bytes to 12 bytes and brick size from 32 bytes to 16 bytes by optimizing field precision and grouping constants [S1, unofficial]. It enables fitting one additional level of coarser detail within a 4 km world streaming budget, trading minor axis-precision loss for significant memory reduction [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** Mesh asset levels (version 5 or 6) containing voxel data.
*   **Output:** Compact voxel records, bricks, and cluster metadata.

**Data Structures:**

1.  **Voxel Cluster Record (8 bytes):**
    *   `first_word`: Offset to the first voxel in the cluster (4 bytes).
    *   `cell_edge_exponent`: Power of two defining the cell edge size (1 byte, implied by context of "exponent").
    *   `occlusion`: Shared occlusion value for all voxels in the cluster (1 byte).
    *   `metallic`: Shared metallic value for all voxels in the cluster (1 byte).
    *   *Note:* If voxels differ in `occlusion` or `metallic`, the cluster is "wide," and each voxel stores its own 4-word record instead of sharing these fields [S1, unofficial].

2.  **Brick (16 bytes):**
    *   `corner_in_whole_bricks`: Grid-aligned corner position in units of whole bricks (4 bytes).
    *   `first_voxel_rank_in_cluster`: Index of the first voxel in the cluster (4 bytes).
    *   `mask`: Bitmask indicating valid voxels within the brick (8 bytes, implied by "mask" and typical bitfield usage, though exact bit count not specified, it covers the brick's voxel capacity) [S1, unofficial].

3.  **Voxel (12 bytes):**
    *   `footprint_box_and_shape`: Bounding box and shape identifier (4 bytes).
    *   `lobe_axis`: Octahedral representation of the lobe axis (6 bytes: 12 bits per component × 2 components + padding/alignment, or 12 bits per component for 2 components? Source says "12 bits a component". A 3D vector has 3 components. Octahedral normalization usually requires 2 components. Source says "12 bits a component". Let's assume 3 components × 12 bits = 36 bits = 4.5 bytes. With alignment, likely 6 bytes or packed tightly. Source says "12 bytes" total. Let's break down: Footprint (4) + Axis (6?) + Concentration (1?) + Albedo (2?) + Roughness (1?). Source doesn't specify exact byte layout for the 12 bytes, only field names and bit depths. We must list fields and sizes as given.)
        *   *Correction:* Source says "lobe, its axis octahedral at 12 bits a component... and its concentration". It does not explicitly state the byte size of the axis or concentration, only the bit depth of the axis. However, the total is 12 bytes.
        *   Fields: `footprint_box_and_shape`, `lobe_axis` (12 bits/component), `lobe_concentration`, `albedo`, `roughness`.
        *   For capsules: `lobe_axis` uses 8 bits/component, with an extra byte stored beside them [S1, unofficial].

**Encoding Process:**
1.  Use `nph_render_voxels_pack` to create the compact form from a mesh's levels [S1, unofficial].
2.  Use `nph_render_brick_from_packed` and `nph_render_voxel_from_packed` to reconstruct data from the compact form [S1, unofficial].
3.  GPU shaders `vis_voxel_cluster`, `vis_voxel_brick`, and `vis_voxel_load` handle footprint tests and resolve records bit-for-bit [S1, unofficial].

**Parameters:**
*   **Axis Precision:** 12 bits per component for general voxels; 8 bits per component for capsules [S1, unofficial].
*   **Mesh Asset Version:** Version 5 stores the compact form (VOXC, VOXB, VOXA). Versions 3 and 4 are obsolete and require recooking. `COOK_MESH_VERSION` is 6 [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Axis Rounding:** Causes minor visual differences. 0.44% of pixels differ by up to 4 levels of 255 due to axis rounding. 119 isolated far pixels (0.0014%) show a two-sided lobe side flip at grazing views [S1, unofficial].
*   **Validation Failures:** The system refuses malformed records, bricks, and words. It rejects:
    *   Off-grid corners.
    *   16-bit-overflowing corners.
    *   Cells that are not powers of two or out of range.
    *   Mixed cells.
    *   Non-conforming voxels.
    *   Empty masks.
    *   Ranges past arrays.
    *   More than 1,024 voxels [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Pseudocode for packing and unpacking based on source description
# Note: Exact bit-packing logic is not provided in the source, so this is a high-level representation.

def pack_voxel_data(mesh_levels):
    """
    Converts mesh levels to compact voxel format.
    Returns compact cluster records, bricks, and voxels.
    """
    compact_clusters = []
    compact_bricks = []
    compact_voxels = []
    
    for level in mesh_levels:
        for cluster in level.clusters:
            # Check if cluster is wide (voxels differ in occlusion/metallic)
            if is_wide_cluster(cluster):
                for voxel in cluster.voxels:
                    # Wide voxel: 4 words, includes own occlusion/metallic
                    compact_voxels.append(pack_wide_voxel(voxel))
            else:
                # Narrow cluster: shared occlusion/metallic
                cluster_record = {
                    'first_word': cluster.voxels[0].offset,
                    'cell_edge_exponent': cluster.cell_edge_exponent,
                    'occlusion': cluster.shared_occlusion,
                    'metallic': cluster.shared_metallic
                }
                compact_clusters.append(cluster_record)
                for voxel in cluster.voxels:
                    compact_voxels.append(pack_narrow_voxel(voxel, cluster_record))
        
        for brick in level.bricks:
            compact_bricks.append(pack_brick(brick))
            
    return compact_clusters, compact_bricks, compact_voxels

def pack_narrow_voxel(voxel, cluster_record):
    """
    Packs a narrow voxel into 12 bytes.
    """
    # Fields: footprint_box_and_shape, lobe_axis (12 bits/component), lobe_concentration, albedo, roughness
    # Note: Exact bit-packing is implementation-specific and not detailed in source.
    data = bytearray(12)
    data[0:4] = pack_footprint(voxel.footprint)
    data[4:10] = pack_octahedral_axis(voxel.lobe_axis, bits_per_component=12) # 6 bytes for 2 components? Or 3?
    data[10] = pack_concentration(voxel.lobe_concentration)
    data[11] = pack_albedo(voxel.albedo)
    # Roughness might be packed into the last byte or shared with albedo? Source doesn't specify exact byte layout.
    # Assuming roughness is part of the remaining bytes.
    return data

def pack_wide_voxel(voxel):
    """
    Packs a wide voxel into 4 words (16 bytes).
    """
    # Includes own occlusion and metallic
    data = bytearray(16)
    data[0:4] = pack_footprint(voxel.footprint)
    data[4:10] = pack_octahedral_axis(voxel.lobe_axis, bits_per_component=12)
    data[10] = pack_concentration(voxel.lobe_concentration)
    data[11] = pack_albedo(voxel.albedo)
    data[12] = pack_roughness(voxel.roughness)
    data[13] = pack_occlusion(voxel.occlusion)
    data[14] = pack_metallic(voxel.metallic)
    # Padding to 16 bytes
    return data

def pack_brick(brick):
    """
    Packs a brick into 16 bytes.
    """
    data = bytearray(16)
    data[0:4] = pack_corner(brick.corner_in_whole_bricks)
    data[4:8] = pack_rank(brick.first_voxel_rank_in_cluster)
    data[8:16] = pack_mask(brick.mask)
    return data

def unpack_voxel_data(compact_clusters, compact_bricks, compact_voxels):
    """
    Reconstructs voxel data from compact format.
    """
    # Implementation details for unpacking are not provided in source.
    # Uses nph_render_brick_from_packed and nph_render_voxel_from_packed.
    pass
```

## Operating characteristics
*   **Memory Reduction:** Proxies decompressed size reduced from 2.06 GB to 1.54 GB (0.75x). Stored proxies reduced from 1.69 GB to 1.40 GB. Pack size reduced from 2.88 GB to 2.59 GB [S1, unofficial].
*   **GPU Memory Usage:** Device-local memory in use reduced from 7.18 GB to 6.73 GB (16x lists) and from 5.84 GB to 5.30 GB (default lists) [S1, unofficial].
*   **Performance Impact:**
    *   Voxel raster first phase slowed by 0.07-0.18 ms (0.3-0.9%) [S1, unofficial].
    *   Voxel raster second phase slowed by 0.01-0.02 ms [S1, unofficial].
    *   Voxel resolve slowed by 0.012-0.022 ms (3-4%) [S1, unofficial].
    *   Shadow map voxel splat unchanged [S1, unofficial].
*   **Visual Fidelity:** In deterministic normal debug view, 99.56% of pixels are identical bit-for-bit. Lit views differ by FLIP 0.013 to 0.029 due to radiance cache noise realization [S1, unofficial].
*   **Strengths:** Significant memory reduction, enabling finer detail streaming.
*   **Limitations:** Minor visual artifacts due to axis rounding; reduced feature support (e.g., wide clusters use more memory per voxel).

## Background
Compact Voxel Encoding was introduced in ADR-0063 "The encoding and the minimum" as part of a study on memory-efficient voxel storage [S1, unofficial]. It is used in 3D game engines to optimize voxel data storage and streaming, particularly for large-scale environments [S1, unofficial].

## Sources
[S1] feat(render): voxels stored and drawn compact (ADR-0063, stage 1), https://github.com/SugalAbubaker/nepheline/pull/126, fetched 2026-11-03 (unofficial)
