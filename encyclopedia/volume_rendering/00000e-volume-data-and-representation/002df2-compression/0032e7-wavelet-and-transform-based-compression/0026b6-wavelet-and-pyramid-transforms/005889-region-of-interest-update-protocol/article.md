# Region of Interest Update Protocol

Also called: Dynamic resolution update

## Overview
The Region of Interest (ROI) Update Protocol enables interactive isosurface extraction from wavelet-compressed volume data by maintaining a low-resolution global view and a high-resolution local view [S1, unofficial]. It avoids full-volume reconstruction by selectively processing only the high-resolution region and its boundary [S1, unofficial]. A cushion region is used to handle transitions between resolution levels during isosurface extraction [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Full-resolution volume data, user-specified low-resolution level $l$, user-specified high-resolution level $h$, and the current ROI bounding box [S1, unofficial].
- Output: Isosurface mesh for a specified isovalue [S1, unofficial].

**Data Structures:**
- Wavelet coefficients are stored and modified according to the resolution levels [S1, unofficial].
- A cushion region surrounds the high-resolution ROI to store modified coefficients [S1, unofficial].

**Parameters:**
- $l$: User-specified low-resolution level (number of subsampling iterations) [S1, unofficial].
- $h$: User-specified high-resolution level [S1, unofficial].
- $l'$: New low-resolution level (if updated) [S1, unofficial].
- $h'$: New high-resolution level (if updated) [S1, unofficial].
- Constraint: $\log_2(s) > l > h$, where $s$ is the data dimension [S1, unofficial].

**Algorithm Steps:**
1. Perform $l$ iterations of the forward wavelet transform on the full data set to bring it down to the user-specified low-resolution level [S1, unofficial].
2. Store wavelet coefficients in the cushion region, and then modify them [S1, unofficial].
3. Perform $(l - h)$ iterations of the reverse wavelet transform only on the high-resolution region [S1, unofficial].
4. Modify data points at the center of boundary faces after each iteration [S1, unofficial].
5. Perform isosurface extraction [S1, unofficial]. Different resolution regions are processed by separate calls to the synchronized templates function [S1, unofficial].
6. If the ROI moves or resizes, isosurface extraction is required only in the region $(H - H') \cup (C' - C) \cup C \cup C'$, where $H$ and $H'$ are the old and new high-resolution regions, and $C$ and $C'$ are the old and new cushions [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def roi_update_protocol(volume_data, l, h, roi_box, cushion_width):
    # Step 1: Full forward transform to low resolution
    wavelet_coeffs = forward_wavelet_transform(volume_data, iterations=l)
    
    # Step 2: Cushion preparation
    cushion_box = expand_box(roi_box, cushion_width)
    cushion_coeffs = extract_subband_coeffs(wavelet_coeffs, cushion_box)
    modify_cushion_coefficients(cushion_coeffs)
    
    # Step 3 & 4: Partial reverse transform and boundary modification
    reconstructed_data = volume_data.copy()
    for iteration in range(l - h):
        reconstructed_data = reverse_wavelet_transform(reconstructed_data, roi_box, iteration)
        modify_boundary_faces(reconstructed_data, roi_box)
        
    # Step 5: Isosurface extraction
    mesh = synchronized_templates_extraction(reconstructed_data, wavelet_coeffs, roi_box)
    return mesh

def update_roi(old_roi, new_roi, old_cushion, new_cushion, volume_data, l, h):
    # Step 6: ROI update optimization
    changed_region = union(
        difference(old_roi, new_roi),
        difference(new_cushion, old_cushion),
        old_cushion,
        new_cushion
    )
    mesh = synchronized_templates_extraction(volume_data, changed_region, l, h)
    return mesh

def forward_wavelet_transform(data, iterations):
    # [G] Recursive separable 1D filter bank applied along each axis
    coeffs = data
    for _ in range(iterations):
        coeffs = apply_separable_wavelet(coeffs)
    return coeffs

def reverse_wavelet_transform(data, region, iteration):
    # [G] Inverse transform applied only within the specified region
    return apply_inverse_separable_wavelet(data, region)

def expand_box(box, width):
    # [G] Standard padding operation
    return box.expand(width)

def extract_subband_coeffs(coeffs, region):
    # [G] Standard coefficient extraction
    return coeffs.get_region(region)

def modify_cushion_coefficients(coeffs):
    # [G] Modifies coefficients to ensure smooth transitions
    coeffs.apply_boundary_adjustment()

def modify_boundary_faces(data, region):
    # [G] Modifies data points at the center of boundary faces
    data.adjust_boundary_faces(region)

def synchronized_templates_extraction(data, coeffs, region):
    # [G] Standard isosurface extraction using synchronized templates
    return extract_isosurface(data, coeffs, region)

def union(*regions):
    return set().union(*regions)

def difference(region_a, region_b):
    return region_a - region_b
```

## Subtopics

### [Region Adaptive Hierarchical Transform (RAHT)](18506-region-adaptive-hierarchical-transform-raht.md)
RAHT is a bottom-up transform that reorganizes color attributes along an octree, pairing neighboring voxels to produce low-frequency (DC) and high-frequency coefficients. It solves the problem of compressing sparse point cloud attributes by adaptively applying a 2-point Haar transform to spatially neighboring points, progressively grouping them to exploit local correlation. Unlike graph-based transforms that require costly eigen-decompositions, RAHT relies on simple pairwise operations, making it computationally efficient and suitable for real-time compression.

## Operating characteristics
- Initialization requires a full forward transform [S1, unofficial].
- Subsequent updates and extraction are limited to the high-resolution region, its cushion, and the changed region upon ROI movement [S1, unofficial].
- Tested on a two-processor SGI Octane with an MX1 Silicon Graphics board, 256 MB RAM, and a 32 MB Matrox Millennium 400 video card running Windows NT [S1, unofficial].
- The optimization for ROI movement was not implemented in the cited study, so performance gains for dynamic movement are theoretical [S1, unofficial].

## Background
The method was proposed in "Seamless Multiresolution Isosurfaces Using Wavelets" by the ASCI/Atmospheric Center for Astrophysical Thermonuclear Flashes at the University of Chicago [S1, unofficial].

## Sources
[S1] Seamless Multiresolution Isosurfaces Using Wavelets, https://digital.library.unt.edu/ark:/67531/metadc702274/, fetched 2026-10-26 (unofficial)
