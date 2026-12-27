# Footprint Splattin

Also called: Footprint splatting

## Overview
Footprint splattin is a volume rendering technique that refines standard splatting by using precomputed footprint tables to adapt kernel spread to the current view orientation and projection type [S1, unofficial]. It distinguishes itself from naive isotropic splatting by allowing precise control over kernel spread to balance hole filling and sharpness without excessive computation [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: Volume data, camera parameters (view orientation, projection type), kernel spread parameter [G].
- Output: Compositing buffer (image plane) [G].

**Data Structures:**
- **Footprint Table:** A precomputed lookup structure mapping view orientations and projection types to specific footprint shapes [S1, unofficial].
- **Buffer:** A screen-space buffer to accumulate contributions, optionally using a sheet-buffer approach to mitigate immediate overlap issues by buffering a plane's contributions before global compositing [S1, unofficial].

**Steps:**
1. **Precomputation:** Generate footprint tables for various view orientations and projection types [S1, unofficial].
2. **Parameter Selection:** Set the kernel spread parameter to $1.6$ times the voxel spacing to balance hole filling and sharpness [S1, unofficial].
3. **Rasterization:** For each voxel, retrieve the corresponding footprint from the table based on the current view orientation and projection type, project it onto the screen, and rasterize it to accumulate the voxel's value and opacity into the compositing buffer [G].
4. **Compositing:** If using a sheet-buffer approach, flush the buffered contributions for each plane to the global buffer to handle overlaps correctly [S1, unofficial].

**Parameters:**
- Kernel spread: Typically $1.6 \times$ voxel spacing [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Perspective Distortion:** The footprint must account for perspective distortion, where the shape changes from circular to elliptical or irregular depending on depth and viewing angle [G].
- **Hole Filling:** Insufficient kernel spread leads to visible holes between voxels, while excessive spread causes blurring [S1, unofficial].

## Subtopics

### [Orthographic Voxel-Driven Splatting](23886-orthographic-voxel-driven-splatting.md)
Projects voxels onto the image plane using precomputed footprint polygons and accumulates contributions into a footprint table under orthographic projection. It distinguishes itself from perspective splatting by leveraging the linearity of orthographic projection to perform incremental arithmetic for footprint placement and pixel accumulation, significantly reducing computational overhead. Choose this variant when performance is critical and perspective distortion is not a concern [G].

## Operating characteristics
- **Time Complexity:** Not given in the sources [G].
- **Memory Complexity:** Not given in the sources [G].
- **Strengths:** Precise control over kernel spread; balances quality and performance; reduces aliasing compared to naive splatting [S1, unofficial].
- **Limitations:** Requires precomputation; may still suffer from blurring if isotropic kernels are used, though elliptical weighted average (EWA) splatting offers higher fidelity [S1, unofficial].
- **When to use:** When precise control over kernel spread is needed and precomputation is feasible [S1, unofficial].
- **When not to use:** When perspective distortion is severe and precomputed tables cannot cover all orientations efficiently, or when higher fidelity anti-aliasing is required [S1, unofficial].

## Background
Footprint splattin is a refinement of the original splatting method, addressing quality limitations such as blurring or aliasing from isotropic kernels [S1, unofficial]. It leverages precomputed footprint tables to adapt to view orientation and projection type [S1, unofficial].

## Sources
[S1] volume rendering, https://grokipedia.com/page/Volume_rendering, fetched 2026-10-26 (unofficial)
