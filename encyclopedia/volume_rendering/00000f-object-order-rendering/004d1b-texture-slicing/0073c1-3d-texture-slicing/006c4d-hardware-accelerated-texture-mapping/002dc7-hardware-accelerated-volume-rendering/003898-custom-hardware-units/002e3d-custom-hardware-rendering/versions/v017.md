# Custom Hardware Rendering
## Overview
Custom Hardware Rendering is a direct volume rendering technique implemented via dedicated, non-standard graphics hardware [S2, unofficial]. It addresses the historical need for real-time volume rendering systems when general-purpose CPUs and GPUs lacked sufficient computational throughput [S1]. Unlike its siblings, which leverage existing graphics pipelines (Geometry Units, Ray Casting cores) or specific FPGA architectures (ATLANTIS), Custom Hardware Rendering employs bespoke silicon designed specifically for volume data processing [S1]. It is distinguished by its high regularity and dedicated pipelines, achieving interactive frame rates for regular data sets, though it suffers from high development costs and limited memory scalability compared to modern GPUs [S1].

## How it works
Custom hardware systems are designed to process regular volumetric data through highly parallel, fixed-function pipelines [S1]. The implementation varies by specific architecture (e.g., Cube, Vizard, VolumePro, ICARUS), but generally follows these principles [S1, S3]:

**Inputs and Outputs:**
*   **Input:** Regular 3D volume data (e.g., $256^3$ grids) [S1].
*   **Output:** Final rendered pixel colors [S1, S3].

**Data Structures:**
*   **On-chip Buffers:** Used to store voxel data or intermediate sample results to minimize off-chip memory access [S1, S3].
*   **Rendering Pipelines:** Identical parallel processing units [S1].

**Steps:**
1.  **Data Traversal:** Voxel processors traverse data slice-by-slice in memory order [S1].
2.  **Sample Processing:** Sample processors traverse the on-chip buffers to perform illumination, filtering, and compositing [S1].
    *   *Note:* In hybrid-order systems like Cube, the shear-step is computed on-board, while the graphics board handles warping and rendering [S1].
3.  **Accumulation:** Weighted colors are accumulated along rays until the final color for a pixel is obtained [S3].
    *   For architectures like ICARUS, a Volume Rendering Unit (VRU) compresses the colors and densities of all sample points in a ray into a single pixel color [S3].

**Formulas:**
The classic volume rendering equation is used to compute the color $C(r)$ of a ray $r$ [S3]:

$$ C(r) = \sum_{i=1}^{N} T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i)) \cdot c_i $$

Where:
*   $T_i = \exp\left(\sum_{j=1}^{i-1} -\sigma_j \cdot \delta_j\right)$ is the transmittance at sample $i$ [S3].
*   $\delta_i = x_{i+1} - x_i$ is the distance between adjacent samples [S3].
*   $\sigma_i$ is the volume density [S3].
*   $c_i$ is the sample color after sigmoid activation [S3].

This can be rewritten for efficient hardware accumulation [S3]:

$$ C(r) = \sum_{i=1}^{N} (T_i - T_{i+1}) \cdot c_i $$

Where:
*   $T_{i+1} = T_i \cdot \exp(-\sigma_i \cdot \delta_i)$ [S3].

**Implementation Details (VRU Example):**
1.  Use registered $T_i$ in two calculations:
    a. Multiply $T_i$ with $\exp(-\sigma_i \cdot \delta_i)$ to get $T_{i+1}$ [S3].
    b. Subtract $T_{i+1}$ from $T_i$ to generate $T_i \cdot (1 - \exp(-\sigma_i \cdot \delta_i))$ [S3].
2.  Replace $T_i$ with $T_{i+1}$ for the next accumulation step [S3].
3.  Multiply the resulting coefficient with $c_i$ to get the weighted color [S3].
4.  Accumulate these values until the color of one pixel is obtained [S3].
    *   *Note:* A CORDIC module may be used to calculate the exponential term [S3].

**Parameters:**
*   **Performance:** Eight identical rendering pipelines can render a $256^3$ volume at 30 fps [S1].
*   **Memory Efficiency:** In ICARUS, outputting only the final pixel color reduces data exchange from 128 sample points (color + density) to 1 pixel color, reducing off-chip traffic to $\approx 0.586\%$ of the original requirement [S3].

**Edge Cases and Pitfalls:**
*   **Blurring:** Images may blur during zoom-in if the re-sampling of the warp matrix is not adaptive [S1].
*   **Perspective:** Early custom hardware (e.g., Cube, early VolumePro) did not support perspective rendering [S1].
*   **Cost:** Changing or extending custom hardware is tedious and costly [S1].
*   **Memory:** Limited on-chip memory restricts out-of-core solutions due to high bandwidth requirements [S1].

## Subtopics

### Volume Rendering Unit (VRU)
A dedicated hardware module (e.g., in the ICARUS architecture) designed to render final pixel colors by compressing the colors and densities of all sample points in a ray into a single pixel color [S3]. It significantly reduces off-chip memory access compared to CPU-based rendering [S3]. It uses CORDIC modules for exponential calculations and parallel adder trees for accumulation [S3].

## Operating characteristics
*   **Time Complexity:** Achieves real-time frame rates (e.g., 30 fps for $256^3$ volumes) due to highly regular computation and parallel pipelines [S1].
*   **Memory Complexity:** Limited by on-chip memory capacity; out-of-core solutions are generally not viable due to high bandwidth needs [S1].
*   **Strengths:** High performance for regular data; interactive rendering capabilities; reduced data transfer overhead (in VRU designs) [S1, S3].
*   **Limitations:** Changing or extending custom hardware is tedious and costly [S1]. Another disadvantage which they share with GPUs is the limited memory [S1]. Out-of-core solutions are in general not an alternative due to the high bandwidth needed [S1].
*   **When to use:** When real-time rendering of regular volumetric data is required and general-purpose hardware is insufficient [S1].
*   **When not to use:** For irregular data, or when flexibility and low development cost are priorities [S1].

## Background
The need for custom graphics hardware arose with the demand for real-time volume rendering systems when neither GPUs nor CPUs were fast enough to achieve interactive frame rates [S1]. Early systems such as Cube [KK99], Vizard [KS97], and VolumePro [PHK* 99] were developed primarily for rendering regular data [S1]. Cube was a hybrid-order algorithm based on Shear-Warp and served as the predecessor to VolumePro [S1]. VolumePro evolved to include separate sample and voxel processing pipelines, enhancing scalability, though perspective rendering remained challenging in early generations [S1]. More recent implementations, such as the VRU in ICARUS, apply custom hardware principles to neural radiance field (NeRF) rendering to optimize memory bandwidth [S3].

## Sources
[S1] Interactive Volume Rendering with Ray Tracing, https://doi.org/10.2312/egst.20061055, fetched 2026-10-24
[S2] Medical Volume Rendering Techniques, https://arxiv.org/pdf/1802.07710v1, fetched 2026-10-27 (unofficial)
[S3] ICARUS: A Specialized Architecture for Neural Radiance Fields Rendering, https://doi.org/10.48550/arxiv.2203.01414, fetched 2026-10-26
