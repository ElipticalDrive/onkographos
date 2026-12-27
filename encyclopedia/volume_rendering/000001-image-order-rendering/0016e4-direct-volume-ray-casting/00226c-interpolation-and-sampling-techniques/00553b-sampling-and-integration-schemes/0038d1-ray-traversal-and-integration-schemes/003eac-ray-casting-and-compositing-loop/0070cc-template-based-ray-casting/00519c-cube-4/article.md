# Cube-4

Also called: Cube-4 Architecture, Cube-4 volume rendering architecture, slice-parallel ray-casting

## Overview
Cube-4 is a parallel, scalable hardware architecture for real-time volume rendering that implements a slice-parallel ray-casting algorithm [S1][S3, S4, unofficial]. It solves the memory-processor bandwidth bottleneck by connecting each rendering pipeline directly to its dedicated voxel memory module using a skewed memory organization, allowing conflict-free parallel access to rows of voxels [S2, book][S4, unofficial]. Unlike previous Cube architectures that used complex global interconnects, Cube-4 relies only on local and fixed-bandwidth interconnections between neighboring pipelines, enabling easy scalability [S1][S2, book]. It differs from Shear Warp techniques by computing Phong illumination and surface normals on-the-fly for every sample without pre-computation or additional data storage [S1][S4, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D volumetric dataset of size $n \times n \times n$ voxels.
*   **Output:** A 2D image on the view-plane (framebuffer).

**Data Structures:**
*   **Voxel Memory:** $M$ memory modules. Each module stores a subset of the volume data.
*   **Rendering Pipelines:** $p$ processing elements (PEs). Each PE is connected to a dedicated memory module and communicates with up to three neighboring PEs [S3, unofficial].
*   **Plane Buffers:** FIFO buffers storing previously fetched slices to avoid repeated memory access [S1].
*   **Slice Buffers:** On-chip buffers storing voxels for gradient computation [S4, unofficial].

**Skewed Memory Organization:**
To enable conflict-free parallel access to a beam (a row of voxels parallel to one of the major axes), voxels are distributed across memory modules using a skewing function [S1][S4, unofficial].
Let the voxel coordinates be $(z, y, x)$ and the number of logical memory modules be $n$ (where $n$ is the dataset dimension). The voxel is mapped to logical memory module $k$ at index $i$ as follows [S1]:
$$ k = (x + y + z) \mod n $$
$$ i = y + z \cdot n $$
where $0 \le k, x, y, z \le n-1$.

For physical implementation with $p$ physical memory banks, a partitioning function $\phi$ maps logical memory $[k, i]$ to physical memory $[k_p, i_p]$ [S1]:
$$ k_p = k \mod p $$
$$ z_p = (n + \lfloor k/p \rfloor) \mod p $$
$$ i_p = i $$
This partitions the beams in the X-direction [S1].

**Algorithm Steps:**
The algorithm processes the volume in a breadth-first manner, traversing consecutive slices parallel to the base-plane (the face of the volume most perpendicular to the viewing direction) [S1][S3, unofficial].

1.  **Slice Selection:** Choose the viewing direction such that the slice normal subtends the smallest angle with the actual viewing direction [S3, unofficial].
2.  **Beam Processing:** Scan each slice a beam (row) at a time. Beams are divided into partial beams of size $p$ voxels, where $p$ is the number of pipelines [S3, unofficial].
3.  **Voxel Fetching:** Each pipeline fetches a voxel from its associated memory module every clock cycle. Due to the skewed memory organization, all $p$ voxels in a partial beam can be fetched concurrently without conflict [S3, S4, unofficial].
4.  **Tri-linear Interpolation (TriLin):**
    *   Compute sample values along rays using tri-linear interpolation [S1][S4, unofficial].
    *   Two consecutive slices are required for interpolation. The previously fetched slice is stored in a plane buffer (FIFO) to be retrieved without further memory access [S1].
    *   Due to parallel projection, samples in the same slice have the same interpolation weights. This allows sharing intermediate results, requiring only three multipliers and one row buffer for partially computed samples [S4, unofficial].
5.  **Gradient Estimation:**
    *   Compute the surface normal approximation (gray-level gradient) for each sample point [S1].
    *   The gradient is computed using samples from three slices of interpolated samples [S1].
    *   The two previously calculated slices of interpolated samples are stored in FIFO plane-buffers, delaying them by $n$ and $2n$ cycles, respectively [S1].
    *   Voxels are buffered on-chip in two slice buffers to compute per-sample gradients [S4, unofficial].
6.  **Shading (Shader):**
    *   Apply a lookup table (LUT) based transfer function to acquire sample color and opacity from the base sample value [S4, unofficial].
    *   Compute Phong illumination coefficients using the gradient. These coefficients are indexed by the gradient in a second LUT [S4, unofficial].
    *   Modulate the base sample color by the pre-computed Phong illumination coefficients [S4, unofficial].
7.  **Compositing (Compos):**
    *   Composite the shaded and classified sample values along the ray into pixel values [S1].
    *   Accumulate contributions along all rays. This uses accumulating compositors instead of a binary compositing tree [S2, book].
    *   After shading and classification, each slice is composited onto the intermediate results of the previous slices [S1].
8.  **Storage and Warping:**
    *   Store the composited results in 2D memory, yielding an image aligned with the base-plane [S4, unofficial].
    *   After rendering the entire volume, the base-plane contains a distorted image.
    *   Warp and project the base-plane image onto the view-plane (framebuffer) via a Warp unit [S1][S4, unofficial].

**Large Dataset Handling:**
If the dataset has more voxels per row than there are pipelines ($n > p$), the row is broken into equal-sized segments of size $p$. These row segments are processed sequentially before starting the next full row [S4, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# Cube-4 Slice-Parallel Ray Casting
# Inputs: volume[n][n][n], num_pipelines p, num_memory_modules M
# Outputs: framebuffer image

# 1. Initialize Plane Buffers (FIFOs) for previous slices
slice_buffer_0 = FIFO()
slice_buffer_1 = FIFO()
slice_buffer_2 = FIFO()

# 2. Determine viewing direction and base-plane
view_direction = choose_direction_smallest_angle(volume)
base_plane = get_face_perpendicular_to_view(volume, view_direction)

# 3. Iterate through slices parallel to base-plane
for slice_idx in range(n):
    # 3a. Fetch current slice from memory
    # Skewed memory access ensures conflict-free parallel fetch
    current_slice = fetch_skewed_slice(slice_idx, volume, M)
    
    # 3b. Store current slice in buffer for next steps
    # Shift buffers: buffer_2 <- buffer_1, buffer_1 <- buffer_0, buffer_0 <- current
    # This delays slices by n and 2n cycles for gradient computation
    slice_buffer_2.push(slice_buffer_1.pop())
    slice_buffer_1.push(slice_buffer_0.pop())
    slice_buffer_0.push(current_slice)
    
    # 3c. Process beams (rows) in the slice
    # Divide beam into partial beams of size p if n > p
    num_segments = ceil(n / p)
    for seg_idx in range(num_segments):
        start_voxel = seg_idx * p
        end_voxel = min((seg_idx + 1) * p, n)
        
        # 3d. Parallel Processing per Pipeline
        for pipeline_id in range(p):
            voxel_idx = start_voxel + pipeline_id
            
            # Fetch voxel from dedicated memory module
            # Memory module m = (x + y + z) mod M
            voxel = fetch_voxel(voxel_idx, slice_idx, pipeline_id, M)
            
            # 3e. Tri-linear Interpolation
            # Use current slice and slice_buffer_0 (previous slice)
            # Weights are shared across samples in the same slice
            sample_value = tri_linear_interpolate(voxel, slice_buffer_0, pipeline_id)
            
            # 3f. Gradient Estimation
            # Use sample_value from current, slice_buffer_0, and slice_buffer_1
            # Delays ensure correct spatial alignment for central differences
            gradient = compute_gradient(sample_value, slice_buffer_0, slice_buffer_1, pipeline_id)
            
            # 3g. Shading
            # Transfer function
            base_color, opacity = apply_transfer_function(sample_value)
            # Phong illumination
            phong_coeff = lookup_phong_lut(gradient)
            shaded_color = base_color * phong_coeff
            
            # 3h. Compositing
            # Accumulate along ray using accumulating compositor
            pixel_value = accumulate_composite(shaded_color, opacity, pipeline_id)
            
            # 3i. Store result
            store_to_2d_memory(pipeline_id, pixel_value)

# 4. Warp base-plane to framebuffer
framebuffer = warp_image(get_base_plane_image(), view_direction)
```

## Subtopics

### [EM-Cube Architecture](22564-em-cube-architecture.md)
EM-Cube is a VLSI architecture for low-cost, high-quality volume rendering at full video frame rates, derived from the Cube-4 architecture. It computes sample points and gradients on-the-fly to project 3-dimensional volume data onto 2-dimensional images with realistic lighting and shading. The method addresses three major implementation challenges: exploiting SDRAM bandwidth, keeping pin-count between adjacent ASICs tractable, and reducing on-chip storage for intermediate results. It meets the bandwidth and pin-count challenges by using block-skewed memory, and meets the on-chip storage challenge by subdividing the volume in a technique called sectioning.

## Operating characteristics
*   **Time Complexity:** A Cube-4 system with $p$ pipelines processes a beam in $N/p$ cycles, a slice in $N^2/p$ cycles, and a volume in $N^3/p$ cycles, where $N$ is the size of a cubic dataset in any dimension [S3, unofficial].
*   **Memory Complexity:** The architecture requires $n$ logical memory modules for an $n^3$ dataset, with each module storing $n^2$ words [S1]. Physical partitioning maps these to $p$ banks [S1].
*   **Performance:** Cube-4 is estimated to achieve real-time performance (30 frames per second) for a $512^3$ dataset with 128 pipelines running at 30 MHz [S1]. It supports resolutions up to $1024^3$ 16-bit voxels with true real-time performance [S2, book].
*   **Scalability:** Performance grows proportionally with the increasing number of pipelines, ultimately limited only by memory speeds [S1]. The use of local and fixed bandwidth interconnections allows for easy scalability [S1][S2, book].
*   **Strengths:**
    *   No pre-computation required [S4, unofficial].
    *   Maintains only one copy of the dataset [S4, unofficial].
    *   Computes Phong illumination for every sample [S4, unofficial].
    *   Reads each voxel only once per frame [S4, unofficial].
    *   High-quality 3D interpolation and surface normal estimation without additional data storage [S1].
*   **Limitations:**
    *   Requires specialized hardware (VLSI/ASIC) for real-time performance [S2, book][S3, unofficial].
    *   Limited by memory speeds [S1].
    *   Handling datasets larger than the number of pipelines requires sequential processing of row segments [S4, unofficial].

## Background
Cube-4 was developed at SUNY Stony Brook [S3, S4, unofficial]. It is the most recent approach in the Cube series of volume rendering architectures, distinguished by its use of only local and fixed bandwidth interconnections, whereas previous projects used more complex interconnects [S1]. The architecture was implemented and simulated on the Teramac custom computing machine at Hewlett-Packard Research Laboratories [S1]. EM-Cube, developed at Mitsubishi Electric Research Lab, was the first attempt to design a commercial version of the Cube-4 architecture, leading to the VolumePro500 ASIC released by Mitsubishi Electric in 1999 [S2, book][S3, unofficial].

## Sources
[S1] Cube-4 Implementations on the Teramac Custom Computing Machine, https://doi.org/10.2312/eggh/eggh96/133-143, fetched 2026-10-26
[S2] PDF Volume Visualization and Volume Graphics, https://www3.cs.stonybrook.edu/~mueller/teaching/cse332/volvisChapter.pdf, fetched 2026-10-28 (book)
[S3] EM-Cube: An Architecture for Low-Cost Real-Time Volume Rendering The Harvard community has made this article openly available..., https://vcg.seas.harvard.edu/publications/19970101-em-cube-an-architecture-for-low-cost-real-time-volume-rendering/paper, fetched 2026-10-29 (unofficial)
[S4] Real-Time Volume Rendering, https://cfcs.pku.edu.cn/baoquan/docs/20180622110335231616.pdf, fetched 2026-10-30 (unofficial)
