# Sectioning

## Overview
Sectioning is a hardware-oriented technique for reducing on-chip buffer memory requirements in real-time ray-casting volume rendering by partitioning the volume dataset into smaller sub-regions (sections) processed sequentially [S1, unofficial][S2, unofficial]. It solves the problem of limited on-chip FIFO capacity for intermediate compositing values by off-loading these values to external memory between sections [S1, unofficial][S2, unofficial]. Unlike [Chunk-based spatial partitioning](3862-chunk-based-spatial-partitioning.md) which distributes work across multiple processors, Sectioning partitions data for sequential processing on a single pipeline to fit within a fixed silicon area [S1, unofficial][S2, unofficial]. It introduces a space-time trade-off: reduced memory footprint at the cost of increased memory bandwidth due to re-reading voxel data and interim pixel values [S2, unofficial].

## How it works
**Inputs:**
*   Volume dataset of size $N \times N \times N$ (or $N \times M \times S$) [S1, unofficial][S2, unofficial].
*   Number of sections $L$ (typically $L=8$ for hardware implementations) [S2, unofficial].
*   Section width $W_{sec}$ (e.g., 32 voxels in the x-direction) [S1, unofficial].

**Outputs:**
*   Final composited image frame [S2, unofficial].

**Data Structures:**
*   **Section Memory:** External memory (e.g., SDRAM) acting as a large FIFO [S1, unofficial]. It stores intermediate compositing values (transmittance and color) that would normally be passed between pipeline stages or across the x-direction [S1, unofficial].
*   **On-chip Slice Buffers:** Reduced in size by a factor of $1/L$ compared to a non-sectioned design [S2, unofficial].
*   **Off-chip Pixel Memory:** Stores "interim" pixel values (partial compositing results) for rays exiting a section face [S2, unofficial].

**Numbered Steps:**
1.  **Partitioning:** Divide the volume into $L$ horizontal sections along the x-direction (or y/z in generalized 3D sectioning) [S1, unofficial][S2, unofficial]. Each section has width $W_{sec}$ [S1, unofficial].
2.  **Initialization:** Initialize the on-chip compositing buffer with initial transmittance and color values [G].
3.  **Section Processing Loop (for $i = 1$ to $L$):**
    a.  **Voxel Loading:** Read voxels for the current section in slice-by-slice order [S1, unofficial]. Within each slice, read in beam-by-beam order, where beams span only the width of the section ($W_{sec}$) [S1, unofficial].
    b.  **Boundary Data Re-reading:** If $i > 1$, re-read the bottom two rows of the previous voxel plane from the previous section to support interpolation and gradient estimation (central differences) [S1, unofficial][S2, unofficial].
    c.  **Ray Casting/Compositing:** Process the section front-to-back using the rendering algorithm (e.g., EM-Cube) [S2, unofficial].
    d.  **Intermediate Value Handling:**
        i.  Values needed for rendering near the right boundary of the section are written to **Section Memory** [S1, unofficial].
        ii. Rays exiting the section face produce "interim" pixel values [S2, unofficial]. These are written to **Off-chip Pixel Memory** [S2, unofficial].
    e.  **Section Memory Synchronization:** At the start of the next section ($i+1$), values are read from **Section Memory** in the same order they were written and passed to the left-hand pipeline via multiplexers [S1, unofficial]. This ensures the pipeline sees the same values as if they had been generated continuously [S1, unofficial].
    f.  **Interim Pixel Restoration:** Before processing the next section, read interim pixels from **Off-chip Pixel Memory** into the on-chip compositing buffer to continue compositing rays that traverse multiple sections [S2, unofficial].
4.  **Finalization:** After the last section, the remaining values in the compositing buffer constitute the final pixel colors [S2, unofficial].

**Formulas:**
*   **Slice Buffer Size Reduction:** The on-chip slice buffer size is reduced by a factor of $1/L$ [S2, unofficial].
*   **Voxel Bandwidth Overhead:** The overhead due to re-reading the two bottom rows for $L$ sections is:
    $$ \text{Overhead} = \frac{2(L-1)N^2}{N^3} = \frac{2(L-1)}{N} $$
    This represents the fraction of total voxel bandwidth consumed by re-reading [S2, unofficial].
*   **Interim Pixel Read Volume:** Up to $N^2$ interim pixels may need to be read per section (worst case for rays parallel to voxel rows) [S2, unofficial].

**Parameters:**
*   $L$: Number of sections. Typical value $L=8$ for hardware designs [S2, unofficial].
*   $W_{sec}$: Section width. In VolumePro, $W_{sec} = 32$ voxels [S1, unofficial].
*   $N$: Volume dimension.

**Pitfalls:**
*   **Bandwidth Saturation:** Re-reading voxels and interim pixels increases memory bandwidth demand [S2, unofficial]. For $L=8$, the SDRAM clock and rendering pipelines must run ~5% faster (e.g., 132 MHz) or the frame rate drops by 5% (e.g., to 28 fps) [S2, unofficial].
*   **Interpolation Errors:** Failure to re-read the bottom two rows of the previous section causes errors in gradient estimation and interpolation at section boundaries [S1, unofficial][S2, unofficial].
*   **Miniblock Tiling:** For blocks with $b > 2$, tiling with miniblocks is required to eliminate excess overhead in re-reading the two voxel planes [S2, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def sectioning_render(volume, L, N, W_sec):
    # volume: 3D array indexed as volume[z][y][x]
    # L: number of sections
    # N: volume dimension
    # W_sec: section width in voxels
    
    # Initialize compositing buffer with identity transmittance and zero color [G]
    onchip_compositing_buffer = [[(1.0, (0.0, 0.0, 0.0)) for _ in range(N)] for _ in range(N)]
    section_memory = []  # FIFO for pipeline values between sections
    offchip_pixel_memory = [[None for _ in range(N)] for _ in range(N)]
    
    for section_idx in range(L):
        start_x = section_idx * W_sec
        end_x = min(start_x + W_sec, N)
        
        # Boundary Data Re-reading for interpolation/gradient estimation
        prev_plane_rows = None
        if section_idx > 0:
            prev_end_x = start_x
            # Re-read bottom two rows of previous section's voxel plane
            prev_plane_rows = [volume[z][y][prev_end_x - 2] for z in range(N) for y in range(N)]
            
        # Section Memory Synchronization: restore pipeline state for this section
        if section_idx > 0:
            onchip_compositing_buffer = section_memory[:]
            section_memory = []
            
        # Process voxels: slice-by-slice (z), beam-by-beam (y), then x within section
        for z in range(N):
            for y in range(N):
                current_t, current_c = onchip_compositing_buffer[z][y]
                
                for x in range(start_x, end_x):
                    # Fetch voxel and neighbors for interpolation [G]
                    v = volume[z][y][x]
                    v_xm = volume[z][y][x-1] if x > start_x else (prev_plane_rows[z*N + y] if section_idx > 0 else v)
                    v_xp = volume[z][y][x+1] if x < end_x - 1 else v
                    v_zm = volume[z-1][y][x] if z > 0 else v
                    v_zp = volume[z+1][y][x] if z < N-1 else v
                    
                    # Standard front-to-back compositing step [G]
                    alpha = min(1.0, max(0.0, (v - v_xm) / (v_xp - v_xm + 1e-6)))
                    color_sample = (v, v, v)
                    
                    current_t *= (1.0 - alpha)
                    current_c = tuple(current_c[i] + color_sample[i] * current_t for i in range(3))
                    
                    # Write to Section Memory at right boundary for next section's pipeline
                    if x == end_x - 1:
                        section_memory.append((current_t, current_c))
                        
                    # Write interim pixel if ray exits section face
                    if x == end_x - 1:
                        offchip_pixel_memory[z][y] = (current_t, current_c)
                        
                onchip_compositing_buffer[z][y] = (current_t, current_c)
                
        # Interim Pixel Restoration for next section
        if section_idx < L - 1:
            for z in range(N):
                for y in range(N):
                    if offchip_pixel_memory[z][y] is not None:
                        onchip_compositing_buffer[z][y] = offchip_pixel_memory[z][y]
                        offchip_pixel_memory[z][y] = None
                        
    return onchip_compositing_buffer
```

## Subtopics

### 3D Sectioning
Extends sectioning to three dimensions to handle volumes larger than the nominal hardware design (e.g., $> 256^3$) [S2, unofficial]. It virtualizes voxel and pixel memories by paging them to the host memory system and requires overlapping sections by two voxel planes [S2, unofficial].

### Miniblock Tiling
A technique used in conjunction with sectioning for blocks with $b > 2$ to eliminate excess overhead in re-reading the two voxel planes [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The rendering time increases slightly due to the overhead of re-reading voxels and interim pixels [S2, unofficial]. For $L=8$, the frame rate may drop by ~5% compared to a non-sectioned design [S2, unofficial].
*   **Memory Complexity:** On-chip slice buffer memory is reduced by a factor of $1/L$ [S2, unofficial]. External memory (SDRAM) is used for Section Memory and interim pixel storage [S1, unofficial][S2, unofficial].
*   **Bandwidth:** Voxel bandwidth overhead is $2(L-1)/N$ [S2, unofficial]. For $L=8$ and $N=256$, this is $\approx 5.8\%$ [S2, unofficial].
*   **Strengths:** Significantly reduces on-chip memory requirements, enabling real-time rendering on hardware with limited silicon area [S1, unofficial][S2, unofficial]. No visual artifacts are introduced at section boundaries [S1, unofficial].
*   **Limitations:** Increased memory bandwidth demand requires faster SDRAM or lower frame rates [S2, unofficial].
*   **When to use:** When on-chip memory is the bottleneck in a single-chip or single-pipeline ray-casting architecture [S1, unofficial][S2, unofficial].
*   **When not to use:** When the volume fits within on-chip memory [S2, unofficial].

## Background
Sectioning was introduced in the context of the EM-Cube architecture and the VolumePro real-time ray-casting system [S1, unofficial][S2, unofficial]. It was developed to address the limitation of on-chip buffer area in ASIC-based volume renderers, where the cost of adding more chips was prohibitive [S2, unofficial]. The technique was first described in the EM-Cube paper (1997) and later implemented in the VolumePro PCI card (1999) [S1, unofficial][S2, unofficial]. It is a space-time trade-off, prioritizing silicon area reduction over minimal memory bandwidth usage [S2, unofficial].

## Sources
[S1] The VolumePro Real-Time Ray-Casting System, https://www.merl.com/publications/docs/TR99-19.pdf, fetched 2026-10-26 (unofficial)
[S2] EM-Cube: An Architecture for Low-Cost Real-Time Volume Rendering, https://vcg.seas.harvard.edu/publications/19970101-em-cube-an-architecture-for-low-cost-real-time-volume-rendering/paper, fetched 2026-10-29 (unofficial)
