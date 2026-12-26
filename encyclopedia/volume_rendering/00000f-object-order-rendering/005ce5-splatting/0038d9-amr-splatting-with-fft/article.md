# AMR Splatting with FFT

Also called: Data projection on a Cartesian grid, splatting technique

## Overview
AMR Splatting with FFT is a volume rendering technique for Adaptive Mesh Refinement (AMR) data that converts cells into size-weighted points, projects them to a 2D plane, and convolves them with a Gaussian kernel using the Fast Fourier Transform (FFT) to produce a summation plot [S1, unofficial][S2, unofficial]. It produces images close to Maximum Intensity Projection (MIP) maps with adaptive Gaussian blur [S1, unofficial][S2, unofficial]. It is primarily used for semi-interactive exploration of large AMR datasets where speed is prioritized over exact ray-traced precision [S1, unofficial][S2, unofficial].

## How it works
The method operates by decomposing the AMR hierarchy into leaf nodes relevant to the current view, converting them into 2D splats, and accumulating their contributions via frequency-domain convolution [S1, unofficial][S2, unofficial].

### Inputs and Outputs
*   **Inputs:**
    *   AMR dataset (hierarchical grid structure) [S1, unofficial][S2, unofficial].
    *   Camera parameters (view direction, projection plane definition) [S1, unofficial].
    *   Scalar physical values associated with each cell [S1, unofficial].
*   **Outputs:**
    *   A 2D image (summation plot) representing the volume projection [S1, unofficial].

### Data Structures
*   **AMR Cell:** Defined by its center position, scalar physical value, and size (resolution level) [S1, unofficial][S2, unofficial].
*   **Projection Map:** A 2D Cartesian grid (image buffer) initialized to zero, where contributions from all levels are accumulated [S1, unofficial].
*   **Gaussian Kernel:** A 2D Gaussian function used for smoothing [S1, unofficial].
*   **Bit Packing:** Not given in the sources [S1, unofficial][S2, unofficial].

### Steps
1.  **Leaf Node Identification:** Determine the maximum resolution level involved in the camera-defined image [S1, unofficial]. Only cells ranked at this maximum level of resolution are considered as leaves [S1, unofficial]. This ensures that reading every cell of the dataset is never required, optimizing performance [S1, unofficial].
2.  **Point Conversion:** Convert each AMR leaf cell into a point with additional size information [S1, unofficial][S2, unofficial]. The size of the point is determined by the AMR cell size [S1, unofficial][S2, unofficial].
3.  **Projection:** Project the center points of the AMR cells onto the 2D projection plane [S1, unofficial].
4.  **Histogram Computation:** For every pixel of the image, compute a 2D histogram weighted with the scalar physical value observed from the projected points [S1, unofficial].
5.  **Gaussian Convolution via FFT:** Transform the projected points into 2D disks by convolving with a 2D Gaussian kernel [S1, unofficial]. This is performed using the Fast Fourier Transform (FFT), as multiplication in Fourier space corresponds to a convolution product in spatial space [S1, unofficial]. The implementation described uses Numpy's FFT module on the CPU [S1, unofficial].
6.  **Accumulation:** Add all maps obtained for every AMR level to produce the final image [S1, unofficial].

### Formulas
The core operation is a 2D convolution in the frequency domain:
$$ I_{\text{level}}(x,y) = \mathcal{F}^{-1} \left\{ \mathcal{F}\{H(x,y)\} \cdot \mathcal{F}\{K(x,y)\} \right\} $$
where $H(x,y)$ is the 2D histogram of projected cell values, $K(x,y)$ is the 2D Gaussian kernel, $\mathcal{F}$ denotes the 2D FFT, and $\mathcal{F}^{-1}$ denotes the inverse 2D FFT [S1, unofficial]. The final image is the sum over all levels: $I_{\text{final}} = \sum_{\text{level}} I_{\text{level}}$ [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def amr_splatting_fft(cells_by_level, image_shape):
    """
    Render AMR data using splatting with FFT convolution.
    
    Args:
        cells_by_level: Dict mapping level index to list of cell dicts.
                        Each cell dict has keys: 'center' (3D tuple), 'value' (float), 'size' (float).
        image_shape: Tuple (height, width) of the output image.
        
    Returns:
        numpy.ndarray: 2D image buffer.
    """
    final_image = np.zeros(image_shape, dtype=np.float32)
    
    # [S1, unofficial]: A different map is computed for every AMR level involved.
    for level, level_cells in cells_by_level.items():
        histogram = np.zeros(image_shape, dtype=np.float32)
        
        for cell in level_cells:
            # [G] Orthographic projection along the view Z-axis onto the XY image plane.
            u, v = cell['center'][0], cell['center'][1]
            
            # [S1, unofficial]: Projected points are placed on the 2D histogram weighted by scalar value.
            if 0 <= u < image_shape[1] and 0 <= v < image_shape[0]:
                histogram[int(v), int(u)] += cell['value']
                
        # [S1, unofficial]: Transform projected points into 2D disks by doing a convolution product with a 2D Gaussian kernel.
        # [S1, unofficial]: This step is done using the Fast Fourier Transform (FFT).
        # [S1, unofficial]: Splat disk size is adjusted with the corresponding volume element size.
        max_size = max(cell['size'] for cell in level_cells)
        kernel_radius = int(max_size)
        kernel_size = 2 * kernel_radius + 1
        y, x = np.ogrid[-kernel_radius:kernel_radius+1, -kernel_radius:kernel_radius+1]
        kernel = np.exp(-(x*x + y*y) / (2.0 * (kernel_radius/2.0)**2))
        kernel /= kernel.sum()
        
        fft_histogram = np.fft.fft2(histogram)
        fft_kernel = np.fft.fft2(kernel, s=histogram.shape)
        level_result = np.real(np.fft.ifft2(fft_histogram * fft_kernel))
        
        # [S1, unofficial]: Finally all maps obtained for every level are added.
        final_image += level_result
        
    return final_image
```

### Parameters
*   **Gaussian Kernel Width:** Must be large enough to cover the splatted disk size [S2, unofficial]. If points are not large enough to fill the image, the underlying grid structure may become visible [S2, unofficial].
*   **FFT Grid Size:** Not given in the sources [S1, unofficial][S2, unofficial].
*   **Typical Values:** Not given in the sources [S1, unofficial][S2, unofficial].

### Edge Cases and Pitfalls
*   **Grid Alignment Artifacts:** Grid alignment may appear on resulting images due to the discrete nature of the projection and FFT [S1, unofficial].
    *   *Mitigation:* Increase splatted disk/point sizes or add a random shift to point positions [S1, unofficial]. Note that these solutions lead to lower image quality [S1, unofficial].
*   **Memory and Compute Cost:** Projecting data to a Cartesian grid incurs high memory cost and computing time, limiting its use for very high-resolution octrees [S2, unofficial].
*   **Resolution Mismatch:** If the splat size is too small relative to the pixel grid, aliasing or grid visibility occurs [S2, unofficial].

## Subtopics

### Hierarchical and Multi-Resolution Splatting
Handles AMR data by processing different resolution levels separately [S1, unofficial]. Not given in the sources what sets it apart from its siblings or when to choose it. [5618-hierarchical-and-multi-resolution-splatting.md]

### Splat Sorting and Composition
Determines the order in which splats are composited to handle transparency correctly [G]. Not given in the sources what sets it apart from its siblings or when to choose it. [8126-splat-sorting-and-composition.md]

### Significant Voxel Extraction
Identifies which voxels or cells contribute significantly to the final image, allowing for culling of empty or low-value cells [G]. Not given in the sources what sets it apart from its siblings or when to choose it. [9025-significant-voxel-extraction.md]

## Operating characteristics
*   **Time Complexity:** Dominated by the FFT operation, which is $O(N \log N)$ where $N$ is the number of pixels in the image, plus the cost of projecting $M$ cells ($O(M)$) [G]. This is generally faster than ray casting for dense views but slower than simple rasterization for very sparse data [G].
*   **Memory Complexity:** Requires storage for the 2D image buffer and the FFT workspace, proportional to the image resolution [G]. High-resolution octrees can lead to high memory costs due to the Cartesian grid projection [S2, unofficial].
*   **Performance:** Produces semi-interactive visualization speeds [S1, unofficial]. Implementation on CPU using Numpy's FFT module is described [S1, unofficial]. Parallel projection and FFT processes can speed up the process [S2, unofficial].
*   **Strengths:** Easy processing of complex AMR structures; produces images close to ray-traced MIP maps; semi-interactive speed [S1, unofficial].
*   **Limitations:** High memory and compute cost for high-resolution octrees; grid alignment artifacts; lower image quality if mitigations (random shift, larger splats) are used [S1, unofficial][S2, unofficial].
*   **When to Use:** Quick exploration of large AMR datasets; generating MIP-like visualizations [S1, unofficial][S2, unofficial].
*   **When Not to Use:** When exact ray-traced transparency is required; when memory is severely constrained; when high-resolution static images are needed without artifacts [S2, unofficial].

## Background
The technique is described in the context of the PYMSES project for visualizing AMR simulations, particularly from the RAMSES code [S1, unofficial][S2, unofficial]. It builds on the splatting technique described by Westover (1990) [S1, unofficial]. The use of FFT for convolution is attributed to Thomas Jansen (2004) [S1, unofficial]. The implementation was developed by Chapon (2011) as part of a Ph.D. thesis at Universite Paris 7 [S1, unofficial][S2, unofficial]. It is used in the `amrviewer` GUI of PYMSES for semi-interactive exploration of astrophysical data [S2, unofficial].

## Sources
[S1] Volume Rendering of AMR Simulations, https://doi.org/10.48550/arxiv.1210.8014, fetched 2026-10-26 (unofficial)
[S2] PDF Visualization of Octree Adaptive Mesh Refinement (AMR) in Astrophysical ..., https://www.aspbooks.org/publications/461/837.pdf, fetched 2026-10-30 (unofficial)
