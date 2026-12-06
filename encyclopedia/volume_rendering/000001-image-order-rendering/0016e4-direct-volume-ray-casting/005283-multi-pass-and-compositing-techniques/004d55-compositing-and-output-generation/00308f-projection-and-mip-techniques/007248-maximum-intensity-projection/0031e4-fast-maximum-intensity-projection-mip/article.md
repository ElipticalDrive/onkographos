# Fast Maximum Intensity Projection (MIP)

Also called: Accelerated MIP, MIP via shear-warp

## Overview
Fast Maximum Intensity Projection (MIP) is a method to accelerate the computation of Maximum Intensity Projections by decomposing the density domain into intervals and using shear-warp projection optimized for finding the maximum density along rays [S1, unofficial]. It solves the performance bottleneck of classical brute-force MIP, which resamples the volume at evenly spaced points along every ray, by avoiding unnecessary resampling of voxels that cannot contain the global maximum [S1, unofficial]. Unlike its sibling [MIP with Offset Lookup](6637-mip-with-offset-lookup.md) which relies on spatial offsets, this method uses interval decomposition and shear-warp to skip irrelevant data, and differs from [Priority Queue MIP with Min/Max Grids](10338-priority-queue-mip-with-min-max-grids.md) by using binary density codes rather than hierarchical min-max structures [S1, unofficial].

## How it works
The method accelerates MIP by combining density interval decomposition with shear-warp factorization. It determines the interval containing the maximum density for each ray and resamples only voxels within that interval.

**Inputs and Outputs:**
- Input: 3D volume data $V$ with density values, viewing direction (initially parallel to the z-axis, generalized to arbitrary directions), and density domain bounds.
- Output: 2D projection image where each pixel contains the maximum density value found along the corresponding ray.

**Data Structures:**
- **Binary Density Codes:** For each voxel (or cell in the bilinear extension), a binary code is assigned representing its density relative to the decomposed intervals. In the basic method, this identifies which interval the voxel belongs to. In the bilinear extension, two codes are assigned: one for the maximum density and one for the minimum density of the corner voxels [S1, unofficial].
- **Mask Array:** An integer array mask stores these binary codes. During shear transformation, bits of two-bit long segments in the array must be set to the same value to avoid cutting of binary codes [S1, unofficial].

**Steps:**

1.  **Decompose Density Domain:** Divide the range of possible density values in the volume into a finite number of intervals [S1, unofficial].
2.  **Determine Maximum Interval:** For each ray, determine which interval contains the maximum density value among all voxels intersected by the ray [S1, unofficial].
3.  **Resample Selectively:** Resample the volume only at voxel locations where the densities reside in the determined interval [S1, unofficial].
    -   Use nearest neighbor resampling for faster rendering with slight quality reduction, or trilinear interpolation for higher accuracy [S1, unofficial].
    -   For higher accuracy, determine exact entry and exit points for each cell intersected by the ray and find the local maximum in the bounded segment [S1, unofficial].
    -   If the volume is treated as a continuous 3D function with trilinear interpolation, the density along the ray segment is a third-degree polynomial. Calculate the local maximum analytically or heuristically [S1, unofficial].
    -   Optimize by only calculating local maxima for cells where the maximum corner density of the cell is greater than the current ray density [S1, unofficial].
4.  **Shear-Warp Projection:**
    -   Apply binary shear transformation to align the volume slices with the image plane [S1, unofficial].
    -   Generate the intermediate image in sheared space.
    -   Produce the final image using standard shear-warp unprojection [S1, unofficial].
    -   For arbitrary viewing directions, use a Bresenham-like symmetric 3D DDA line drawing algorithm to compute discrete translations of the slices [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fast_mip(volume, view_direction, num_intervals):
    """
    Compute Fast MIP using shear-warp and density interval decomposition.
    volume: 3D array of density values.
    view_direction: Vector (dx, dy, dz). Assumed z-axis aligned for basic implementation.
    num_intervals: Number of density intervals.
    """
    # 1. Decompose density domain
    density_min = min(volume.flatten())
    density_max = max(volume.flatten())
    interval_width = (density_max - density_min) / num_intervals
    
    # 2. Preprocess: Assign binary codes to voxels
    # In basic implementation, code indicates interval index
    # In bilinear extension, code indicates min/max bounds
    binary_codes = assign_binary_codes(volume, num_intervals)
    
    # 3. Shear transformation
    # Apply binary shear to align slices with view direction
    # Ensure bits of two-bit segments in mask are set to same value
    sheared_volume = apply_shear(binary_codes, view_direction)
    
    # 4. Warp and Project
    # For each pixel in output image
    output_image = zeros(output_width, output_height)
    
    for y in range(output_height):
        for x in range(output_width):
            # Determine ray in sheared space
            ray = get_ray(x, y, view_direction)
            
            # Determine interval containing max density
            # This requires traversing the sheared volume or using precomputed bounds
            max_interval = find_max_interval(ray, sheared_volume, num_intervals)
            
            # Resample only voxels in the determined interval
            current_max = -infinity
            
            for voxel in voxels_intersected_by_ray(ray, sheared_volume):
                if voxel.density_interval == max_interval:
                    # Resample voxel
                    density = resample(voxel, method='nearest_neighbor') # or trilinear
                    
                    # Optimization: only compute local max if corner density > current max
                    if voxel.max_corner_density > current_max:
                        # If trilinear, solve for local max of cubic polynomial
                        if method == 'trilinear':
                            local_max = find_local_max_cubic(voxel, ray_segment)
                            current_max = max(current_max, local_max)
                        else:
                            current_max = max(current_max, density)
            
            output_image[x, y] = current_max
            
    return output_image

def assign_binary_codes(volume, num_intervals):
    """Assign binary codes based on density intervals."""
    codes = zeros_like(volume, dtype=int)
    density_min = min(volume.flatten())
    interval_width = (max(volume.flatten()) - density_min) / num_intervals
    
    for i in range(volume.shape[0]):
        for j in range(volume.shape[1]):
            for k in range(volume.shape[2]):
                val = volume[i, j, k]
                interval_idx = int((val - density_min) / interval_width)
                codes[i, j, k] = interval_idx
    return codes

def apply_shear(codes, view_direction):
    """Apply binary shear transformation."""
    # Implementation details depend on specific shear-warp factorization
    # Ensure bits of two-bit segments in integer array mask are set to same value
    # to avoid cutting of binary codes
    sheared = zeros_like(codes)
    # ... perform shear ...
    return sheared

def find_local_max_cubic(voxel, ray_segment):
    """Find local maximum of cubic polynomial along ray segment."""
    # Analytical or heuristic solution for cubic polynomial
    # Return local max if within segment, else return endpoint max
    pass
```

**Parameters:**
-   `num_intervals`: Number of density intervals. Not given in the sources.
-   `resampling_method`: 'nearest_neighbor' or 'trilinear'. Default is nearest neighbor for speed [S1, unofficial].
-   `binary_code_bits`: Number of bits per code. 2-bit codes are standard; 4-bit codes provide more exact information but slow down shear [S1, unofficial].

**Edge Cases and Pitfalls:**
-   Algorithms investigating local maximum locations inside a cell are time-demanding and not suitable for interactive applications [S1, unofficial].
-   During binary shear transformation, bits of two-bit long segments in the integer array mask must be set to the same value to avoid cutting of binary codes [S1, unofficial].
-   The basic algorithm approximates rays by 3D discrete lines, so it does not generate exact maximum intensity projections [S1, unofficial].

## Subtopics

### [High-Quality MIP with Cell-Based Ray Casting](24089-high-quality-mip-with-cell-based-ray-casting.md)
This method generates high-quality Maximum Intensity Projections (MIP) by treating volume data as a grid of cells with trilinear interpolation, rather than discrete voxels. It solves the performance bottleneck of software-based high-quality MIP by preprocessing to eliminate non-contributing cells and resorting cells by maximum value, achieving a speedup of 1-2 orders of magnitude over comparable voxel-based approaches. Unlike [Fast Maximum Intensity Projection (MIP)](6635-fast-maximum-intensity-projection-mip.md) which uses shear-warp projection, this method uses direct ray casting to allow arbitrary image sizes and oversampling while maintaining high visual fidelity through interpolation.

### Bilinear Interpolation Extension for Shear-Warp MIP
An extension to improve accuracy by using bilinear interpolation, assigning binary density codes to rectangular cells on planes perpendicular to the viewing direction's principal component rather than voxels [S1, unofficial]. Two codes are assigned to each cell: one for the maximum density and one for the minimum density of the four corner voxels. The lower bound of the global maximum is determined as the highest minimum density. Resampling is performed only for cells where the encoded maximum density is not smaller than the lower bound or the current maximum [S1, unofficial]. Using four-bit density codes makes the shear operation slower but allows more exact information, resulting in fewer samples taken in the projection step [S1, unofficial]. It can be used as a fast MIP previewer by displaying highest density indices directly, yielding an image with 16 gray levels [S1, unofficial].

### Shear-warp Projection for MIP
Generalization of the MIP technique to arbitrary viewing directions using binary shear transformation and discrete translations of slices [S1, unofficial]. A Bresenham-like symmetric 3D DDA line drawing algorithm is used to compute discrete translations of the slices [S1, unofficial]. During binary shear transformation, bits of two-bit long segments in the integer array mask must be set to the same value to avoid cutting of binary codes [S1, unofficial]. The intermediate image is generated in sheared space, and the final image is produced using standard shear-warp unprojection [S1, unofficial].

## Operating characteristics
-   **Time Complexity:** Significantly faster than classical brute-force MIP by avoiding unnecessary resampling. The speedup depends on the number of intervals and the distribution of densities. Not given in the sources.
-   **Memory Complexity:** Requires storage for binary density codes and mask arrays. Not given in the sources.
-   **Measured Performance:** Implemented in C++ and tested on an SGI Indy workstation. Table 4.5 in [S1, unofficial] summarizes average shearing, MIP, and LMIP rendering times, but specific numbers are not provided in the notes.
-   **Strengths:** Fast rendering for medical data visualization; avoids computationally expensive trilinear interpolation for every sample; suitable for interactive applications if local maximum calculations are avoided.
-   **Limitations:** Approximates rays by 3D discrete lines, leading to less exact projections; algorithms for local maximum calculation inside cells are too time-demanding for interactive use; shear operation slows down with higher bit codes.
-   **When to Use:** When fast MIP is needed for medical CT/MRI data and interactive performance is required.
-   **When Not to Use:** When exact maximum intensity projection is required, or when high visual fidelity with trilinear interpolation is critical for every sample.

## Background
Maximum Intensity Projection (MIP) is a useful technique for analysis of medical data, particularly for visualizing location, shape, and topology of blood vessels, and is part of almost every commercial medical-imaging system [S1, unofficial]. Classical MIP uses brute force resampling, which is computationally expensive. Lacroute’s shear-warp factorization algorithm was proposed for fast alpha-blending evaluation but cannot be used for MIP without modification [S1, unofficial]. The Fast MIP method presented in [S1, unofficial] uses the shear-warp projection approach but with completely different preprocessing optimized for maximum intensity projection. It was implemented in C++ and tested on an SGI Indy workstation [S1, unofficial].

## Sources
[S1] Interactive Volume-Rendering Techniques for Medical Data Visualization, https://doi.org/10.2312/diss.20018138, fetched 2026-10-26 (unofficial)
