# Area-Averaged Resampling

Also called: Area Weighted Average, Box Filter Downsampling, Box Filter Resampling, Downsampling via Bilinear Averaging, GPU Box Downsampling, downSampleImageGPU

## Overview
Area-Averaged Resampling reduces the resolution of a 2D image or volume slice by computing the average value of input pixels that overlap with the region mapped to a single output pixel, weighted by the area of intersection [S1, unofficial]. Unlike nearest-neighbor downsampling, which introduces aliasing, or simple block averaging, which assumes integer scaling factors, this method correctly handles arbitrary scaling ratios by integrating over the continuous overlap between the source and destination grids [S1, unofficial]. It serves as a foundational resampling step for building multiresolution pyramids in volume rendering [S2, unofficial].

## How it works
**Inputs and Outputs:**
- Input: A source image array `src` of dimensions $W_{src} \times H_{src}$ with pixel values $I(x,y)$ (e.g., RGBA or density) [S1, unofficial].
- Output: A destination image array `dest` of dimensions $W_{dst} \times H_{dst}$ with pixel values $O(u,v)$ [S1, unofficial].
- Parameter: `downSampleTimes` (integer $k$), where the downsampling factor is $2^k$ [S3, unofficial]. Alternatively, arbitrary ratios $ratio_x = W_{src}/W_{dst}$ and $ratio_y = H_{src}/H_{dst}$ [S1, unofficial].

**Data Structures:**
- Source and Destination Images: 2D arrays or textures [S1, unofficial]. In GPU implementations, accessed via `imageLoad`/`imageStore` or direct device array indexing [S1, unofficial][S3, unofficial].
- Accumulators: Variables for color/density components and a sample counter, initialized to zero [S3, unofficial].

**Algorithm Steps:**

1. **Calculate Scaling Ratio:**
   Compute the ratio vector $\vec{r} = (W_{src}/W_{dst}, H_{src}/H_{dst})$ [S1, unofficial].

2. **Map Output Pixel to Input Region:**
   For each output pixel at integer coordinates $(u, v)$ where $0 \le u < W_{dst}$ and $0 \le v < H_{dst}$:
   - Determine the bounding box in the source coordinate system:
     $$ inputRegionMin = (u \cdot r_x, v \cdot r_y) $$
     $$ inputRegionMax = ((u + 1) \cdot r_x, (v + 1) \cdot r_y) $$
   - Calculate the total area of this region:
     $$ totalArea = (inputRegionMax.x - inputRegionMin.x) \times (inputRegionMax.y - inputRegionMin.y) $$
     [S1, unofficial].

3. **Iterate Over Intersecting Source Pixels:**
   Identify the range of source pixel indices $(x, y)$ that intersect the `inputRegion`:
   $$ x \in [\lfloor inputRegionMin.x \rfloor, \lceil inputRegionMax.x \rceil) $$
   $$ y \in [\lfloor inputRegionMin.y \rfloor, \lceil inputRegionMax.y \rceil) $$
   [S1, unofficial].

4. **Compute Overlap Area:**
   For each source pixel $(x, y)$, its spatial extent is $[x, x+1] \times [y, y+1]$. Calculate the intersection with `inputRegion`:
   $$ overlapMin = \max((x, y), inputRegionMin) $$
   $$ overlapMax = \min((x + 1, y + 1), inputRegionMax) $$
   $$ overlapSize = \max(overlapMax - overlapMin, 0.0) $$
   $$ overlapArea = overlapSize.x \times overlapSize.y $$
   [S1, unofficial].

5. **Accumulate Weighted Sum:**
   Initialize `areaWeightedSum` to 0. For each intersecting pixel:
   $$ areaWeightedSum += I(x, y) \times overlapArea $$
   [S1, unofficial].

   *Alternative GPU Block Implementation (Power-of-Two):*
   If using a fixed power-of-two factor $2^k$ (where $k = \text{downSampleTimes}$) [S3, unofficial]:
   - Compute global thread index, check bounds, and calculate destination coordinates `pixelRow` and `pixelCol` [S3, unofficial].
   - Initialize accumulators: `sum_density`, `sum_red`, `sum_green`, `sum_blue`, `count` = 0 [S3, unofficial].
   - Loop over the neighborhood: `row` from $-k$ to $k$ and `col` from $-k$ to $k$ (Note: Source code uses these bounds; standard box downsampling typically iterates $0$ to $2^k-1$) [S3, unofficial].
   - Calculate source coordinates: `srcRow = pixelRow * 2^k + row`, `srcCol = pixelCol * 2^k + col` [S3, unofficial].
   - Check bounds: if `srcRow` or `srcCol` is out of $[0, W_{src}) \times [0, H_{src})$, skip [S3, unofficial].
   - Increment `count` and add pixel value to respective accumulators [S3, unofficial].
   - Final value: `sum / count` [S3, unofficial].

6. **Normalize and Store:**
   $$ O(u, v) = \frac{areaWeightedSum}{totalArea} $$
   Store $O(u, v)$ in the destination image at $(u, v)$ [S1, unofficial].
   *Note:* In the GPU block implementation, divide by `count` instead of `totalArea` because the neighborhood is discrete and boundary pixels are skipped [S3, unofficial].

**Pseudocode (General Area-Weighted):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def area_averaged_resample(src_image, src_width, src_height, dst_width, dst_height):
    dst_image = [[0.0 for _ in range(dst_width)] for _ in range(dst_height)]
    
    ratio_x = src_width / dst_width
    ratio_y = src_height / dst_height
    
    for v in range(dst_height):
        for u in range(dst_width):
            # 1. Map output pixel to input region
            min_x = u * ratio_x
            max_x = (u + 1) * ratio_x
            min_y = v * ratio_y
            max_y = (v + 1) * ratio_y
            
            total_area = (max_x - min_x) * (max_y - min_y)
            if total_area == 0:
                continue
                
            weighted_sum = 0.0
            
            # 2. Iterate over intersecting source pixels
            x_start = int(min_x) if min_x == int(min_x) else int(min_x)
            x_end = int(max_x) if max_x == int(max_x) else int(max_x) + 1
            y_start = int(min_y) if min_y == int(min_y) else int(min_y)
            y_end = int(max_y) if max_y == int(max_y) else int(max_y) + 1
            
            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    # 3. Compute overlap area
                    overlap_min_x = max(x, min_x)
                    overlap_max_x = min(x + 1, max_x)
                    overlap_size_x = max(overlap_max_x - overlap_min_x, 0.0)
                    
                    overlap_min_y = max(y, min_y)
                    overlap_max_y = min(y + 1, max_y)
                    overlap_size_y = max(overlap_max_y - overlap_min_y, 0.0)
                    
                    overlap_area = overlap_size_x * overlap_size_y
                    
                    if overlap_area > 0:
                        # 4. Accumulate
                        pixel_val = src_image[y][x]
                        weighted_sum += pixel_val * overlap_area
            
            # 5. Normalize
            dst_image[v][u] = weighted_sum / total_area
            
    return dst_image
```

**Pseudocode (GPU Power-of-Two Variant from [S3, unofficial]):**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def gpu_box_downsample_thread(src_image, src_width, src_height, dst_width, dst_height, down_sample_times, pixel_row, pixel_col):
    # 1. Bounds check (simulated for single thread)
    if pixel_row >= dst_height or pixel_col >= dst_width:
        return None
    
    # 2. Initialize accumulators
    sum_density = 0.0
    sum_red = 0.0
    sum_green = 0.0
    sum_blue = 0.0
    count = 0
    
    factor = 2 ** down_sample_times
    
    # 3. Loop over neighborhood (matches source notes exactly)
    for row in range(-down_sample_times, down_sample_times + 1):
        src_row = pixel_row * factor + row
        for col in range(-down_sample_times, down_sample_times + 1):
            src_col = pixel_col * factor + col
            
            if src_row < 0 or src_row >= src_height or src_col < 0 or src_col >= src_width:
                continue
                
            count += 1
            
            # Accumulate color/density
            pixel = src_image[src_row][src_col]
            sum_density += pixel
            # sum_red += pixel.r
            # sum_green += pixel.g
            # sum_blue += pixel.b
            
    # 4. Write result
    if count > 0:
        return sum_density / count
    else:
        return 0.0
```

**Parameters:**
- `downSampleTimes`: Integer exponent $k$ for power-of-two downsampling. Factor $= 2^k$ [S3, unofficial].
- `ratio`: Float ratio of source to destination dimensions for arbitrary resampling [S1, unofficial].

**Edge Cases and Pitfalls:**
- **Boundary Pixels:** Source pixels outside the image bounds must be skipped. In the area-weighted method, they simply do not contribute to the overlap sum. In the discrete GPU method, they are excluded from the `count`, requiring division by a variable `count` rather than a constant block size to prevent edge artifacts [S1, unofficial][S3, unofficial].
- **Precision:** Accumulators should use floating-point types to prevent overflow when summing many pixels, though the reference implementation uses integers [S3, unofficial].
- **Degenerate Input:** If `totalArea` is 0 (e.g., 0x0 output), skip processing [S1, unofficial].

## Subtopics

### Naïve Downsampling of Density and Albedo
A simple downsampling scheme where density and albedo are averaged independently. Kraus and Bürger [2008] demonstrated that this approach yields poor results for rendering anisotropic media because it fails to preserve the correlation between extinction and scattering properties [S4].

### 2D Box Downsampling
A simple 4-tap box downsample filter used in specific contexts (e.g., metaballs). It samples 4 pixels at offsets `+/- 0.75 * TexelSize` and `+/- 0.75 * TexelSize * (1,-1)` and averages them. This is a specific discrete approximation rather than the general area-averaged integral [S5, unofficial].

## Operating characteristics
- **Time Complexity:** $O(W_{dst} \cdot H_{dst} \cdot N_{overlap})$, where $N_{overlap}$ is the number of source pixels intersecting the mapped region [G]. For power-of-two downsampling, $N_{overlap}$ is constant ($2^k \times 2^k$ or similar depending on implementation) [S3, unofficial]. For arbitrary ratios, $N_{overlap}$ is small (typically 4-9 pixels) [G].
- **Memory Complexity:** $O(W_{dst} \cdot H_{dst})$ for the output buffer [G].
- **Performance:** The GPU implementation is highly parallelizable, with one thread per output pixel [S3, unofficial]. It avoids texture filtering overhead by explicitly computing overlaps or using fixed neighborhoods [G].
- **Strengths:** Handles arbitrary aspect ratios and non-integer scaling factors correctly via area weighting [S1, unofficial].
- **Limitations:** Computationally more expensive than nearest-neighbor or simple block averaging for large downsampling factors if not optimized (e.g., using integral images) [G].

## Background
Area-averaged resampling is a standard technique in image processing and volume rendering for creating mipmaps or downsampling textures [G]. In the context of voxel ray traversal and volume rendering, it is used to reduce the resolution of density fields or albedo maps for lower levels of detail in multiresolution pyramids [S1, unofficial][S2, unofficial]. The specific GPU implementation using `downSampleTimes` and explicit neighborhood loops is documented in unofficial repositories for plenoxels [S3, unofficial].

## Sources
[S1] GitHub - DeadlockCode/voxel_ray_traversal, https://github.com/DeadlockCode/voxel_ray_traversal, fetched 2026-10-25 (unofficial)
[S2] VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, https://github.com/VitorFigueiredoResearch/AstroSplat-Browser-native-volumetric-visualization-for-astrophysical-vector-fields, fetched 2026-10-26 (unofficial)
[S3] nortonBryan/Clear-plenoxels, https://github.com/nortonBryan/Clear-plenoxels, fetched 2026-10-27 (unofficial)
[S4] Downsampling scattering parameters for rendering anisotropic media, https://doi.org/10.1145/2980179.2980228, fetched 2026-10-28
[S5] dario-zubovic/metaballs, https://github.com/dario-zubovic/metaballs, fetched 2026-10-26 (unofficial)
