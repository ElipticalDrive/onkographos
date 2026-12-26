# Average Intensity Projection

Also called: AVIP, Average Intensity, ray sum

## Overview
Average Intensity Projection (AIP) is a ray traversal scheme that computes the arithmetic mean of the sampled voxel intensities along a viewing ray, producing an X-ray-like projection image [S1, S2, S3, S7, unofficial]. Unlike Maximum Intensity Projection (MIP), which highlights high-attenuation structures like vessels or bones, AIP averages all encountered values, thereby reducing noise and improving contrast resolution for soft tissue and interstitial structures while obscuring high-contrast outliers [S9]. It serves as a complementary technique to MIP and Minimum Intensity Projection (MinIP) in medical CT post-processing [S9].

## How it works
### Inputs and Outputs
- **Input**: A 3D volume dataset $V$ with dimensions $W \times H \times D$ (width, height, depth) [S7, unofficial]. The data type is typically unsigned 8-bit integers (0–255) or floating-point attenuation values (e.g., Hounsfield units) [S9].
- **Output**: A 2D image $I$ with dimensions $W_{out} \times H_{out}$, where $W_{out} = W \times scale$ and $H_{out} = H \times scale$ [S7, unofficial]. The pixel values represent the average intensity along the corresponding ray [S3, S7, unofficial].

### Data Structures
1. **Volume Data**: A contiguous array of size $W \times H \times D$ [S7, unofficial]. In GPU implementations, this is often stored as a 3D texture (`GL_TEXTURE_3D`) with internal format `GL_RGBA` or `GL_RED`, using `GL_LINEAR` filtering for interpolation [S4, unofficial]. In CPU implementations, it is a raw byte array `vol.data` [S7, unofficial].
2. **Transfer Function (Optional)**: A 1D texture mapping scalar values to color/opacity, though pure AIP often maps the mean scalar directly to grayscale or a color map without opacity compositing [S4, S6, unofficial].
3. **Accumulator**: A floating-point variable `totalVoxelValue` initialized to 0.0 for each pixel [S7, unofficial].

### Parameters
- **Slab Thickness ($T$)**: The depth of the volume segment included in the projection [S9]. A default thickness is 1 pixel (~0.8 mm) [S9]. Increasing $T$ (e.g., to 4 mm) reduces noise and improves contrast resolution [S9].
- **Scale ($s$)**: A factor applied to output image dimensions [S7, unofficial].
- **Number of Steps ($N$)**: Fixed number of sampling steps along the ray [S4, unofficial]. Sources cite $N=256$ for GPU implementations [S4, unofficial] or integer steps up to volume depth for CPU implementations [S7, unofficial].
- **Rotation**: Euler angles ($\theta_x, \theta_y, \theta_z$) defining the viewing orientation [S7, unofficial].

### Algorithm Steps
1. **Initialize**: For each pixel $(x, y)$ in the output image, initialize `sum = 0.0` [S8, S7, unofficial].
2. **Ray Setup**: Map pixel coordinates to volume space [S7, unofficial].
   - $x_{orig} = x / scale$
   - $y_{orig} = y / scale$
   - Define ray origin $O = (x_{orig}, y_{orig}, 0)$ and direction $D = (0, 0, 1)$ for orthographic projection along the Z-axis [S7, unofficial].
   - Alternatively, for perspective/general viewing, compute direction from camera position to fragment position [S4, unofficial].
3. **Traversal**: Iterate along the ray through the volume depth [S7, unofficial].
   - For each step $i$ from 0 to $N-1$ (or depth $z$ from 0 to $D$):
     - Compute sample position $P = O + i \cdot \Delta z \cdot D$ [S7, unofficial].
     - Apply rotation: Translate $P$ to volume center, apply rotation matrix $R$, translate back [S7, unofficial].
     - Check bounds: If $P$ is within $[0, W) \times [0, H) \times [0, D)$, sample the volume [S7, unofficial].
     - Sample value $v = V(P)$ using trilinear interpolation or nearest neighbor [S3, S7, unofficial].
     - Accumulate: `sum += v` [S7, unofficial].
4. **Average**: Compute the mean intensity.
   - The final pixel value is the arithmetic mean of the sampled values: $I(x, y) = \frac{1}{N} \sum_{i=1}^{N} v_i$, where $N$ is the number of voxels sampled along the ray within the slab [S9]. In CPU implementations, $N$ is often fixed to the volume depth regardless of bounds [S7, unofficial].
5. **Mapping**: Map the resulting scalar value to the output color space (e.g., grayscale or color map) [S6, S7, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def average_intensity_projection(volume, width, height, depth, scale, rotation_matrix):
    """
    Renders an Average Intensity Projection of a 3D volume.
    
    Args:
        volume: 3D array of shape (depth, height, width).
        width, height, depth: Dimensions of the volume.
        scale: Scaling factor for output image size.
        rotation_matrix: 3x3 rotation matrix for volume orientation.
        
    Returns:
        image: 2D array of shape (out_height, out_width) with float values.
    """
    out_width = int(width * scale)
    out_height = int(height * scale)
    image = [[0.0 for _ in range(out_width)] for _ in range(out_height)]
    
    center_x = width / 2.0
    center_y = height / 2.0
    center_z = depth / 2.0
    
    r = rotation_matrix
    
    for pixel_y in range(out_height):
        for pixel_x in range(out_width):
            orig_x = pixel_x / scale
            orig_y = pixel_y / scale
            
            total_value = 0.0
            
            # Traverse along Z-axis (orthographic projection)
            for z in range(depth):
                sample_x = orig_x
                sample_y = orig_y
                sample_z = z
                
                # Translate to center
                tx = sample_x - center_x
                ty = sample_y - center_y
                tz = sample_z - center_z
                
                # Apply rotation
                rx = r[0][0]*tx + r[0][1]*ty + r[0][2]*tz
                ry = r[1][0]*tx + r[1][1]*ty + r[1][2]*tz
                rz = r[2][0]*tx + r[2][1]*ty + r[2][2]*tz
                
                # Translate back from center
                final_x = rx + center_x
                final_y = ry + center_y
                final_z = rz + center_z
                
                # Check bounds
                if 0 <= final_x < width and 0 <= final_y < height and 0 <= final_z < depth:
                    # Sample volume (nearest neighbor for simplicity)
                    voxel_val = volume[int(final_z)][int(final_y)][int(final_x)]
                    total_value += voxel_val
            
            # Compute average over the full volume depth as per [S7, unofficial]
            avg = total_value / depth
            image[pixel_y][pixel_x] = avg
                
    return image
```

### Edge Cases and Pitfalls
- **Division by Zero**: If a ray does not intersect the volume (e.g., outside the bounding box), `count` remains 0. The algorithm must guard against division by zero; some implementations initialize a counter to 1 and increment before sampling to ensure safe division [S4, unofficial].
- **Non-Isotropic Voxels**: Medical images often have different in-plane resolution and slice thickness [S3, unofficial].
- **Confused Appearance**: Because AIP projects all information, it can result in a "confused or unclear appearance" with low contrast for gradual variations, as high and low values are averaged out [S3, unofficial].
- **Vessel Conspicuity**: AIP reduces the visibility of high-attenuation structures (like contrast-filled vessels) compared to MIP, as the high values are averaged with surrounding lower-intensity tissue [S9].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: AIP is computationally inexpensive and suitable for real-time visualization on standard PC hardware [S5, unofficial].
- **Strengths**:
  - Reduces noise in reformatted images [S9].
  - Improves contrast resolution for soft tissue and interstitial structures [S9].
  - Simple to implement and fast to render [S7, unofficial].
- **Limitations**:
  - Poor conspicuity for high-attenuation structures (vessels, bones) compared to MIP [S9].
  - Central airways (low attenuation) are averaged out and may not be visible [S9].
  - Lacks depth cues and surface shading, resulting in a flat, X-ray-like appearance [S1, S3, unofficial].
- **When to Use**: CT post-processing for evaluating soft tissue, interstitial lung disease, or liver parenchyma where noise reduction is prioritized over vessel highlighting [S9].
- **When Not to Use**: Angiography or bone visualization, where MIP is preferred [S1, unofficial][S9].

## Background
AIP was developed as part of the PIXAR projection algorithm and additive reprojection techniques for stereotactic neurosurgery planning [S3, unofficial]. It is one of the generalized projection images introduced by Hohne et al., providing an X-ray equivalent by averaging voxel intensities along columns perpendicular to the image plane [S3, unofficial]. It is widely used in multidetector CT (MDCT) post-processing for abdominal and thoracic imaging [S9].

## Sources
[S1] Volume Rendering Volume Rendering. Lecture 21. Acknowledgements. These slides are collected from many sources. A particularly valuable source is the IEEE Visualization conference tutorials. Sources fr, https://www.slideserve.com/hayes-levine/volume-rendering-powerpoint-ppt-presentation, fetched 2026-10-25 (unofficial)
[S2] Direct Volume Rendering (DVR): Ray-casting | PPT - SlideShare, https://www.slideshare.net/slideshow/direct-volume-rendering-dvr-raycasting/265104120, fetched 2026-10-26 (unofficial)
[S3] Volumetric rendering of medical data : applications to stereotactic neurosurgery planning, https://doi.org/10.82308/10070, fetched 2026-10-26 (unofficial)
[S4] ShashwatC/Ray, https://github.com/ShashwatC/Ray, fetched 2026-10-26 (unofficial)
[S5] Real-Time Mono- and Multi-Volume Rendering of Large Medical Datasets on Standard PC Hardware, https://doi.org/10.2312/diss.20058170, fetched 2026-10-26 (unofficial)
[S6] viljanvr/VisualNifty, https://github.com/viljanvr/VisualNifty, fetched 2026-10-26 (unofficial)
[S7] indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, https://github.com/indira654/implementing-basic-X-Ray-and-MIP-volume-rendering-using-ray-casting, fetched 2026-10-26 (unofficial)
[S8] KaanAres10/Volume-Rendering, https://github.com/KaanAres10/Volume-Rendering, fetched 2026-10-26 (unofficial)
[S9] Introduction to the Language of Three-dimensional Imaging with Multidetector CT, https://doi.org/10.1148/rg.255055044, fetched 2026-10-26
[S10] Real-time colouring and filtering with graphics shaders, https://doi.org/10.1093/mnras/stx1676, fetched 2026-10-26
[S11] urielfederez/Volume-Data-Visualization, https://github.com/urielfederez/Volume-Data-Visualization, fetched 2026-10-27 (unofficial)
[S12] PDF CS 519: Scientific Visualization - University of Illinois Urbana-Champaign, https://courses.grainger.illinois.edu/cs519/fa2017/Lecture%2012%20-%20Volume%20Visualization.pdf, fetched 2026-10-27 (unofficial)
[S13] Medical Visualization & Volume Rendering, https://sbme-tutorials.github.io/2019/CG/notes/7-week7.html, fetched 2026-10-27 (unofficial)
[S14] 7.6. Volume Rendering — MPHY0026 documentation, https://mphy0026.readthedocs.io/en/latest/graphics/volume_rendering.html, fetched 2026-10-28
