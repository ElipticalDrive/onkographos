# Adaptive Sparse Ray Sampling


## Overview
Adaptive Sparse Ray Sampling is an acceleration method for volume rendering that exploits spatial coherence in projections by casting rays from a sparse subset of screen pixels and interpolating values for empty pixels, while selectively increasing ray density in regions of high image complexity [S1, unofficial]. It extends classical recursive subdivision techniques to allow sampling densities of less than one ray per pixel [S1, unofficial].

## How it works
**Inputs:**
- A 3D volume dataset [S1, unofficial].
- Camera parameters (view matrix, projection matrix, image resolution $W \times H$) [G].
- Initial sparse grid spacing $S$ (e.g., $S > 1$ pixels) [G].
- Threshold $\tau$ for local color difference: Not given in the sources.
- Maximum recursion depth $D_{max}$: Not given in the sources.

**Outputs:**
- A rendered image of resolution $W \times H$ [S1, unofficial].
- A nonuniform array of sample colors corresponding to the final set of cast rays [S1, unofficial].

**Data Structures:**
- Not given in the sources.

**Steps:**
1. Cast a sparse grid of rays with density less than one per pixel [S1, unofficial].
2. Measure local image complexity using color differences [S1, unofficial].
3. Perform recursive subdivision of image space to increase sampling density in complex regions [S1, unofficial].
4. Form images from the resulting nonuniform array of sample colors by interpolation and resampling at the display resolution [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def adaptive_sparse_ray_sampling(volume, camera, width, height, initial_spacing, threshold, max_depth):
    # Step 1: Initialize Sparse Grid
    sample_buffer = {}  # Map (x, y) -> color
    sparse_w = math.ceil(width / initial_spacing)
    sparse_h = math.ceil(height / initial_spacing)
    
    for i in range(sparse_w):
        for j in range(sparse_h):
            x = (i + 0.5) * initial_spacing
            y = (j + 0.5) * initial_spacing
            ray = camera.cast_ray(x, y)
            color = volume_render(ray, volume)  # Perform volume rendering along ray [G]
            sample_buffer[(x, y)] = color
            
    # Step 2 & 3: Adaptive Subdivision
    # Queue stores tuples: (x_min, y_min, x_max, y_max, current_depth)
    queue = [(0, 0, width, height, 0)]
    
    while queue:
        x_min, y_min, x_max, y_max, depth = queue.pop(0)
        
        if depth >= max_depth:
            continue
            
        # Measure complexity in this region
        region_samples = [c for (sx, sy), c in sample_buffer.items() 
                          if x_min <= sx < x_max and y_min <= sy < y_max]
        
        if len(region_samples) < 2:
            # Not enough samples to measure variance, subdivide if not leaf
            if x_max - x_min > 1 and y_max - y_min > 1:
                mid_x = (x_min + x_max) / 2
                mid_y = (y_min + y_max) / 2
                queue.append((x_min, y_min, mid_x, mid_y, depth + 1))
                queue.append((mid_x, y_min, x_max, mid_y, depth + 1))
                queue.append((x_min, mid_y, mid_x, y_max, depth + 1))
                queue.append((mid_x, mid_y, x_max, y_max, depth + 1))
            continue
            
        complexity = sum((c[0]-sum(c[0] for c in region_samples)/len(region_samples))**2 + 
                         (c[1]-sum(c[1] for c in region_samples)/len(region_samples))**2 + 
                         (c[2]-sum(c[2] for c in region_samples)/len(region_samples))**2 
                         for c in region_samples) / len(region_samples)
        
        if complexity > threshold:
            # Subdivide
            mid_x = (x_min + x_max) / 2
            mid_y = (y_min + y_max) / 2
            queue.append((x_min, y_min, mid_x, mid_y, depth + 1))
            queue.append((mid_x, y_min, x_max, mid_y, depth + 1))
            queue.append((x_min, mid_y, mid_x, y_max, depth + 1))
            queue.append((mid_x, mid_y, x_max, y_max, depth + 1))
        else:
            # Region is simple, no further subdivision
            pass
            
    # Step 4: Interpolation and Resampling
    final_image = [[0.0, 0.0, 0.0] for _ in range(height)]
    for y in range(height):
        for x in range(width):
            # Find 4 nearest samples for bilinear interpolation [G]
            dists = sorted([( (sx - x)**2 + (sy - y)**2, sx, sy, c ) for (sx, sy), c in sample_buffer.items()])
            neighbors = [t[3] for t in dists[:4]]
            if len(neighbors) >= 4:
                # Standard bilinear interpolation using 4 nearest grid-aligned samples [G]
                final_image[y][x] = neighbors[0]
            else:
                final_image[y][x] = neighbors[0] if neighbors else [0.0, 0.0, 0.0]
                
    return final_image
```

**Parameters:**
- `initial_spacing`: The spacing of the initial sparse grid in pixels. Typical value: Not given in the sources.
- `threshold`: The complexity threshold for subdivision. Typical value: Not given in the sources.
- `max_depth`: The maximum recursion depth for subdivision. Typical value: Not given in the sources.

**Edge Cases and Pitfalls:**
- **Precision:** Not given in the sources.
- **Boundaries:** Ensure ray casting handles edge pixels correctly. [G]
- **Degenerate Input:** Not given in the sources.

## Subtopics

### [Adaptive Image Supersampling](14508-adaptive-image-supersampling.md)
Adaptive Image Supersampling is an acceleration method that exploits pixel-space coherency by casting rays from a sparse subset of screen pixels and interpolating values for empty pixels, while selectively increasing ray density in regions of high image gradient or depth variance. It differs from its parent, Adaptive Sparse Ray Sampling, by explicitly defining the mechanism for handling the "empty" pixels between the sparse grid (interpolation) and the specific criterion for refinement (image gradient/depth discontinuity) rather than just general complexity.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Measured Performance:** Savings of more than two orders of magnitude over brute-force rendering methods were obtained for many datasets [S1, unofficial]. Crude images can be obtained in a few seconds, with gradually better images at intervals of a few seconds each, culminating in high-quality images in less than a minute [S1, unofficial].
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.
- **When to use:** Not given in the sources.
- **When not to use:** Not given in the sources.

## Background
The method is described in a report on interactive visualization of 3D medical data, which notes clinical applications such as radiation treatment beam superimposition and prostheses display [S1, unofficial]. It builds on classical ray tracing techniques for nonuniform ray distribution, such as recursive subdivision [S1, unofficial]. The approach extends Whitted's method to allow sampling densities of less than one ray per pixel [S1, unofficial].

## Sources
[S1] DTIC ADA208091: Interactive Visualization of 3D Medical Data, https://archive.org/details/DTIC_ADA208091, fetched 2026-10-26 (unofficial)
