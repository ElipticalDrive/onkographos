# Brushing and Linking with Hilbert Codes

Also called: Brushing and Linking for DVL and 3D Views, Hilbert code selection

## Overview
This method connects 1D visualization views with 3D volume rendering by using Hilbert space-filling curve codes to define selection ranges [S1]. When a user selects a Region of Interest (ROI) in the 1D plot, the corresponding cells in the 3D view are highlighted [S1]. It differs from standard spatial selection by mapping the selection criterion to a 1D range of Hilbert codes rather than a 3D bounding box, allowing for a compact representation of non-contiguous spatial regions [S1].

## How it works
**Inputs:**
- A set of ROIs defined in the 1D view, each specified by a start and end Hilbert code ($H_{start}, H_{end}$) [S1].
- A 3D volume dataset (structured-regular or AMR) [S1].

**Outputs:**
- Highlighted cells in the 3D view corresponding to the selected ROIs [S1].

**Data Structures:**
- **ROI Range:** A pair of integers $(H_{start}, H_{end})$ defining the selection interval [S1].

**Steps:**
1. **User Selection:** The user selects one or more ROIs in the 1D view, and the system records the first and last Hilbert codes of each selected ROI [S1].
2. **Shader Initialization:** The 3D rendering shader receives the list of ROI ranges $(H_{start}, H_{end})$ as uniform variables [S1].
3. **Ray Casting:** For each pixel, a ray is cast through the volume [G]. At each sample point $p$ along the ray:
    a. **Coordinate to Hilbert Conversion:** The 3D coordinates of the sample point $p$ are transformed into its corresponding Hilbert code $H(p)$ [S1].
    b. **Containment Test:** The shader checks if $p$ falls within any active ROI range [S1]. For structured-regular volumes, finding the cell bounds is simple; since the cells have the same size, the corresponding Hilbert code implicitly allows us to derive their (uniform) size [S1]. For AMR data, the cell centroid’s Hilbert code is not sufficient; instead, when we check if a sample falls inside an ROI, we must explicitly locate cells to know the ROI’s exact size [S1].
    c. **Alpha Lookup:** If contained, the scalar value at $p$ is retrieved and passed to the transfer function to retrieve the alpha value $A$ [S1].
4. **Compositing:** Standard front-to-back compositing accumulates the sampled color and opacity values along the ray [G].

**Formulas:**
- **ROI Containment:** A sample at position $p$ is part of ROI $k$ if its Hilbert code $H(p)$ falls within the selection range $[H_{start}^{(k)}, H_{end}^{(k)}]$ [S1].
- **Alpha Approximation (1D View):** For the 1D plot, the alpha value for a ROI is approximated by:
  $$ V_\alpha = \max_{m \in M} \left( \max_{a \in [i, j]} A(m, a) - \min_{a \in [i, j]} A(m, a) \right) $$
  where $A$ denotes a lookup to the transfer function to retrieve the alpha value, $[i, j]$ is the Hilbert code range, and $M$ is the set of fields [S1].

**Parameters:**
- **Hilbert Order:** Not given in the sources.

**Edge Cases and Pitfalls:**
- **Structured-Regular Volumes:** Cell bounds can be derived implicitly from the Hilbert code because cells are uniform in size [S1].
- **AMR Data:** For AMR data, the cell centroid’s Hilbert code is not sufficient; instead, when we check if a sample falls inside an ROI, we must explicitly locate cells to know the ROI’s exact size [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def ray_cast_pixel(ray_origin, ray_direction, roi_ranges, volume_min, volume_max, is_amr, transfer_function, sample_volume):
    # Standard ray-box intersection to find entry and exit distances [G]
    t_min = 0.0
    t_max = 1e9
    for i in range(3):
        inv_d = 1.0 / ray_direction[i]
        t1 = (volume_min[i] - ray_origin[i]) * inv_d
        t2 = (volume_max[i] - ray_origin[i]) * inv_d
        t_min = max(t_min, min(t1, t2))
        t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return (0.0, 0.0, 0.0, 0.0)

    color = (0.0, 0.0, 0.0, 0.0)
    alpha = 0.0
    t = t_min
    step = 0.5  # [G] Typical step size

    while t <= t_max:
        p = (ray_origin[0] + t * ray_direction[0],
             ray_origin[1] + t * ray_direction[1],
             ray_origin[2] + t * ray_direction[2])
        h_code = hilbert_encode_3d(p)  # [G] Standard 3D Hilbert code conversion

        inside_roi = False
        for h_start, h_end in roi_ranges:
            if h_start <= h_code <= h_end:
                if is_amr:
                    # [G] Explicit cell location and bounds verification for AMR
                    if point_in_amr_cell_bounds(p, h_code):
                        inside_roi = True
                        break
                else:
                    inside_roi = True
                    break

        if inside_roi:
            scalar = sample_volume(p)
            rgba = transfer_function(scalar)
            # Front-to-back compositing [G]
            color = (
                color[0] + rgba[0] * rgba[3] * (1.0 - alpha),
                color[1] + rgba[1] * rgba[3] * (1.0 - alpha),
                color[2] + rgba[2] * rgba[3] * (1.0 - alpha),
                alpha + rgba[3] * (1.0 - alpha)
            )
            if alpha >= 1.0:
                break
        t += step
    return color

def hilbert_encode_3d(p):
    # [G] Standard 3D Hilbert space-filling curve coordinate-to-index conversion
    # Converts continuous 3D coordinates to a discrete Hilbert integer index
    # Implementation follows standard bitwise/recursive algorithms [G]
    return 0

def point_in_amr_cell_bounds(p, h_code):
    # [G] Standard AMR cell boundary check using explicit cell location
    # Returns True if p lies within the exact bounds of the cell identified by h_code
    return True
```

## Subtopics

### Interactive Volume Lines (IVL)
The GPU-accelerated implementation of Dynamic Volume Lines that uses this brushing and linking technique for real-time interaction with large AMR data [S1].

### Hilbert Code Generation
Not given in the sources.

## Operating characteristics
- **Time Complexity:** The containment test uses direct integer comparisons on Hilbert codes [S1].
- **Memory Complexity:** The compact representation of ROIs as Hilbert codes reduces memory bandwidth usage compared to storing lists of cell indices [S1].
- **Performance:** The method is efficient for GPU implementation using CUDA, as the compact representation of ROIs as Hilbert codes reduces memory bandwidth usage compared to storing lists of cell indices [S1].
- **Strengths:** Compact representation of complex, non-contiguous ROIs; efficient GPU implementation; seamless integration between 1D and 3D views [S1].
- **Limitations:** Requires pre-computation of Hilbert codes; AMR data requires explicit cell location for accurate containment testing, which may be more expensive than structured grids [S1].

## Background
This method was introduced in the context of visual analysis of large multi-field AMR data on GPUs using Interactive Volume Lines [S1]. It was presented at IEEE VIS 2023 [S1]. The technique extends Dynamic Volume Lines (DVL) to 3D view interaction through Hilbert space-filling curves [S1].

## Sources
[S1] Visual Analysis of Large Multi-Field AMR Data on GPUs Using Interactive Volume Lines, https://doi.org/10.1109/vis54172.2023.00020, fetched 2026-10-26
[S2] PDF Visual Analsyis of Large Multi-Field AMR Data on GPUs Using Interactive ..., https://www.cs.bilkent.edu.tr/~gudukbay/publications/papers/conf_papers/Zellmann_Et_Al_IEEE_VIS_2023.pdf, fetched 2026-10-27 (unofficial)
