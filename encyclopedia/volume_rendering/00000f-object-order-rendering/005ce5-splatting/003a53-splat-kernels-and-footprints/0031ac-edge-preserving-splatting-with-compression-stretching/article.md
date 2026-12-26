# Edge-Preserving Splatting with Compression/Stretching

Also called: C1 Continuous Splatting, Edge-Enhanced Splatting

## Overview
Edge-Preserving Splatting with Compression/Stretching is a volume rendering technique that sharpens discontinuities in low-resolution or undersampled data by applying non-linear transformations to the standard splatting kernel footprint [S1]. Unlike conventional splatting which produces smooth, blurred curves, this method ensures C1 continuity (continuous first derivative) across splat boundaries while producing much sharper decreasing regions and distinct edges [S1]. It sets itself apart from siblings like [EWA Splatting](1069-ewa-splatting.md) by explicitly modeling edge direction and strength to drive view-dependent footprint selection, rather than relying solely on spatial covariance or fixed kernel shapes [S1].

## How it works

### Inputs and Outputs
**Inputs:**
*   Volume dataset $V$ [S1].
*   Contour value (threshold) $T$ used for edge detection [S1].
*   Viewing direction vector $\mathbf{v}$ [S1].
*   Precomputed texture memory containing splat footprints for various edge positions and strengths [S1].

**Outputs:**
*   Rendered image with enhanced edge sharpness [S1].

### Data Structures
The method requires storing specific geometric attributes per voxel or splat to facilitate view-dependent processing [S1]:
1.  **Edge Direction:** A normalized vector $\mathbf{d}$ representing the gradient direction at the edge [S1].
2.  **Edge Position/Distance:** A scalar value representing the distance from the voxel center to the iso-surface contour [S1].
3.  **Edge Strength:** Derived from the projected edge length onto the viewing plane [S1].
4.  **Splat Classification:** Each splat is classified as either a **Primary** or **Secondary** kernel based on whether its data value is larger or lower than the edge threshold $T$ [S1]. This classification determines which side of the kernel the compression/stretching function is applied to [S1].

### Precomputation and Table Generation
To enable interactive rendering, the method precomputes splat footprints for a range of edge positions and strengths [S1].
1.  **Gradient Estimation:** Compute gradients using central differences [S1].
2.  **Edge Position Estimation:** Estimate the distance to the contour using trilinear interpolation of the voxel values and the gradient [S1]. The distance $d$ is calculated as:
    $$ d = \frac{|V(x) - T|}{\|\nabla V(x)\|} $$
    where $V(x)$ is the voxel value, $T$ is the threshold, and $\nabla V(x)$ is the gradient [S1].
3.  **Footprint Table:** Generate a table of 2D footprint functions corresponding to different combinations of edge position and strength [S1]. These footprints are loaded into texture memory [S1].

### Rendering Steps

1.  **Edge Detection and Attribute Extraction:**
    For each voxel, determine if it lies near an edge (within a certain distance of the threshold $T$) [S1]. If so, estimate the gradient using central differences and the edge position using trilinear interpolation [S1]. Store the normalized edge direction separately from the edge distance or position [S1].

2.  **View-Dependent Projection:**
    Project the 3D edge direction $\mathbf{d}$ onto the 2D viewing plane perpendicular to the viewing direction $\mathbf{v}$ [S1].
    *   If $\mathbf{d}$ is parallel to $\mathbf{v}$, the edge is imperceptible; treat as a standard splat [S1].
    *   If $\mathbf{d}$ is perpendicular to $\mathbf{v}$, use the standard 2D edge reconstruction logic [S1].
    *   Otherwise, use the projected length to select the appropriate edge strength for footprint lookup [S1].

3.  **Footprint Selection:**
    Based on the projected edge position and strength, select the corresponding precomputed footprint from the texture memory [S1]. The method uses four different footprints for the four consecutive voxels involved in the reconstruction along the direction most perpendicular to the edge [S1].

4.  **Kernel Application (Compression/Stretching):**
    Apply the selected footprint to the splat [S1]. The core of the method is the mapping function $map(x)$ which modifies the standard kernel $g(x)$ to preserve C1 continuity [S1].
    
    The mapping function $map(x)$ is defined such that its first derivative is 1 at the boundaries $x=0$ and $x=1$ [S1]. This ensures that the derivative of the resulting profile $h(x)$ matches the derivative of the original kernel $g(x)$ at the boundaries, preserving C1 continuity [S1]:
    $$ h_x'(rmap(x)) = g_x'(rmap) \cdot rmap'(x) = g_x'(rmap) $$
    
    The specific application depends on the splat classification (Primary/Secondary) and data value relative to the threshold [S1]:
    
    *   **Primary Kernel (Data Value > Threshold):**
        $$ h(x, y) = \begin{cases} g(map(1+x)-1, y) & \text{if } -1 \le x \le 0 \\ g(x, y) & \text{else} \end{cases} $$
        
    *   **Secondary Kernel (Data Value < Threshold):**
        $$ h(x, y) = \begin{cases} g(map(2+x)-2, y) & \text{if } x \le -1 \\ g(x, y) & \text{else} \end{cases} $$
        
    Note: The definition of "Primary" vs "Secondary" is consistent as long as it is applied uniformly based on whether the data value is larger or lower than the threshold [S1].

5.  **Shading:**
    Apply view-dependent light source shading only to voxels labeled as primary or secondary edge splats, regardless of whether an edge-enhanced footprint is used [S1].

### Pseudocode

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def render_edge_preserving(volume, threshold, view_direction, precomputed_footprints):
    """
    Renders volume with edge-preserving splatting.
    
    Args:
        volume: 3D array of voxel values.
        threshold: Scalar value for edge detection.
        view_direction: 3D tuple (normalized).
        precomputed_footprints: Dictionary mapping (edge_position, edge_strength) to footprint functions.
        
    Returns:
        Image buffer (2D list of floats).
    """
    # [G] Standard image buffer initialization
    width, height = 512, 512
    image = [[0.0] * width for _ in range(height)]
    
    # Precompute gradients and edge attributes for all voxels
    edge_attributes = []
    # [G] Iterate over all voxel coordinates (x, y, z)
    for x in range(volume.shape[0]):
        for y in range(volume.shape[1]):
            for z in range(volume.shape[2]):
                val = volume[x, y, z]
                # Estimate gradient using central differences
                grad = compute_central_difference_gradient(volume, x, y, z)
                grad_norm = normalize(grad)
                
                # Estimate distance to contour
                # d = |V - T| / ||grad||
                dist = abs(val - threshold) / (norm(grad) + 1e-6)
                
                # Store attributes if near edge
                if dist < 1.0:  # [G] Threshold for edge proximity
                    edge_attributes.append({
                        'pos': (x, y, z),
                        'val': val,
                        'grad_norm': grad_norm,
                        'dist': dist,
                        'is_edge': True
                    })
                else:
                    edge_attributes.append({
                        'pos': (x, y, z),
                        'val': val,
                        'grad_norm': None,
                        'dist': None,
                        'is_edge': False
                    })

    # Render each splat
    for attr in edge_attributes:
        pos = attr['pos']
        val = attr['val']
        
        if not attr['is_edge']:
            # [G] Standard kernel evaluation for non-edge voxels
            footprint = standard_kernel
            apply_splat(image, pos, footprint, val)
            continue
            
        grad_norm = attr['grad_norm']
        
        # Project edge direction onto viewing plane
        # If parallel to view, no special treatment
        if is_parallel(grad_norm, view_direction):
            footprint = standard_kernel
            apply_splat(image, pos, footprint, val)
            continue
            
        projected_edge = project_vector_onto_plane(grad_norm, view_direction)
        edge_strength = norm(projected_edge)
        edge_position = attr['dist']
        
        # Select footprint from precomputed table
        footprint = precomputed_footprints.lookup(edge_position, edge_strength)
        
        # Determine classification
        is_primary = val > threshold
        
        # Apply shading to edge splats as per source
        shade = True
        
        apply_splat(image, pos, footprint, val, shade=shade)

    return image

def compute_central_difference_gradient(volume, x, y, z):
    # [G] Standard central difference implementation
    dx = (volume[x+1, y, z] - volume[x-1, y, z]) / 2.0
    dy = (volume[x, y+1, z] - volume[x, y-1, z]) / 2.0
    dz = (volume[x, y, z+1] - volume[x, y, z-1]) / 2.0
    return (dx, dy, dz)

def project_vector_onto_plane(vector, plane_normal):
    # [G] Project vector onto plane perpendicular to plane_normal
    # proj = v - (v . n) * n
    dot_val = dot_product(vector, plane_normal)
    return (vector[0] - plane_normal[0] * dot_val,
            vector[1] - plane_normal[1] * dot_val,
            vector[2] - plane_normal[2] * dot_val)

def standard_kernel(x, y):
    # [G] Standard Gaussian or box kernel for conventional splatting
    return max(0.0, 1.0 - (x*x + y*y))

def apply_splat(image, pos, footprint, value, shade=False):
    # [G] Standard rasterization accumulation step
    px, py, pz = pos
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            fx, fy = dx, dy
            weight = footprint(fx, fy)
            if weight > 0:
                ix, iy = int(px + fx), int(py + fy)
                if 0 <= ix < len(image[0]) and 0 <= iy < len(image):
                    image[iy][ix] += weight * value * (1.0 if shade else 0.5)

def dot_product(v1, v2):
    return v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]

def norm(v):
    return (v[0]**2 + v[1]**2 + v[2]**2)**0.5

def normalize(v):
    n = norm(v)
    return (v[0]/n, v[1]/n, v[2]/n) if n > 0 else (0.0, 0.0, 0.0)

def is_parallel(v1, v2):
    # [G] Check if vectors are parallel using cross product magnitude
    cross_x = v1[1]*v2[2] - v1[2]*v2[1]
    cross_y = v1[2]*v2[0] - v1[0]*v2[2]
    cross_z = v1[0]*v2[1] - v1[1]*v2[0]
    return norm((cross_x, cross_y, cross_z)) < 1e-6
```

### Parameters
*   **Threshold ($T$):** The iso-contour value used for edge detection. Typical values depend on the dataset normalization (e.g., 128 for 8-bit data, 0.0017 and 0.5 for Hipip dataset) [S1].
*   **Edge Detection Accuracy:** Requires fairly good accuracy. Iso-contouring produces sharp discontinuities allowing good estimates of edge direction and contour distance [S1].
*   **Gradient Estimation:** Central differences [S1].
*   **Edge Position Estimation:** Trilinear interpolation [S1].

### Edge Cases and Pitfalls
*   **Parallel Viewing Direction:** If the viewing direction is parallel to the edge direction, the edge is imperceptible and no special treatment is needed [S1].
*   **Undersampled Structures:** Small structures protruding into cavities are often undersampled due to high-frequency components in digitized data, making edge preservation challenging [S1].
*   **Edge Detection Accuracy:** The method requires accurate edge detection. For experimental or acquired data (CT/MRI), advanced techniques like model extraction or segmentation may be indispensable [S1].

## Operating characteristics

### Time and Memory Complexity
*   **Precomputation:** Requires precomputing splats for various edge positions and strengths, which adds an initial offline cost [S1].
*   **Rendering:** Interactive rendering is achieved by loading precomputed splats into texture memory and using textured polygons, allowing for efficient on-the-fly rendering [S1].
*   **Memory:** Requires additional memory to store the precomputed footprint table and edge attributes (direction, position, strength) per voxel [S1].

### Measured Performance
*   The method was tested on a 12x12x12 synthesized dataset and real-world datasets like the Sinus Cavity (Visible Human) and Hipip [S1].
*   It produces much sharper edges and better contrast in low-resolution or undersampled data compared to conventional splatting [S1].
*   Details on sidewalls and coarse resolution cross-sections are considerably enhanced [S1].

### Strengths and Limitations
*   **Strengths:** Preserves sharp edges in low-resolution data; C1 continuity prevents visual artifacts at splat boundaries; view-dependent processing enhances realism [S1].
*   **Limitations:** Requires accurate edge detection; struggles with undersampled high-frequency structures; more complex than standard splatting due to the need for edge attributes and precomputed tables [S1].

### When to Use
*   Use when rendering low-resolution or undersampled volume data where edge sharpness is critical (e.g., medical imaging of small structures) [S1].
*   Use when interactive rendering is required and precomputation is feasible [S1].

### When Not to Use
*   Avoid when the viewing direction is frequently parallel to edge directions, as the benefit is minimal [S1].
*   Avoid if the data lacks clear iso-contours or if edge detection accuracy is poor [S1].

## Background

### Origin
The method was introduced in the paper "Edge Preservation in Volume Rendering Using Splatting" [S1]. It builds upon the principles of [Splatting](23-splatting.md) and [Splat Kernels and Footprints](8724-splat-kernels-and-footprints.md).

### History and Development
The technique was applied to the Sinus Cavity dataset (derived from the Visible Human dataset) and the Hipip (HIgh Potential Iron Protein) dataset [S1]. It addresses the limitations of conventional splatting in preserving details in coarse resolution data [S1].

### Usage
*   **Sinus Cavity Dataset:** Used for virtual navigation to enhance sidewall details and coarse resolution cross-sections [S1].
*   **Hipip Dataset:** Used to enhance details in protein structure data [S1].

## Sources

[S1] Edge Preservation in Volume Rendering Using Splatting, https://web.eecs.utk.edu/~huangj/papers/edgesplat.pdf, fetched 2026-10-28
