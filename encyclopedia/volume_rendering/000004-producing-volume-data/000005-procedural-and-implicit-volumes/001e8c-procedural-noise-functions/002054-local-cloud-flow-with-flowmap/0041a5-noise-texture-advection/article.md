# Noise Texture Advection

Also called: Euler Integration Advection, Image-Space Advection with Euler Integration, Euler Integration, Parallel Noise Advection

## Overview
Noise Texture Advection is a GPU-based technique for visualizing vector fields by iteratively advecting a noise texture along projected eigenvector directions using simple Euler integration [S1, book][S2, unofficial]. It solves the problem of generating coherent flow-like structures from static data without calculating streamlines at each position, which sets it apart from traditional Line Integral Convolution (LIC) methods [S1, book].

## How it works
**Inputs and Outputs:**
*   **Input:** A geometry-mapped noise texture $\beta$, where $\beta_{x,y}$ is the noise value at pixel $(x,y)$, and projected eigenvector fields $v'_\lambda$ for each eigenvalue $\lambda \in \{\lambda_1, \lambda_2\}$ [S1, book][S2, unofficial].
*   **Output:** Two advection textures; after $N$ iterations, the red channel stores $p_{\lambda_1}^{N-1}$ and the green channel stores $p_{\lambda_2}^{N-1}$ [S1, book].

**Data Structures:**
*   **Advection Textures:** Separate input and output fields $P_i^\lambda$ are used for each eigenvector field to allow ping-pong buffering during iteration [S1, book][S2, unofficial].
*   **Field Definition:** The discrete field $P$ is treated as a continuous mapping function $f_P: (x, y) \rightarrow p$ over the 2D domain $[0, 1] \times [0, 1]$, with continuity ensured via interpolation between discrete pixel values [S1, book][S2, unofficial].

**Numbered Steps:**
1. Initialize $P_0^\lambda = \beta_{x,y}$ for all pixels $(x,y)$ and each $\lambda \in \{\lambda_1, \lambda_2\}$ [S1, book][S2, unofficial].
2. For each iteration $i$:
   a. For each pixel $(x,y)$ and each $\lambda$, compute the next value using the advection formula [S1, book][S2, unofficial].
   b. Update the advection texture with $P_{i+1}^\lambda$ [S1, book].
3. Stop the iteration when the value change exceeds a threshold [S1, book].

**Formulas:**
The iterative advection on each point $(x,y)$ on the image plane is defined as [S1, book][S2, unofficial]:
$$\forall x, y \in [0, 1] : \forall \lambda \in \{\lambda_1, \lambda_2\} :$$
$$P_i^\lambda = \beta_{x,y}, \quad P_{i+1}^\lambda = k \cdot \beta_{x,y} + (1-k) \cdot \frac{f_{P_i^\lambda}(x+v'_{\lambda_x}, y+v'_{\lambda_y}) + f_{P_i^\lambda}(x-v'_{\lambda_x}, y-v'_{\lambda_y})}{2}$$
where $P$ is the texture field, $\beta$ is the input noise, $k$ is a mixing factor, $f_P$ is the interpolated field function, and $v'_\lambda = (v'_{\lambda_x}, v'_{\lambda_y})$ is the projected eigenvector [S2, unofficial].

**Parameters:**
*   **$k$ (Mixing Factor):** Balances the original input noise and the iteratively advected noise; a smaller $k$ yields smoother, more blurred results, while a larger $k$ yields a coarser, more contrast-rich image [S2, unofficial]. Typical value: $0.05$ [S2, unofficial].
*   **Iteration Limit:** The process stops when the value change exceeds a threshold [S1, book].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def advect_noise_texture(noise_texture, eigenvector_fields, k=0.05, max_iterations=10, threshold=1e-4):
    """
    Advects a noise texture along eigenvector fields using Euler integration.
    
    Args:
        noise_texture: 2D array of shape (H, W) containing input noise beta.
        eigenvector_fields: Dictionary mapping lambda to 2D vector fields (vx, vy).
        k: Mixing factor between input noise and advected noise.
        max_iterations: Maximum number of advection steps.
        threshold: Convergence threshold for stopping early.
        
    Returns:
        advected_textures: Dictionary mapping lambda to 2D array of advected noise.
    """
    H, W = noise_texture.shape
    advected_textures = {}
    
    for lambda_name, (vx_field, vy_field) in eigenvector_fields.items():
        # Initialize P_0 with input noise
        P_curr = [row[:] for row in noise_texture]
        P_next = [[0.0] * W for _ in range(H)]
        
        for iteration in range(max_iterations):
            max_change = 0.0
            
            # Parallel execution over pixels (simulated here with loops)
            for py in range(H):
                for px in range(W):
                    # Map pixel index to normalized coordinate [0, 1]
                    nx = px / (W - 1)
                    ny = py / (H - 1)
                    
                    # Get projected eigenvector components at this pixel
                    vx = vx_field[py][px]
                    vy = vy_field[py][px]
                    
                    # Sample forward and backward positions in normalized space
                    pos_fwd_x = nx + vx
                    pos_fwd_y = ny + vy
                    pos_bwd_x = nx - vx
                    pos_bwd_y = ny - vy
                    
                    # Interpolate values from current advection texture
                    val_fwd = interpolate_texture(P_curr, pos_fwd_x, pos_fwd_y)
                    val_bwd = interpolate_texture(P_curr, pos_bwd_x, pos_bwd_y)
                    
                    # Average forward and backward samples
                    avg_sample = (val_fwd + val_bwd) / 2.0
                    
                    # Apply mixing factor k
                    input_noise = noise_texture[py][px]
                    P_next[py][px] = k * input_noise + (1 - k) * avg_sample
                    
                    # Track change for convergence
                    change = abs(P_next[py][px] - P_curr[py][px])
                    if change > max_change:
                        max_change = change
            
            # Check convergence condition as stated in sources
            if max_change > threshold:
                break
                
            # Swap buffers for next iteration
            P_curr = [row[:] for row in P_next]
            
        advected_textures[lambda_name] = P_curr
        
    return advected_textures

def interpolate_texture(texture, x, y):
    """
    Bilinear interpolation of texture at normalized coordinates (x, y) in [0, 1].
    Clamps coordinates to [0, 1] to handle boundary conditions.
    """
    H = len(texture)
    W = len(texture[0])
    
    # Clamp to valid range
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    
    # Map to pixel indices
    px = x * (W - 1)
    py = y * (H - 1)
    
    x0 = int(px)
    y0 = int(py)
    x1 = min(x0 + 1, W - 1)
    y1 = min(y0 + 1, H - 1)
    
    # Fractional parts
    fx = px - x0
    fy = py - y0
    
    # Bilinear interpolation
    top = texture[y0][x0] * (1 - fx) + texture[y0][x1] * fx
    bottom = texture[y1][x0] * (1 - fx) + texture[y1][x1] * fx
    return top * (1 - fy) + bottom * fy
```

**Edge Cases and Pitfalls:**
*   **Geometry Boundaries:** Pixels outside the original rendering of the geometry are discarded using the depth buffer [S1, book].
*   **Eigenvector Orientation:** Eigenvectors lack a defined direction; failing to sample in both $+v'$ and $-v'$ directions introduces directional bias [S1, book].

## Subtopics

### [Advection Iteration](12206-advection-iteration.md)
Advection Iteration is a GPU-based technique for visualizing tensor fields by iteratively advecting a noise texture along eigenvector directions. It solves the problem of generating coherent flow-like structures from static tensor data by leveraging the depth buffer for edge detection, thereby avoiding the overhead of separate depth textures. Unlike its parent method, Noise Texture Advection, which uses simple Euler integration, this method specifically handles the lack of orientation in eigenvectors by sampling in both forward and backward directions and averaging the results.

## Operating characteristics
*   **Time Complexity:** $O(N \cdot H \cdot W)$, where $N$ is the number of iterations and $H, W$ are image dimensions, as each iteration processes every pixel in parallel [S1, book].
*   **Performance:** Massively parallel architectures like modern GPUs can perform this task in parallel for each pixel several hundred times per second [S1, book].
*   **Strengths:** Simple implementation, efficient on GPUs, generates coherent flow-like structures without explicit streamline calculation [S1, book][S2, unofficial].
*   **Limitations:** Requires separate input/output fields for each eigenvector field, and visual quality depends on $k$ and iteration count [S2, unofficial].

## Background
The method was introduced as an alternative to traditional Line Integral Convolution (LIC) methods, which calculate streamlines at each position [S1, book]. The key insight is that directly advecting a noise texture with vector fields is computationally equivalent to locally filtering data along precomputed streamlines but is more suitable for massively parallel architectures [S1, book]. The technique was developed to handle image-space visualization by projecting geometry and vector fields to image space and using eigenvector fields for advection [S1, book][S2, unofficial].

## Sources
[S1] Fabric-Like Visualization of Tensor Field Data on Arbitrary Surfaces in Image Space, https://doi.org/10.1007/978-3-642-27343-8_4, fetched 2026-10-27 (book)
[S2] Image-Space Tensor Field Visualization Using a LIC-like Method, https://doi.org/10.1007/978-3-642-21608-4_11, fetched 2026-10-27 (unofficial)
