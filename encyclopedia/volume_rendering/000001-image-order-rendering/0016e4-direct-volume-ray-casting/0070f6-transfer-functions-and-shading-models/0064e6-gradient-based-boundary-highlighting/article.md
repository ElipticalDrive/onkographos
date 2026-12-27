# Gradient-based Boundary Highlighting

Also called: Gradient magnitude opacity mask, Weighted Opacity Boundary Highlighting

## Overview
Gradient-based Boundary Highlighting is a technique in direct volume ray casting that enhances the visibility of material interfaces by modulating the sample opacity with the normalized gradient magnitude of the volume density [S1]. It solves the problem of indistinct boundaries in homogeneous regions by treating the gradient magnitude as a measure of boundary "importance," ensuring that transitions between materials with differing optical properties are emphasized in the final image [S1]. Unlike discrete classification methods that produce sharp, 0-1 material decisions, this method yields a continuous result where boundaries are composited from the adjacent materials, reducing visual artifacts associated with hard segmentation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** Material probability maps $p_k(\mathbf{p})$ for $K$ materials, each defined by a color $\mathbf{c}_k$ and an opacity $\alpha_k$ [S1].
*   **Output:** A rendered image where material boundaries are highlighted via weighted opacity [S1].

**Data Structures:**
*   **Global Gradient Statistics:** Two scalar values, $|G|_{min}$ and $|G|_{max}$, representing the global minimum and maximum gradient magnitudes computed over the entire volume [S1].

**Algorithm Steps:**

1.  **Preprocessing (Global Gradient Calculation):**
    Compute the gradient magnitude $|G(\mathbf{p})|$ for every voxel $\mathbf{p}$ in the volume [S1]. Determine the global extrema:
    $$
    |G|_{min} = \min_{\mathbf{p}} |G(\mathbf{p})|, \quad |G|_{max} = \max_{\mathbf{p}} |G(\mathbf{p})|
    $$
    [S1]

2.  **Ray Marching:**
    For each pixel, cast a ray through the volume [G]. At each sample position $s$ along the ray:

3.  **Gradient Normalization:**
    Calculate the normalized gradient magnitude $|G_s|'$ at the current sample position [S1]. This value ranges from 0 to 1, where 0 indicates the interior of a homogeneous material and 1 indicates a strong boundary [S1]:
    $$
    |G_s|' = \frac{|G_s| - |G|_{min}}{|G|_{max} - |G|_{min}}
    $$
    [S1]

4.  **Weighted Opacity Calculation:**
    Compute the effective opacity $\alpha_s$ for the sample by combining the material probabilities, their base opacities, and the normalized gradient magnitude [S1]. This blends the contributions of all $K$ materials present at the sample location, weighted by their likelihood and the boundary strength [S1]:
    $$
    \alpha_s = \left( \sum_{k=1}^{K} \alpha_k p_k \right) \cdot |G_s|'
    $$
    [S1]
    Here, $\alpha_k$ is the opacity of material $k$, and $p_k$ is the probability of material $k$ at the sample position [S1].

5.  **Color Calculation:**
    Compute the base color $\mathbf{c}_s$ for the sample using a standard weighted average of material colors to maintain continuity [G]:
    $$
    \mathbf{c}_s = \frac{\sum_{k=1}^{K} \mathbf{c}_k \alpha_k p_k}{\sum_{k=1}^{K} \alpha_k p_k}
    $$
    [G]

6.  **Compositing:**
    Composite the sample $(\mathbf{c}_s, \alpha_s)$ into the accumulated color and opacity using the standard front-to-back volume rendering equation [G]:
    $$
    \mathbf{C}_{acc} \leftarrow \mathbf{C}_{acc} + (1 - \alpha_{acc}) \cdot \mathbf{c}_s \cdot \alpha_s
    $$
    [G]
    $$
    \alpha_{acc} \leftarrow \alpha_{acc} + (1 - \alpha_{acc}) \cdot \alpha_s
    $$
    [G]

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def trilinear_interpolate(volume, x, y, z):
    """Interpolate a scalar value from a 3D volume at arbitrary coordinates."""
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    x = max(0.0, min(float(W) - 1.0, x))
    y = max(0.0, min(float(H) - 1.0, y))
    z = max(0.0, min(float(D) - 1.0, z))
    x0, y0, z0 = math.floor(x), math.floor(y), math.floor(z)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    dx, dy, dz = x - x0, y - y0, z - z0
    def v(x, y, z): return volume[z][y][x]
    c00 = v(x0, y0, z0) * (1 - dx) + v(x1, y0, z0) * dx
    c01 = v(x0, y1, z0) * (1 - dx) + v(x1, y1, z0) * dx
    c10 = v(x0, y0, z1) * (1 - dx) + v(x1, y0, z1) * dx
    c11 = v(x0, y1, z1) * (1 - dx) + v(x1, y1, z1) * dx
    return (c00 * (1 - dy) + c01 * dy) * (1 - dz) + (c10 * (1 - dy) + c11 * dy) * dz

def compute_gradient_magnitude(volume):
    """Compute gradient magnitude using central finite differences."""
    D, H, W = len(volume), len(volume[0]), len(volume[0][0])
    grad_mag = [[[0.0]*W for _ in range(H)] for _ in range(D)]
    for z in range(D):
        for y in range(H):
            for x in range(W):
                dx = (volume[z][y][x+1] - volume[z][y][x-1]) / 2.0 if 0 < x < W-1 else 0.0
                dy = (volume[z][y+1][x] - volume[z][y-1][x]) / 2.0 if 0 < y < H-1 else 0.0
                dz = (volume[z+1][y][x] - volume[z-1][y][x]) / 2.0 if 0 < z < D-1 else 0.0
                grad_mag[z][y][x] = math.sqrt(dx*dx + dy*dy + dz*dz)
    return grad_mag

def gradient_based_boundary_highlighting(volume, materials, image_width, image_height, num_samples):
    """
    volume: 3D list of density values [z][y][x]
    materials: list of dicts, each with 'color' (RGB list), 'opacity' (scalar), 'probabilities' (3D list)
    image_width, image_height: output image dimensions
    num_samples: samples per ray
    Returns: 3D list of RGB values [y][x][3]
    """
    # Precompute global gradient statistics
    grad_mag = compute_gradient_magnitude(volume)
    g_min = min(min(row[x]) for row in grad_mag for x in range(len(row[0])))
    g_max = max(max(row[x]) for row in grad_mag for x in range(len(row[0])))
    
    # Guard against division by zero if volume is constant
    if g_max == g_min:
        g_max = g_min + 1e-8

    image = [[[0.0, 0.0, 0.0] for _ in range(image_width)] for _ in range(image_height)]
    vol_depth = len(volume)

    for y in range(image_height):
        for x in range(image_width):
            # Ray origin and direction (orthographic projection along Z)
            o = [float(x), float(y), 0.0]
            d = [0.0, 0.0, 1.0]
            t_near, t_far = 0.0, float(vol_depth)
            dt = (t_far - t_near) / num_samples

            c_acc = [0.0, 0.0, 0.0]
            a_acc = 0.0

            for i in range(num_samples):
                t = t_near + i * dt
                p = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]]

                # 1. Normalize gradient magnitude
                grad_mag_val = trilinear_interpolate(grad_mag, p[0], p[1], p[2])
                g_norm = max(0.0, min(1.0, (grad_mag_val - g_min) / (g_max - g_min)))

                # 2. Compute weighted opacity and color
                weighted_alpha_sum = 0.0
                weighted_color_sum = [0.0, 0.0, 0.0]

                for mat in materials:
                    prob = trilinear_interpolate(mat['probabilities'], p[0], p[1], p[2])
                    alpha_k = mat['opacity']
                    color_k = mat['color']
                    term = alpha_k * prob
                    weighted_alpha_sum += term
                    weighted_color_sum[0] += color_k[0] * term
                    weighted_color_sum[1] += color_k[1] * term
                    weighted_color_sum[2] += color_k[2] * term

                # 3. Compute sample color
                if weighted_alpha_sum > 1e-8:
                    c_s = [weighted_color_sum[0] / weighted_alpha_sum,
                           weighted_color_sum[1] / weighted_alpha_sum,
                           weighted_color_sum[2] / weighted_alpha_sum]
                else:
                    c_s = [0.0, 0.0, 0.0]

                # 4. Apply gradient mask to opacity
                alpha_s = weighted_alpha_sum * g_norm

                # 5. Front-to-back compositing
                c_acc[0] += (1.0 - a_acc) * c_s[0] * alpha_s
                c_acc[1] += (1.0 - a_acc) * c_s[1] * alpha_s
                c_acc[2] += (1.0 - a_acc) * c_s[2] * alpha_s
                a_acc += (1.0 - a_acc) * alpha_s

                # Early ray termination
                if a_acc > 0.99:
                    break

            image[y][x] = c_acc
    return image
```

**Parameters:**
*   $|G|_{max}$: Global maximum gradient magnitude. Used for normalization [S1].
*   $|G|_{min}$: Global minimum gradient magnitude. Used for normalization [S1].
*   $K$: Number of materials [S1].

**Edge Cases and Pitfalls:**
*   **Noise Sensitivity:** The gradient magnitude is inherently sensitive to noise in the volume data [S1]. However, the method relies on a "neighborhood weighted classification" process that produces homogeneous material regions, which mitigates noise by ensuring the gradient magnitude aligns with actual material opacity values rather than high-frequency noise artifacts [S1].
*   **Constant Regions:** If the volume has no variation ($|G|_{max} = |G|_{min}$), normalization fails [G]. A small epsilon should be added to the denominator [G].
*   **Boundary Importance:** The method assumes that a larger gradient magnitude corresponds to a more "important" boundary [S1]. If two materials have similar opacities, the boundary gradient will be small, potentially making the boundary less visible, which is the intended behavior for "soft" transitions [S1].

## Subtopics

### Hatching Blending
A variant that applies opacity masks to hatching strokes to ensure they only appear where they support contour and suggestive contour lines [S2]. It calculates an opacity $O_h$ based on the light gradient direction $\mathbf{k}$, view vector $\mathbf{v}$, normal $\mathbf{n}$, and a threshold $\theta_c$ [S2]. The weight $w_a$ maps the angle between the normal and view vector to $[0,1]$ using a clamped arccosine function: $w_a = \text{clamp}_{[0,1]} \left( \frac{\arccos(-\langle \mathbf{n}, \mathbf{v} \rangle) - \theta_c}{\frac{1}{2}\pi - \theta_c} \right)$ [S2]. The final opacity is $O_h = \max(w_a \cdot w_k \cdot F, 0)$, where $w_k$ weights the light gradient dependence on view and $F$ is a scaling factor [S2]. A pitfall is that $\mathbf{k}$ is not normalized to account for curvature magnitude [S2].

## Operating characteristics
*   **Strengths:** Produces continuous, visually pleasing boundaries without hard segmentation artifacts [S1]. It highlights material interfaces based on their visual importance (gradient magnitude) [S1].
*   **Limitations:** Sensitive to noise if the underlying volume is not smooth or if classification is not robust [S1]. Requires pre-computed probability maps for each material [S1].

## Background
The method contrasts with "class decision methods" which use 0-1 procedures resulting in discrete rendering, offering a more continual result by composing boundaries from two materials [S1]. The approach builds on the idea that gradient magnitude magnifies at material boundaries and equals zero in the interior of homogeneous materials, corresponding to the first derivative of separated materials [S1].

## Sources
[S1] A multivolume visualization method for spatially aligned volumes after 3D/3D image registration, https://doi.org/10.1016/j.irbm.2011.01.040, fetched 2026-10-26
[S2] Sline: Seamless Line Illustration for Interactive Biomedical Visualization, https://doi.org/10.2312/vcbm.20161281, fetched 2026-10-29
