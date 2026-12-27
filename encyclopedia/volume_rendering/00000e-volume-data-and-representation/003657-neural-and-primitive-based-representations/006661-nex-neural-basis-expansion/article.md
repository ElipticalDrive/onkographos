# NeX (Neural Basis Expansion)
Also called: Neural Basis Expansion for MPI

## Overview
NeX is a novel view synthesis method that extends the Multiplane Image (MPI) representation with neural basis expansion to capture complex view-dependent effects efficiently [S1]. The method models angular radiance variation using learned basis functions, which outperform fixed bases (such as Taylor Series, Spherical Harmonics, and Fourier Series) when using the same number of coefficients [S1]. On the 12-view training setup, it achieves higher average PSNR, SSIM, and LPIPS scores than DeepView [S1]. It builds on [Neural and primitive-based representations](10-neural-and-primitive-based-representations.md) by combining the structural efficiency of MPIs with implicit neural fields for specific parameter groups [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N_{in}$ input images (typically 12) with known camera poses and intrinsics [S1].
*   **Output:** Rendered images for held-out target views by compositing plane parameters along camera rays [S1].

**Data Structures:**
The scene is represented as a stack of $P$ planes [S1]. Each plane $p$ at depth $z_p$ contains:
1.  **Alpha Transparency ($A_p$):** Stored implicitly via a neural network $f_A(\mathbf{x})$ [S1].
2.  **Base Color ($K_{0,p}$):** Stored explicitly as a 2D texture (RGB) [S1].
3.  **View-Dependent Coefficients ($K_{1,p}, \dots, K_{N,p}$):** Stored implicitly via a neural network $f_K(\mathbf{x})$ [S1].
The optimal configuration identified in ablation studies is **Im-Ex-Im**: Implicit Alpha, Explicit Base Color, Implicit View-Dependent Coefficients [S1].

**Basis Functions:**
The view-dependent color at a point $\mathbf{x}$ on plane $p$ for viewing direction $\mathbf{d}$ is computed as:
$$ C(\mathbf{x}, \mathbf{d}) = K_{0,p}(\mathbf{x}) + \sum_{i=1}^{N} K_{i,p}(\mathbf{x}) \cdot B_i(\mathbf{d}) $$
Where:
*   $K_{0,p}(\mathbf{x})$ is the base color (view-independent) [S1].
*   $K_{i,p}(\mathbf{x})$ are the learned coefficients for the $i$-th basis function [S1].
*   $B_i(\mathbf{d})$ are the basis functions of the viewing direction $\mathbf{d}$ [S1]. In NeX, these are **learned** via a small neural network, outperforming fixed bases like Taylor Series (TS), Spherical Harmonics (SH), Hemispherical Harmonics (HSH), Jacobi Spherical Harmonics (JH), and Fourier Series (FS) [S1].

**Rendering (Alpha Compositing):**
For a ray $\mathbf{r}$, the color $C_{out}$ and opacity $\alpha_{out}$ are computed by standard volume rendering integration over the planes:
$$ \alpha_{out} = 1 - \prod_{p=1}^{P} (1 - \alpha_p) $$
$$ C_{out} = \sum_{p=1}^{P} C_p \cdot \alpha_p \cdot \prod_{j=1}^{p-1} (1 - \alpha_j) $$
Where $\alpha_p$ is the alpha value sampled from the implicit network $f_A$ at the intersection of the ray and plane $p$, and $C_p$ is the view-dependent color computed using the basis expansion [S1].

**Training:**
1.  Initialize $P$ planes [S1].
2.  Define implicit networks for $A$ and $K_{1..N}$, and explicit textures for $K_0$ [S1].
3.  Render images for training views [S1].
4.  Minimize reconstruction loss (e.g., MSE) between rendered images and ground truth input views [G].
5.  Optimize parameters using gradient descent [G].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def relu(x):
    return max(0.0, x)

class MLP:
    def __init__(self, layer_sizes):
        # layer_sizes is a list like [2, 64, 64, 1 + num_basis]
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            # Initialize weights with small random values [G]
            self.weights.append([[0.0 for _ in range(layer_sizes[i+1])] for _ in range(layer_sizes[i])])
            self.biases.append([0.0] * layer_sizes[i+1])

    def forward(self, x):
        for w, b in zip(self.weights, self.biases):
            # Linear transform: y_j = sum_i(x_i * w_ij) + b_j
            y = [sum(x[i] * w[i][j] for i in range(len(x))) + b[j] for j in range(len(b))]
            x = [relu(v) for v in y]
        return x

class NeXModel:
    def __init__(self, num_planes, num_basis, img_h, img_w):
        self.num_planes = num_planes
        self.num_basis = num_basis
        self.img_h, self.img_w = img_h, img_w
        # Explicit K0: layout [plane][channel][height][width]
        self.K0 = [[[[0.0 for _ in range(img_w)] for _ in range(img_h)] for _ in range(3)] for _ in range(num_planes)]
        # Implicit net for Alpha and K1..KN: input (u,v), output (1 + num_basis)
        self.implicit_net = MLP([2, 64, 64, 1 + num_basis])
        # Learned basis net: input (dx,dy,dz), output (num_basis)
        self.basis_net = MLP([3, 64, num_basis])
        # Plane depths along camera z-axis
        self.plane_depths = [0.1 + i * (1.0 - 0.1) / max(1, num_planes - 1) for i in range(num_planes)]

    def get_basis_values(self, view_dir):
        return self.basis_net.forward(view_dir)

    def get_implicit_params(self, coords):
        out = self.implicit_net.forward(coords)
        # Sigmoid for alpha to keep it in [0, 1]
        alpha = 1.0 / (1.0 + math.exp(-out[0]))
        k_coeffs = out[1:]
        return alpha, k_coeffs

    def render_ray(self, ray_o, ray_d, plane_zs):
        # Ray-plane intersection: t = (z_plane - ray_o.z) / ray_d.z
        # Guard against parallel rays
        if abs(ray_d[2]) < 1e-6:
            return [0.0, 0.0, 0.0], 0.0
        t_vals = [(z - ray_o[2]) / ray_d[2] for z in plane_zs]
        # Compute 3D points
        pts_3d = [[ray_o[i] + t_vals[p] * ray_d[i] for i in range(3)] for p in range(self.num_planes)]
        # Project to normalized [-1, 1] coordinates [G]
        coords_2d = [[2.0 * pts_3d[p][0] / pts_3d[p][2] - 1.0,
                      2.0 * pts_3d[p][1] / pts_3d[p][2] - 1.0] for p in range(self.num_planes)]

        basis_vals = self.get_basis_values(ray_d)
        alpha_acc = 0.0
        color_acc = [0.0, 0.0, 0.0]

        for p in range(self.num_planes):
            alpha_p, k_p = self.get_implicit_params(coords_2d[p])
            k0 = bilinear_sample(self.K0[p], coords_2d[p], self.img_h, self.img_w)
            # Compute view-dependent color
            color_p = [k0[i] + sum(k_p[j] * basis_vals[j] for j in range(self.num_basis)) for i in range(3)]

            transmittance = 1.0 - alpha_acc
            color_acc = [color_acc[i] + transmittance * alpha_p * color_p[i] for i in range(3)]
            alpha_acc += transmittance * alpha_p

            if alpha_acc > 0.99:
                break
        return color_acc, alpha_acc

def bilinear_sample(texture, uv, h, w):
    # texture layout: [channel][height][width]
    u, v = uv
    # Map [-1, 1] to [0, w-1], [0, h-1]
    u_norm = (u + 1.0) * 0.5 * (w - 1)
    v_norm = (v + 1.0) * 0.5 * (h - 1)
    u0, v0 = int(math.floor(u_norm)), int(math.floor(v_norm))
    u1, v1 = min(u0 + 1, w - 1), min(v0 + 1, h - 1)
    du, dv = u_norm - u0, v_norm - v0
    # Clamp coordinates to valid range
    u0, u1 = max(0, min(u0, w-1)), max(0, min(u1, w-1))
    v0, v1 = max(0, min(v0, h-1)), max(0, min(v1, h-1))
    return [(1-du)*(1-dv)*texture[c][v0][u0] + du*(1-dv)*texture[c][v0][u1] +
            (1-du)*dv*texture[c][v1][u0] + du*dv*texture[c][v1][u1] for c in range(3)]
```

**Parameters:**
*   **Number of basis coefficients ($N$):** Varies from 0 to 20. Performance peaks at 6-9 coefficients; beyond this, overfitting occurs [S1].
*   **Number of planes ($P$):** Not explicitly fixed in the summary, but DeepView comparison uses 80 planes [S1].
*   **Resolution:** 800x480 (Spaces dataset), 1008x756 (Shiny dataset) [S1].

**Edge Cases and Pitfalls:**
*   **Stack of Cards Artifacts:** Viewing the MPI from angles far from the center reveals individual planes [S1].
*   **Extreme Highlights:** Cannot reproduce light sparkles, extremely sharp highlights, or refraction through test tubes [S1].
*   **Exposure Differences:** Uncompensated exposure differences in training images cause flickering [S1].
*   **Training Time:** Requires long training times and may need more input views to replicate complex view-dependent effects [S1].

## Operating characteristics
*   **Time Complexity:** Rendering is real-time on standard graphics hardware due to the explicit storage of base color and the low rank of the basis expansion [S1]. Training time is long [S1].
*   **Memory Complexity:** Constant with respect to spatial resolution (implicit representation for A and K), but scales with the number of planes and basis coefficients [S1].
*   **Performance:** On the Spaces dataset (12-view training, 4-view test), NeX achieves higher average PSNR (35.84 vs 31.60 for DeepView), SSIM (0.985 vs 0.978), and LPIPS (0.083 vs 0.085) than DeepView [S1].
*   **Strengths:** Captures complex view-dependent effects better than fixed bases (SH, Taylor, etc.) with the same number of coefficients [S1]. Efficient rendering.
*   **Limitations:** Inherits MPI limitations (stack of cards). Struggles with extreme specularities and refraction. Sensitive to exposure mismatches in input data [S1].

## Background
NeX was introduced in the paper "NeX: Real-time View Synthesis with Neural Basis Expansion" [S1]. It extends the Multiplane Image (MPI) representation by incorporating neural basis expansion to model view-dependent effects [S1]. The method was tested on the Spaces dataset (16 forward-facing cameras, 800x480) and the Shiny dataset (1008x756) [S1]. It compares favorably against DeepView and Soft3D [S1].

## Sources
[S1] NeX: Real-time View Synthesis with Neural Basis Expansion, https://doi.org/10.1109/cvpr46437.2021.00843, fetched 2026-10-26
