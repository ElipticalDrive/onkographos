# Multi-dimensional Transfer Functions for 3D Flow Visualization

Also called: MDTFs for flow, Multi-Dimensional Transfer Functions (MDTFs), N-dimensional transfer function, Vector field MDTF

## Overview
Multi-dimensional Transfer Functions (MDTFs) are a feature-based classification technique used in 3D flow visualization to select regions of specific physical behavior (features) by mapping multiple scalar magnitudes derived from vector calculus to color and opacity [S1, S2]. This method alleviates the occlusion problems inherent in dense texture-based flow visualization (such as [Texture-based Transfer Function](5450-texture-based-transfer-function.md)) by rendering streamlines or pathlines only within extracted features, rather than throughout the entire volume [S1, S2]. Unlike [Feature Finding via Transfer Function Specification](13457-feature-finding-via-transfer-function-specification.md) which may rely on geometric sparse seeding, MDTFs use global texture-based advection combined with a 5D classification function to highlight subtle flow properties like divergence and helicity [S2].

## How it works
**Inputs and Outputs**
*   **Input:** A discrete 3D vector flow field $\mathbf{F}$ defined on a grid, where $\mathbf{F}(i, j, k) = (F_1, F_2, F_3)$ represents velocity components at grid point $(i, j, k)$ [S2].
*   **Output:** A 5-dimensional transfer function $T: \mathbb{R}^5 \to \mathbb{R}^4$ that maps the computed scalar properties to RGBA values (Color $T_{RGB}$ and Opacity $T_{\alpha}$) for volume rendering [S1, S2].

**Data Structures**
The method requires the computation of five scalar fields from the input vector field $\mathbf{F}$ [S2]. For a grid of size $W \times H \times D$, these are stored as 3D arrays for the interior domain:
1.  **Velocity Magnitude:** $|\mathbf{F}|$ [S2].
2.  **Gradient Magnitude:** $|\nabla \mathbf{F}|$ (computed as the determinant of the velocity gradient tensor) [S2].
3.  **Divergence:** $\text{div } \mathbf{F}$ [S2].
4.  **Curl Magnitude:** $|\text{curl } \mathbf{F}|$ [S2].
5.  **Helicity:** $\text{heli } \mathbf{F}$ [S2].

**Numbered Steps**

1.  **Compute Scalar Properties:** For each interior grid point $(i, j, k)$, calculate the five scalar magnitudes using the following vector calculus operations [S2]:
    *   **Velocity Magnitude:** Calculate the Euclidean norm of the velocity vector:
        $$ |\mathbf{F}(i, j, k)| = \sqrt{F_1(i, j, k)^2 + F_2(i, j, k)^2 + F_3(i, j, k)^2} $$ [S2].
    *   **Velocity Gradient Tensor:** Compute the $3 \times 3$ matrix of partial derivatives $\nabla \mathbf{F}$ using central differencing [S2]. For example, the entry for the first component in the x-direction is:
        $$ \frac{\partial F_1}{\partial x}(i, j, k) = \frac{1}{2} (F_1(i+1, j, k) - F_1(i-1, j, k)) $$ [S2].
        This is repeated for all nine entries $\frac{\partial F_m}{\partial x_n}$ where $m, n \in \{1, 2, 3\}$ corresponding to components $F_1, F_2, F_3$ and coordinates $x, y, z$ [S2].
    *   **Gradient Magnitude:** Compute the determinant of the velocity gradient tensor matrix [S2]. This serves as a proxy for the product of the eigenvalues, avoiding computationally expensive full eigenanalysis [S2]:
        $$ |\nabla \mathbf{F}(x, y, z)| = \det \begin{pmatrix} \frac{\partial F_1}{\partial x} & \frac{\partial F_2}{\partial x} & \frac{\partial F_3}{\partial x} \\ \frac{\partial F_1}{\partial y} & \frac{\partial F_2}{\partial y} & \frac{\partial F_3}{\partial y} \\ \frac{\partial F_1}{\partial z} & \frac{\partial F_2}{\partial z} & \frac{\partial F_3}{\partial z} \end{pmatrix} $$ [S2].
    *   **Divergence:** Compute the trace of the velocity gradient tensor:
        $$ \text{div } \mathbf{F}(x, y, z) = \frac{\partial F_1}{\partial x} + \frac{\partial F_2}{\partial y} + \frac{\partial F_3}{\partial z} $$ [S2].
    *   **Curl Magnitude:** Compute the curl vector $\text{curl } \mathbf{F}$ and its magnitude [S2]. The curl vector is defined as:
        $$ \text{curl } \mathbf{F}(x, y, z) = \begin{pmatrix} \frac{\partial F_3}{\partial y} - \frac{\partial F_2}{\partial z} \\ \frac{\partial F_1}{\partial z} - \frac{\partial F_3}{\partial x} \\ \frac{\partial F_2}{\partial x} - \frac{\partial F_1}{\partial y} \end{pmatrix} $$ [S2].
        The magnitude is the Euclidean norm of this vector [S2].
    *   **Helicity:** Compute the dot product of the curl vector and the velocity vector:
        $$ \text{heli } \mathbf{F}(x, y, z) = \text{curl } \mathbf{F}(x, y, z) \cdot \mathbf{F}(x, y, z) $$ [S2].

2.  **Define 1D Transfer Functions:** Define $N$ one-dimensional transfer functions $T_i: \mathbb{R} \to \mathbb{R}^4$ for $i = 1, \dots, N$, where $N=5$ in the standard implementation [S1, S2]. Each $T_i$ maps a single scalar property $x_i$ (e.g., velocity magnitude) to a 4D vector containing Red, Green, Blue, and Alpha components:
    $$ T_i(x_i) = (R_i(x_i), G_i(x_i), B_i(x_i), \alpha_i(x_i)) $$ [S1].
    The user typically defines these via a UI where bars allow picking colors and opacities for specific ranges of each property (e.g., high divergence mapped to blue/white) [S2].

3.  **Combine into MDTF:** Combine the $N$ 1D functions into a single $N$-dimensional transfer function $T: \mathbb{R}^N \to \mathbb{R}^4$ [S1]. Let $x = (x_1, \dots, x_N)$ be the vector of scalar properties at a grid point [S2]. The final color $T_{RGB}(x)$ and opacity $T_{\alpha}(x)$ are calculated as follows [S1, S2]:
    *   **Color:** The RGB values are averaged in a weighted fashion, where the weights are the individual opacities $\alpha_i$:
        $$ T_{RGB}(x) = \frac{1}{N} \sum_{i=1}^{N} T_{i,RGB}(x_i) \cdot T_{i,\alpha}(x_i) $$ [S1].
    *   **Opacity:** The opacity values are averaged:
        $$ T_{\alpha}(x) = \frac{1}{N} \sum_{i=1}^{N} T_{i,\alpha}(x_i) $$ [S1].

4.  **Rendering:** Use the resulting RGBA values to render streamlines or pathlines [S1]. Streamlines/pathlines are generated using a dense, uniform seeding strategy but are only visualized within regions where the MDTF assigns non-zero opacity [S1]. The rendering is typically performed using GPU-based 3D texture advection [S2].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def compute_mdtf_properties(F, W, H, D):
    """
    Computes the 5 scalar properties for MDTF from a 3D vector field F.
    F is a 4D array F[x][y][z][c] where c in {0,1,2} corresponds to F1,F2,F3.
    Returns properties for the interior grid points x=1..W-2, y=1..H-2, z=1..D-2.
    """
    # Extract components
    F1 = [[[F[x][y][z][0] for z in range(D)] for y in range(H)] for x in range(W)]
    F2 = [[[F[x][y][z][1] for z in range(D)] for y in range(H)] for x in range(W)]
    F3 = [[[F[x][y][z][2] for z in range(D)] for y in range(H)] for x in range(W)]

    # 1. Velocity Magnitude (computed for interior points)
    vel_mag = [[[math.sqrt(F1[x][y][z]**2 + F2[x][y][z]**2 + F3[x][y][z]**2)
                  for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    # 2. Velocity Gradient Tensor (Central Differencing)
    # Valid for interior points x=1..W-2, y=1..H-2, z=1..D-2
    dF1_dx = [[(F1[x+1][y][z] - F1[x-1][y][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF1_dy = [[(F1[x][y+1][z] - F1[x][y-1][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF1_dz = [[(F1[x][y][z+1] - F1[x][y][z-1]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF2_dx = [[(F2[x+1][y][z] - F2[x-1][y][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF2_dy = [[(F2[x][y+1][z] - F2[x][y-1][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF2_dz = [[(F2[x][y][z+1] - F2[x][y][z-1]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF3_dx = [[(F3[x+1][y][z] - F3[x-1][y][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF3_dy = [[(F3[x][y+1][z] - F3[x][y-1][z]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    dF3_dz = [[(F3[x][y][z+1] - F3[x][y][z-1]) * 0.5 for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    # Gradient Magnitude (Determinant of 3x3 Jacobian)
    grad_mag = [[[(dF1_dx[x][y][z] * (dF2_dy[x][y][z] * dF3_dz[x][y][z] - dF3_dy[x][y][z] * dF2_dz[x][y][z])
                   - dF2_dx[x][y][z] * (dF1_dy[x][y][z] * dF3_dz[x][y][z] - dF3_dy[x][y][z] * dF1_dz[x][y][z])
                   + dF3_dx[x][y][z] * (dF1_dy[x][y][z] * dF2_dz[x][y][z] - dF2_dy[x][y][z] * dF1_dz[x][y][z]))
                  for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    # 3. Divergence (Trace)
    divergence = [[dF1_dx[x][y][z] + dF2_dy[x][y][z] + dF3_dz[x][y][z]
                   for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    # 4. Curl Magnitude
    curl_x = [[dF3_dy[x][y][z] - dF2_dz[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    curl_y = [[dF1_dz[x][y][z] - dF3_dx[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    curl_z = [[dF2_dx[x][y][z] - dF1_dy[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    curl_mag = [[[(curl_x[x][y][z]**2 + curl_y[x][y][z]**2 + curl_z[x][y][z]**2)**0.5
                  for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    # 5. Helicity (curl . F)
    # F components at interior points
    F1_int = [[[F1[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    F2_int = [[[F2[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]
    F3_int = [[[F3[x][y][z] for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    helicity = [[[(curl_x[x][y][z] * F1_int[x][y][z] + curl_y[x][y][z] * F2_int[x][y][z] + curl_z[x][y][z] * F3_int[x][y][z])
                  for z in range(1, D-1)] for y in range(1, H-1)] for x in range(1, W-1)]

    return {
        'vel_mag': vel_mag,
        'grad_mag': grad_mag,
        'divergence': divergence,
        'curl_mag': curl_mag,
        'helicity': helicity
    }

def apply_mdtf(scalar_values, transfer_functions):
    """
    scalar_values: dict with keys 'vel_mag', 'grad_mag', 'divergence', 'curl_mag', 'helicity'
    transfer_functions: list of 5 functions T_i, each taking a scalar and returning (R, G, B, A)
    """
    N = 5
    keys = ['vel_mag', 'grad_mag', 'divergence', 'curl_mag', 'helicity']

    total_color = [0.0, 0.0, 0.0]
    total_alpha = 0.0

    for i, key in enumerate(keys):
        val = scalar_values[key]
        R, G, B, A = transfer_functions[i](val)

        # Weighted color average per source formula: (1/N) * sum(R_i * A_i)
        total_color[0] += R * A
        total_color[1] += G * A
        total_color[2] += B * A
        # Simple alpha average per source formula: (1/N) * sum(A_i)
        total_alpha += A

    # Normalize by N as per the explicit formula in the sources
    final_color = [c / N for c in total_color]
    final_alpha = total_alpha / N

    # Pitfall handling: If features are too dark, multiply alpha by a constant factor [S2]
    # final_alpha *= constant_factor

    return final_color, final_alpha
```

**Parameters**
*   $N$: Number of scalar magnitudes. Typically $N=5$ for this method (velocity magnitude, gradient determinant, curl magnitude, helicity, divergence) [S1, S2].
*   $M$: Dimensionality of the output vector. Typically $M=4$ (RGBA) [S2].
*   **Constant Factor:** A multiplier for the final opacity if extracted features appear too dark [S2].

**Edge Cases and Pitfalls**
*   **Computational Cost:** Full eigenanalysis of the velocity gradient tensor is computationally impractical for real-time processing of unsteady fields [S2].
*   **Opacity Darkness:** If the combined opacity results in features appearing too dark, the final opacity must be increased by multiplying it with a constant factor [S2].
*   **Boundary Conditions:** Central differencing requires neighbors [G].

## Operating characteristics
*   **Time Complexity:** Not given in the sources [G].
*   **Memory Complexity:** Not given in the sources [G].
*   **Performance:** Implemented on GPU-based 3D texture advection applications (e.g., NVIDIA GeForce FX GPU) to achieve interactive frame rates for steady and unsteady flow visualization [S2].
*   **Strengths:** Alleviates occlusion in dense 3D flow visualization by selectively rendering features [S1, S2]. Allows blending of values to extract features defined by combinations of physical quantities [S1, S2].
*   **Limitations:** Relies on the choice of 5 specific scalar properties; other features might be missed [S2]. The determinant proxy for eigenvalues may lose some directional information compared to full eigenanalysis [S2].

## Background
*   **Origin:** The method was introduced in the paper "Multi-dimensional Transfer Functions for Interactive 3D Flow Visualization" by Park, Budge, Linsen, Hamann, and Joy (2004) [S2].
*   **History:** It builds upon earlier work on dense geometric flow visualization [S1] and texture-based methods like Line Integral Convolution (LIC) and Image Based Flow Visualization (IBFV) [S2]. It addresses the limitations of geometric approaches (sparse, directed) and scalar-based texture methods (occlusion) by incorporating vector calculus properties [S2].
*   **Usage:** Used in GPU-based 3D texture advection applications for steady and unsteady flow visualization [S2].

## Sources
[S1] Dense Geometric Flow Visualization, https://doi.org/10.2312/vissym/eurovis05/021-028, fetched 2026-10-26
[S2] PDF Multi-dimensional Transfer Functions for Interactive 3D Flow Visualization, https://web.cs.ucdavis.edu/~hamann/ParkBudgeLinsenHamannJoy2004.pdf, fetched 2026-10-27
