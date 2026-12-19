# Multivariate Gradient Magnitude

Also called: L2 norm of G, ||G|| measure

## Overview
Multivariate Gradient Magnitude provides a scalar measure of local change in multidimensional volume data (e.g., RGB color or meteorological fields) by computing the L2 norm of the structure tensor $G$ [S1, S3]. It solves the problem that gradient estimation is not well-defined for multivalued fields, unlike scalar datasets [S1][S4, unofficial]. By capturing the total amount of local change across all data components, it serves as an additional axis in multidimensional transfer functions, allowing features like air mass fronts or material boundaries to be isolated based on their rate of change rather than just their absolute values [S1][S2, book][S3]. It is distinguished from scalar gradient magnitude by its rotational invariance and its ability to handle multiple data channels simultaneously [S2, book][S3].

## How it works
**Inputs and Outputs:**
- **Input:** A multivariate 3D field $\mathbf{f}(x,y,z)$ with $m$ data channels per sample, where each sample is a vector in $\mathbb{R}^m$ [S1][S4, unofficial].
- **Output:** A scalar volume where each voxel contains the multivariate gradient magnitude $\|\mathbf{G}\|_2$ [S2, book][S3].

**Data Structures:**
- **Input Field:** A 3D array of size $D_x \times D_y \times D_z$, where each element is a vector of $m$ floats [S1][S4, unofficial].
- **Jacobian Matrix ($D\mathbf{f}$):** An $m \times 3$ matrix where rows correspond to data components $f_1 \dots f_m$ and columns correspond to spatial derivatives $\partial/\partial x, \partial/\partial y, \partial/\partial z$ [S2, book][S3].
- **Structure Tensor ($\mathbf{G}$):** A $3 \times 3$ symmetric matrix at each voxel [S2, book][S3].
- **Output Scalar Field:** A 3D array of size $D_x \times D_y \times D_z$ containing the computed magnitude [S2, book][S3].

**Parameters:**
- **Channel Weights ($w_i$):** Heuristic weights for each channel $i=1 \dots m$ [S1][S4, unofficial].
  - Default heuristic: $w_i = \frac{1}{\max(\Phi_i) - \min(\Phi_i)}$ [S1][S4, unofficial].
  - Alternative: Normalize each channel to $[0, 1]$ before derivative calculation [S2, book][S3].
- **Derivative Kernel:** Central differences for interior voxels, forward/backward differences for boundaries [G].

**Numbered Steps:**
1. **Preprocessing (Normalization/Weighting):**
   - If using the heuristic weight method, compute the dynamic range for each channel $i$: $R_i = \max(\Phi_i) - \min(\Phi_i)$ [S1].
   - Compute weights: $w_i = 1/R_i$ [S1][S4, unofficial].
   - If using normalization, scale each channel $f_i$ to $[0, 1]$ [S2, book][S3].
   - *Note:* The heuristic assumes equal influence of channels and no outliers; domain knowledge may be required to adjust weights [S1][S4, unofficial].
2. **Compute Jacobian ($D\mathbf{f}$):**
   - For each voxel $(x,y,z)$, compute the partial derivatives for each of the $m$ channels with respect to $x, y, z$ [S3].
   - Construct the $m \times 3$ Jacobian matrix $D\mathbf{f}$:
     $$ D\mathbf{f} = \begin{bmatrix} \frac{\partial f_1}{\partial x} & \frac{\partial f_1}{\partial y} & \frac{\partial f_1}{\partial z} \\ \frac{\partial f_2}{\partial x} & \frac{\partial f_2}{\partial y} & \frac{\partial f_2}{\partial z} \\ \vdots & \vdots & \vdots \\ \frac{\partial f_m}{\partial x} & \frac{\partial f_m}{\partial y} & \frac{\partial f_m}{\partial z} \end{bmatrix} $$
   - Multiply each data channel’s derivative by its weight constant $w_i$, which corresponds to scaling the $i$-th row of $D\mathbf{f}$ by $w_i$ [S1][S4, unofficial]. This is equivalent to pre-multiplying $D\mathbf{f}$ by a diagonal scale matrix $W$ where $W_{ii} = w_i$ [S1].
3. **Compute Structure Tensor ($\mathbf{G}$):**
   - Calculate the $3 \times 3$ structure tensor $\mathbf{G}$ by matrix multiplication:
     $$ \mathbf{G} = (D\mathbf{f})^T D\mathbf{f} $$
   - $\mathbf{G}$ is symmetric and positive semi-definite [S2, book][S3].
4. **Compute Gradient Magnitude ($\|\mathbf{G}\|_2$):**
   - Compute the L2 norm of the matrix $\mathbf{G}$:
     $$ \|\mathbf{G}\|_2 = \sqrt{\sum_{i=1}^{3} \sum_{j=1}^{3} G_{ij}^2} $$
   - This is equivalent to the square root of the sum of the squares of the three eigenvalues of $\mathbf{G}$ [S2, book][S3].
   - Store this scalar value in the output volume at $(x,y,z)$ [G].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def compute_multivariate_gradient_magnitude(volume, weights=None):
    """
    Computes the multivariate gradient magnitude for a multivariate volume.
    
    Args:
        volume: numpy array of shape (Dx, Dy, Dz, m) containing the multivariate data.
        weights: list of m weights for each channel. If None, uses heuristic based on dynamic range.
        
    Returns:
        gradient_magnitude: numpy array of shape (Dx, Dy, Dz) containing the L2 norm of G.
    """
    Dx, Dy, Dz, m = volume.shape
    
    # Step 1: Preprocessing
    if weights is None:
        # Heuristic: reciprocal of dynamic range
        min_vals = np.min(volume, axis=(0, 1, 2))
        max_vals = np.max(volume, axis=(0, 1, 2))
        ranges = max_vals - min_vals
        # Guard against zero range
        ranges[ranges == 0] = 1.0
        weights = 1.0 / ranges
    
    # Apply weights to the volume data
    # weights shape: (m,), volume shape: (Dx, Dy, Dz, m)
    weighted_volume = volume * weights[np.newaxis, np.newaxis, np.newaxis, :]
    
    # Step 2: Compute Jacobian (Partial Derivatives)
    # Using central differences for interior, forward/backward for boundaries
    # Derivatives for each channel
    df_dx = np.zeros((Dx, Dy, Dz, m))
    df_dy = np.zeros((Dx, Dy, Dz, m))
    df_dz = np.zeros((Dx, Dy, Dz, m))
    
    # Central differences
    df_dx[:, :, 1:-1, :] = (weighted_volume[:, :, 2:, :] - weighted_volume[:, :, :-2, :]) / 2.0
    df_dy[:, 1:-1, :, :] = (weighted_volume[:, 2:, :, :] - weighted_volume[:, :-2, :, :]) / 2.0
    df_dz[1:-1, :, :, :] = (weighted_volume[2:, :, :, :] - weighted_volume[:-2, :, :, :]) / 2.0
    
    # Boundary handling (forward/backward differences)
    df_dx[:, :, 0, :] = weighted_volume[:, :, 1, :] - weighted_volume[:, :, 0, :]
    df_dx[:, :, -1, :] = weighted_volume[:, :, -1, :] - weighted_volume[:, :, -2, :]
    df_dy[:, 0, :, :] = weighted_volume[:, 1, :, :] - weighted_volume[:, 0, :, :]
    df_dy[:, -1, :, :] = weighted_volume[:, -1, :, :] - weighted_volume[:, -2, :, :]
    df_dz[0, :, :, :] = weighted_volume[1, :, :, :] - weighted_volume[0, :, :, :]
    df_dz[-1, :, :, :] = weighted_volume[-1, :, :, :] - weighted_volume[-2, :, :, :]
    
    # Stack Jacobian: shape (Dx, Dy, Dz, m, 3)
    # Columns correspond to x, y, z derivatives
    jacobian = np.stack([df_dx, df_dy, df_dz], axis=-1)
    
    # Step 3: Compute Structure Tensor G
    # G = (Df)^T Df
    # For each voxel, jacobian is (m, 3). We need (3, m) @ (m, 3) -> (3, 3)
    # Using einsum for efficiency: G_ijk = sum_l (Df_il * Df_jl)
    # jacobian shape: (Dx, Dy, Dz, m, 3)
    # We want G shape: (Dx, Dy, Dz, 3, 3)
    
    # Transpose last two dims to get (Dx, Dy, Dz, 3, m)
    jacobian_T = np.transpose(jacobian, (0, 1, 2, 4, 3))
    
    # Matrix multiplication: (3, m) @ (m, 3) -> (3, 3)
    # einsum('...im,...jm->...ij') computes G_ij = sum_k Df_ik * Df_jk
    G = np.einsum('...im,...jm->...ij', jacobian, jacobian)
    
    # Step 4: Compute L2 Norm of G
    # Sum of squares of all 9 elements of G
    G_sq_sum = np.sum(G**2, axis=-1) # Sum over last two dims (3,3)
    gradient_magnitude = np.sqrt(G_sq_sum)
    
    return gradient_magnitude
```

**Edge Cases and Pitfalls:**
- **Dynamic Range Dominance:** Channels with high dynamic range can dominate the derivative calculation if not weighted [S4, unofficial]. The heuristic weight $w_i = 1/(\max - \min)$ prevents this but assumes equal influence and no outliers [S1][S4, unofficial].
- **Outliers:** The heuristic is sensitive to outliers; domain-specific knowledge may be required to adjust weights [S1][S4, unofficial].
- **Boundary Conditions:** Derivative estimation at volume boundaries requires care (e.g., forward/backward differences) to avoid artifacts [G].
- **Gradient Direction Ambiguity:** Unlike scalar gradients, multivariate gradients do not provide an absolute direction; the eigenvector corresponding to the largest eigenvalue can flip direction in local neighborhoods [S4, unofficial]. Therefore, atmospheric lighting is preferred over surface-normal-based lighting for visualization [S4, unofficial].

## Subtopics

### [Multidimensional Transfer Function for Multivariate Data](9004-multidimensional-transfer-function-for-multivariate-data.md)
Generalizes gradient-based edge detection by incorporating this measure as an additional axis in a multidimensional transfer function, allowing isolation of features indistinguishable in single-variable spaces.

## Operating characteristics
- **Time Complexity:** $O(D_x D_y D_z \cdot m)$ for derivative computation and $O(D_x D_y D_z)$ for tensor norm calculation [G]. The dominant cost is the derivative estimation across $m$ channels [G].
- **Memory Complexity:** $O(D_x D_y D_z \cdot m)$ for input and intermediate Jacobian storage [G]. The output is $O(D_x D_y D_z)$ [G].
- **Performance:** Computationally more expensive than scalar gradient magnitude due to the $m \times 3$ Jacobian and $3 \times 3$ tensor operations per voxel [S2, book][S3].
- **Strengths:** Rotationally invariant measure of local change; effective for visualizing interfaces in multivariate data (e.g., weather fronts, RGB color boundaries) [S2, book][S3][S4, unofficial].
- **Limitations:** Sensitive to channel scaling; requires careful weighting or normalization; does not provide a unique surface normal for lighting, limiting its use in traditional Phong shading [S4, unofficial].
- **When to Use:** When visualizing multivariate data where features are defined by changes in multiple components simultaneously (e.g., temperature/humidity fronts, RGB color edges) [S1, S3][S4, unofficial].
- **When Not to Use:** For scalar data, where standard gradient magnitude is simpler and well-defined [S1][S4, unofficial].

## Background
The method originates from color image edge detection techniques, adapted for volume rendering of multivariate data [S1][S2, book][S4, unofficial]. It was introduced in the context of multidimensional transfer functions for interactive volume rendering, specifically to handle data like the Visible Male RGB dataset and meteorological simulations [S2, book][S3]. The formulation is based on the structure tensor from computer vision, where it is used to analyze local contrast in directions [S2, book][S3]. The specific application to volume rendering and the use of the L2 norm of the structure tensor as a transfer function axis were detailed in works by Kniss, Hansen, and others around 2002-2005 [S1][S2, book][S3][S4, unofficial].

## Sources
[S1] Volume Rendering Multivariate Data to Visualize Meteorological Simulations: A Case Study, https://doi.org/10.2312/vissym/vissym02/189-194, fetched 2026-10-26
[S2] PDF 9 Multi-Dimensional Transfer Functions for Volume Rendering, https://people.cs.uchicago.edu/~glk/pubs/pdf/Kniss-MultidimensionalTransferFunctions-VH-2005.pdf, fetched 2026-10-27 (book)
[S3] Multidimensional Transfer Functions for Interactive Volume ..., https://www.academia.edu/5403340/Multidimensional_Transfer_Functions_for_Interactive_Volume_Rendering, fetched 2026-11-01
[S4] Volume rendering multivariate data to visualize meteorological ..., https://www.researchgate.net/publication/262237652_Volume_rendering_multivariate_data_to_visualize_meteorological_simulations_a_case_study, fetched 2026-10-29 (unofficial)
