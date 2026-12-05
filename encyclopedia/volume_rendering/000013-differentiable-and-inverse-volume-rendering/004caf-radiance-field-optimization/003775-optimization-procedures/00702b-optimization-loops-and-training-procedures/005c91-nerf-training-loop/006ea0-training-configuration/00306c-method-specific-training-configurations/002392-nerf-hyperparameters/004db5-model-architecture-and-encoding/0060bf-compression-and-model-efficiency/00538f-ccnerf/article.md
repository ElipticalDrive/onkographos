# CCNeRF

Also called: Compressible-Composable NeRF, Rank-residual Decomposition NeRF

## Overview
CCNeRF is a neural field representation that enables efficient compression and composition of 3D scenes by learning a hybrid tensor rank decomposition of the scene without using neural networks for rendering [S1]. Unlike NeRF variants that rely on a shared MLP renderer (e.g., NSVF) or hybrid tensor-MLP approaches (e.g., TensoRF), CCNeRF models the field exclusively with tensor rank decomposition, preserving low-rank approximation properties to allow dynamic model size adjustment via rank truncation and arbitrary composition via rank concatenation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of 2D images with known camera poses $(o, d)$ and a target rank configuration (ratio of vector- to matrix-based components).
*   **Output:** A compressed, composable 3D scene representation consisting of decomposed rank components and a weight matrix, capable of rendering images via volume rendering.

**Data Structures:**
The model structure consists of two main parts [S1]:
1.  **Rank Weights Matrix ($W$):** A matrix storing weights for different feature channels. If the total rank is $R$, and the decomposition uses $R_{vec}$ vector components and $R_{mat}$ matrix components, the weight matrix maps these components to the output density and color.
2.  **Decomposed Rank Components:** A set of factors describing the 3D geometry and appearance. These are either:
    *   **Vector-based (CP):** Corresponding to CANDECOMP/PARAFAC decomposition.
    *   **Matrix-based (Triple Plane):** A less compact variant using plane factors.
    The ratio of vector- to matrix-based components is controllable to trade off between model size and performance.

**Method Steps:**

1.  **Scene Representation (Rank-Residual Learning):**
    The 3D scene is modeled as a 4D feature volume. Instead of standard tensor decomposition, CCNeRF employs a rank-residual learning strategy. This encourages lower ranks to preserve more important information of the whole scene. The scene function $f(x, d)$ is approximated by summing contributions from rank components.

2.  **Querying a 3D Coordinate:**
    To evaluate the scene at a 3D coordinate $x$ and viewing direction $d$:
    1.  Project the coordinate $x$ to the decomposed vectors or matrices. For a CP component, this involves computing the dot product of $x$ with the factor vectors. For a triple-plane component, this involves interpolating values from the factor planes.
    2.  Perform weighted interpolation using the stored rank weights $W$ [S1]. The output is the volume density $\sigma$ and color $c$.

3.  **Volume Rendering:**
    Given a ray $r$ originating at $o$ with direction $d$, sample points $x_i = o + t_i d$. Compute density $\sigma_i$ and color $c_i$ using the query method. Render the pixel color $\hat{C}(r)$ using the standard volume rendering equation [S1]:
    $$ \hat{C}(r) = \sum_i T_i \alpha_i c_i $$
    where:
    *   $T_i = \prod_{j<i} (1 - \alpha_j)$ is the accumulated transmittance.
    *   $\alpha_i = 1 - \exp(-\sigma_i \delta_i)$ is the opacity of the $i$-th sample.
    *   $\delta_i = t_{i+1} - t_i$ is the distance between samples.

4.  **Compression (Rank Truncation):**
    Model size is dynamically adjusted by rank truncation. An empirical sort-and-truncate strategy is used to achieve near-optimal low-rank approximation at any targeted rank [S1].
    *   **Strategy:** Ranks are sorted based on their contribution (energy) to the scene. The top $R'$ ranks are kept, and the rest are discarded.
    *   **Result:** This allows trade-off between model size and rendering quality without retraining. Lower ranks preserve primary information due to the rank-residual learning strategy [S1].
    *   **Note:** Standard truncated Higher-Order SVD (HOSVD) does not hold the optimal property of truncated SVD, but yields a quasi-optimal solution sufficient for practical use [S1].

5.  **Composition:**
    Different models are composed by concatenating their rank components along the rank dimension [S1].
    *   **Process:** If Model A has rank components $U_A$ and Model B has $U_B$, the composed model uses $[U_A || U_B]$.
    *   **Transformation:** A transformation matrix is recorded for each object to control its position and orientation in the scene. The coordinate $x$ is transformed before querying the specific object's rank components.
    *   **Compression of Composed Scenes:** The growth of storage cost in a composed scene can be mitigated by compressing (truncating) the unimportant objects within the composed scene [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

class CCNeRF:
    def __init__(self, rank_weights, cp_factors, vm_factors, rank_threshold=None):
        """
        Initialize CCNeRF model.
        
        Args:
            rank_weights (np.ndarray): Matrix of weights for rank components. Shape: (num_components, output_dim).
            cp_factors (list): List of CP factor vectors. Each element is a vector for one dimension (x, y, z).
            vm_factors (list): List of VM factor matrices (planes). Each element is a matrix for one dimension.
            rank_threshold (float, optional): Threshold for rank truncation. If None, use all ranks.
        """
        self.rank_weights = rank_weights
        self.cp_factors = cp_factors
        self.vm_factors = vm_factors
        self.rank_threshold = rank_threshold
        
        # Apply truncation if threshold is provided
        if self.rank_threshold is not None:
            self._apply_rank_truncation()

    def _apply_rank_truncation(self):
        """
        Apply empirical sort-and-truncate strategy to compress the model.
        """
        # Calculate energy/contribution of each rank component
        # Note: Exact sorting metric is not specified in sources, assumed to be based on weight magnitude or reconstruction error
        # [G] Assuming energy is proportional to the L2 norm of the weighted contribution
        energies = np.linalg.norm(self.rank_weights, axis=1)
        
        # Sort ranks by energy in descending order
        sorted_indices = np.argsort(energies)[::-1]
        
        # Determine number of ranks to keep based on threshold or fixed count
        # [G] The source mentions "targeted rank" but does not specify if it's a count or energy threshold.
        # We assume a fixed number of top ranks is kept for simplicity, or a cumulative energy threshold.
        # Here we keep the top K ranks where K is derived from rank_threshold if it represents a ratio,
        # or a fixed count if it represents a count. Let's assume it's a count for implementation clarity.
        # If rank_threshold is a ratio (0.0 to 1.0), we keep that fraction of ranks.
        
        total_ranks = len(energies)
        if isinstance(self.rank_threshold, float) and 0.0 < self.rank_threshold <= 1.0:
            num_kept = int(total_ranks * self.rank_threshold)
        else:
            # Default: keep all if threshold is not a valid ratio
            num_kept = total_ranks
            
        # Select top ranks
        keep_indices = sorted_indices[:num_kept]
        
        # Update model components
        self.rank_weights = self.rank_weights[keep_indices]
        # Update factors corresponding to kept ranks
        # [G] The exact mapping of ranks to factors depends on the hybrid structure.
        # Assuming factors are stored in the same order as weights.
        self.cp_factors = [f[keep_indices] if f.ndim > 1 else f for f in self.cp_factors]
        self.vm_factors = [f[keep_indices] if f.ndim > 1 else f for f in self.vm_factors]

    def query(self, x, d):
        """
        Query the scene at 3D coordinate x and viewing direction d.
        
        Args:
            x (np.ndarray): 3D coordinate (x, y, z).
            d (np.ndarray): Viewing direction (theta, phi) or (dx, dy, dz).
            
        Returns:
            sigma (float): Volume density.
            c (np.ndarray): Color (r, g, b).
        """
        # Project coordinate to decomposed vectors/matrices
        # [G] Implementation detail: Compute contributions from CP and VM factors
        cp_contributions = []
        for factor in self.cp_factors:
            # CP: dot product of x with factor vectors
            # factor is a vector for each dimension
            # [G] Assuming factor is a matrix where rows are dimensions and cols are ranks
            # Or a list of vectors. Let's assume factor is (3, R)
            contrib = np.dot(x, factor)
            cp_contributions.append(contrib)
            
        vm_contributions = []
        for factor in self.vm_factors:
            # VM: Interpolate from planes
            # [G] Assuming factor is a plane (H, W) or (D, H, W)
            # Interpolation logic depends on grid resolution.
            # For simplicity, assume linear interpolation from grid values
            # This is a placeholder for the actual interpolation routine
            contrib = self._interpolate_vm(x, factor)
            vm_contributions.append(contrib)
            
        # Combine contributions
        # [G] The exact combination formula is not specified, but typically it's a sum or product
        # Let's assume a weighted sum of contributions
        all_contributions = np.concatenate(cp_contributions + vm_contributions)
        
        # Weighted interpolation using rank weights
        # rank_weights shape: (R, output_dim)
        # all_contributions shape: (R,)
        output = np.dot(all_contributions, self.rank_weights)
        
        # Split output into sigma and c
        # [G] Assuming first element is sigma, next 3 are color
        sigma = output[0]
        c = output[1:4]
        
        return sigma, c

    def _interpolate_vm(self, x, factor):
        """
        Interpolate value from VM factor plane at coordinate x.
        """
        # [G] Placeholder for actual interpolation logic
        # Assuming factor is a 3D grid (D, H, W)
        # Normalize x to [0, 1]
        x_norm = (x + 1.0) / 2.0
        # Trilinear interpolation
        # This is a simplified implementation
        return np.interp(x_norm[0], np.linspace(0, 1, factor.shape[0]), factor[:, 0, 0]) # Simplified

    def render(self, ray_o, ray_d, num_samples):
        """
        Render a ray using volume rendering.
        
        Args:
            ray_o (np.ndarray): Ray origin.
            ray_d (np.ndarray): Ray direction.
            num_samples (int): Number of samples along the ray.
            
        Returns:
            color (np.ndarray): Rendered color.
        """
        # Sample points along the ray
        t_vals = np.linspace(0, 1, num_samples)
        x_vals = ray_o + ray_d * t_vals
        
        sigma_vals = []
        c_vals = []
        
        for x in x_vals:
            sigma, c = self.query(x, ray_d)
            sigma_vals.append(sigma)
            c_vals.append(c)
            
        sigma_vals = np.array(sigma_vals)
        c_vals = np.array(c_vals)
        
        # Compute delta distances
        # [G] Assuming uniform sampling for simplicity
        delta = 1.0 / num_samples
        
        # Compute opacity
        alpha = 1.0 - np.exp(-sigma_vals * delta)
        
        # Compute transmittance
        T = np.cumprod(1.0 - alpha)
        T = np.concatenate([[1.0], T[:-1]])
        
        # Compute color
        weights = T * alpha
        color = np.sum(weights[:, np.newaxis] * c_vals, axis=0)
        
        return color

    def compose(self, other_model, transform_matrix):
        """
        Compose another CCNeRF model into this one.
        
        Args:
            other_model (CCNeRF): The model to compose.
            transform_matrix (np.ndarray): 4x4 transformation matrix for the other model.
            
        Returns:
            CCNeRF: The composed model.
        """
        # Concatenate rank components along the rank dimension
        # [G] Assuming factors are stored in a way that allows concatenation
        new_cp_factors = [np.concatenate([self.cp_factors[i], other_model.cp_factors[i]], axis=1) for i in range(len(self.cp_factors))]
        new_vm_factors = [np.concatenate([self.vm_factors[i], other_model.vm_factors[i]], axis=1) for i in range(len(self.vm_factors))]
        new_rank_weights = np.concatenate([self.rank_weights, other_model.rank_weights], axis=0)
        
        composed_model = CCNeRF(new_rank_weights, new_cp_factors, new_vm_factors)
        composed_model.transform_matrix = transform_matrix
        
        return composed_model
```

**Parameters:**
*   **Rank Truncation:** The number of components kept in the decomposition determines the model size and detail level. Lower ranks preserve primary information due to rank-residual learning [S1].
*   **Ratio of Vector- to Matrix-based Components:** Controllable to trade off between model size and performance [S1].

**Edge Cases and Pitfalls:**
*   **Truncated HOSVD Optimality:** Standard truncated Higher-Order SVD (HOSVD) does not hold the optimal property of truncated SVD, but yields a quasi-optimal solution sufficient for practical use [S1].
*   **Precision:** Not given in the sources.
*   **Boundaries:** Not given in the sources.
*   **Degenerate Input:** Not given in the sources.

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Determined by the number of rank components. Compression reduces memory usage by truncating low-energy ranks [S1].
*   **Measured Performance:** Not given in the sources.
*   **Scaling:** Not given in the sources.
*   **Strengths:**
    *   Enables efficient manipulation (compression and composition) of 3D scenes without using neural networks for rendering [S1].
    *   Dynamic adjustment of model size via rank truncation without retraining [S1].
    *   Arbitrary composition of different models by concatenating rank components [S1].
*   **Limitations:**
    *   Standard truncated HOSVD is only quasi-optimal [S1].
    *   Model size and rendering quality trade-off depends on the effectiveness of rank-residual learning [S1].
*   **When to use:** When compression and composition of NeRF models are required without the overhead of MLP renderers [S1].
*   **When not to use:** When high-fidelity rendering is critical and the quasi-optimal nature of truncated HOSVD is insufficient [S1].

## Background
*   **Origin:** CCNeRF was proposed by Jiaxiang Tang, Xiaokang Chen, Jingbo Wang, and Gang Zeng from Peking University and Chinese University of Hong Kong [S1].
*   **Paper:** "Compressible-Composable NeRF via Rank-residual Decomposition" (arXiv:2205.14870v2, 11 Oct 2022) [S1].
*   **History and Development:** The method addresses the difficulty of manipulating implicit NeRF representations, which are often restricted by shared renderer networks or suffer from large model sizes [S1]. It builds on the low-rank approximation property of SVD and tensor decomposition techniques [S1].
*   **Usage:** Used for photo-realistic rendering and manipulation of 3D scenes, particularly where compression and composition are needed [S1].

## Sources
[S1] Compressible-Composable NeRF Via Rank-Residual Decomposition, https://doi.org/10.52202/068431-1076, fetched 2026-10-26
