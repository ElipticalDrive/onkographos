# Vector-Matrix (VM) Decomposition

Also called: Tensor Decomposition, VM Decomposition

## Overview
Vector-Matrix (VM) Decomposition is a tensor factorization technique that relaxes the low-rank constraints for two modes of a tensor by factorizing it into compact vector and matrix factors [S2][S4, S5, unofficial]. It solves the problem of high memory footprint and slow reconstruction associated with explicit voxel grids or pure vector-based Canonical Polyadic (CP) decomposition in 3D scene representation [S2][S4, unofficial]. Unlike CP decomposition, which uses a sum of outer products of pure vectors, VM uses a sum of vector-matrix outer products, allowing each component to express more complex tensor data of higher ranks [S2][S4, S5, unofficial]. This significantly reduces the required number of components compared to CP, while maintaining a lower memory complexity than dense grids [S2][S4, S5, unofficial]. It builds on [CP Decomposition](2255-cp-decomposition.md) and is a special case of Block Term Decomposition (BTD) [S2][S4, S5, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A 3D tensor $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$ representing scene features (e.g., density and appearance features in a radiance field) [S1, S2][S4, S5, unofficial].
*   **Output:** A set of low-rank factor matrices and vectors: $\{\mathbf{v}_r^1, \mathbf{M}_r^{2,3}\}_{r=1}^{R_1}$, $\{\mathbf{v}_r^2, \mathbf{M}_r^{1,3}\}_{r=1}^{R_2}$, and $\{\mathbf{v}_r^3, \mathbf{M}_r^{1,2}\}_{r=1}^{R_3}$ [S1, S2][S4, S5, unofficial].

**Data Structures:**
The tensor is stored as three sets of factors:
1.  **Mode 1 Factors:** $R_1$ vectors $\mathbf{v}_r^1 \in \mathbb{R}^I$ and $R_1$ matrices $\mathbf{M}_r^{2,3} \in \mathbb{R}^{J \times K}$ [S4, unofficial].
2.  **Mode 2 Factors:** $R_2$ vectors $\mathbf{v}_r^2 \in \mathbb{R}^J$ and $R_2$ matrices $\mathbf{M}_r^{1,3} \in \mathbb{R}^{I \times K}$ [S4, unofficial].
3.  **Mode 3 Factors:** $R_3$ vectors $\mathbf{v}_r^3 \in \mathbb{R}^K$ and $R_3$ matrices $\mathbf{M}_r^{1,2} \in \mathbb{R}^{I \times J}$ [S4, unofficial].

**Parameters:**
*   $R_1, R_2, R_3$: The number of components for each mode combination. They can be set differently depending on the complexity of each mode [S4, S5, unofficial]. In scene modeling where complexity is assumed equal along axes, $R_1 = R_2 = R_3 = R$ is typically adopted [S2][S4, S5, unofficial]. A typical value for $R$ in TensoRF is 48 [S1].

**Formulas:**
The tensor $\mathcal{T}$ is reconstructed as the sum of vector-matrix outer products:
$$
\mathcal{T} = \sum_{r=1}^{R_1} \mathbf{v}_r^1 \circ \mathbf{M}_r^{2,3} + \sum_{r=1}^{R_2} \mathbf{v}_r^2 \circ \mathbf{M}_r^{1,3} + \sum_{r=1}^{R_3} \mathbf{v}_r^3 \circ \mathbf{M}_r^{1,2}
$$
where $\circ$ denotes the outer product [S1, S2][S4, S5, unofficial].

For scene modeling with XYZ axes, this is often written as:
$$
\mathcal{T} = \sum_{r=1}^R \mathbf{v}_r^X \circ \mathbf{M}_r^{Y,Z} + \mathbf{v}_r^Y \circ \mathbf{M}_r^{X,Z} + \mathbf{v}_r^Z \circ \mathbf{M}_r^{X,Y}
$$
where $\mathbf{v}_r^X \in \mathbb{R}^I$, $\mathbf{M}_r^{Y,Z} \in \mathbb{R}^{J \times K}$, etc. [S2][S4, S5, unofficial].

The element $\mathcal{T}_{ijk}$ is computed as:
$$
\mathcal{T}_{ijk} = \sum_{r=1}^R \sum_{m \in \{X,Y,Z\}} \mathcal{A}_{r,ijk}^m
$$
where:
*   $\mathcal{A}_{r,ijk}^X = v_{r,i}^X M_{r,jk}^{YZ}$ [S4, unofficial]
*   $\mathcal{A}_{r,ijk}^Y = v_{r,j}^Y M_{r,ik}^{XZ}$ [S4, unofficial]
*   $\mathcal{A}_{r,ijk}^Z = v_{r,k}^Z M_{r,ij}^{XY}$ [S4, unofficial]
[S2][S4, S5, unofficial].

**Pseudocode:**
The following Python-like pseudocode demonstrates the reconstruction of a tensor element $\mathcal{T}_{ijk}$ given the factors [G]. It assumes the factors are stored in lists and accessed by index [G].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def vm_decompose_reconstruct(vectors, matrices, i, j, k, R):
    """
    Reconstructs the value of a tensor element at indices (i, j, k)
    using Vector-Matrix decomposition factors.

    Args:
        vectors: A list of 3 lists.
                 vectors[0] contains R vectors v^X (size I)
                 vectors[1] contains R vectors v^Y (size J)
                 vectors[2] contains R vectors v^Z (size K)
        matrices: A list of 3 lists.
                  matrices[0] contains R matrices M^{YZ} (size J x K)
                  matrices[1] contains R matrices M^{XZ} (size I x K)
                  matrices[2] contains R matrices M^{XY} (size I x J)
        i, j, k: Integer indices for the tensor element.
        R: Number of components (length of vectors[m] and matrices[m]).

    Returns:
        The scalar value of the tensor at (i, j, k).
    """
    total_sum = 0.0
    
    # Sum over all components r
    for r in range(R):
        component_sum = 0.0
        
        # Term 1: v^X_r (i) * M^{YZ}_r (j, k)
        # v^X_r is vectors[0][r], M^{YZ}_r is matrices[0][r]
        v_x = vectors[0][r][i]
        m_yz = matrices[0][r][j][k]
        component_sum += v_x * m_yz
        
        # Term 2: v^Y_r (j) * M^{XZ}_r (i, k)
        # v^Y_r is vectors[1][r], M^{XZ}_r is matrices[1][r]
        v_y = vectors[1][r][j]
        m_xz = matrices[1][r][i][k]
        component_sum += v_y * m_xz
        
        # Term 3: v^Z_r (k) * M^{XY}_r (i, j)
        # v^Z_r is vectors[2][r], M^{XY}_r is matrices[2][r]
        v_z = vectors[2][r][k]
        m_xy = matrices[2][r][i][j]
        component_sum += v_z * m_xy
        
        total_sum += component_sum
        
    return total_sum
```

**Edge Cases and Pitfalls:**
*   **Interpolation:** Since the tensor represents a continuous field, trilinear interpolation is used on the vector and matrix factors during rendering to sample values at arbitrary coordinates [S2][S4, unofficial].
*   **Feature Decoding:** VM decomposition does not store density and color directly but features that are decoded by an MLP [S1, S3]. The appearance values are concatenated and multiplied by an appearance matrix before being sent to a decoding function [S3].
*   **Rank Selection:** Choosing $R_1, R_2, R_3$ affects the trade-off between model size and expressivity [S4, S5, unofficial]. If set too low, the model may underfit complex scenes; if too high, it increases memory and computation [G].

## Subtopics

### [Decomposed Low-Rank Tensor (VM-Decomposition)](7116-decomposed-low-rank-tensor-vm-decomposition.md)
Decomposed Low-Rank Tensor (VM-Decomposition) is a scene representation method that factorizes the spatial dimensions of a 4D feature tensor into compact vector and matrix factors to reduce memory footprint and accelerate training. It builds on [Vector-Matrix (VM) Decomposition](3452-vector-matrix-vm-decomposition.md) by explicitly handling the feature dimension through characteristic components, allowing the storage of features decoded by an MLP rather than direct color values. Unlike CP-decomposition which uses only vectors, VM-decomposition relaxes low-rank constraints for two modes of the tensor, acting as a special case of Block Term Decomposition.

### [Triple Plane (TP) Decomposition](13332-triple-plane-tp-decomposition.md)
Triple Plane (TP) Decomposition is a tensor factorization method for 3D scene representation that replaces the 1D vectors of standard Canonical Polyadic (CP) decomposition with 2D factor matrices (planes). It solves the problem of high computational cost and poor representation quality associated with the extremely high ranks required by vector-based CP decomposition for complex scenes. Unlike its sibling [Decomposed Low-Rank Tensor (VM-Decomposition)](7116-decomposed-low-rank-tensor-vm-decomposition.md), which relaxes low-rank constraints for specific modes, TP decomposition adopts 2D structures across all three spatial axes to trade storage compactness for computational efficiency and improved quality at lower ranks. A hybrid variant (HY) further allows selecting vector- or matrix-based decomposition independently for each rank.

### Balanced Spherical Feature Grid Decomposition
Balanced Spherical Feature Grid Decomposition applies VM decomposition to the density feature grid $G_\sigma$ and appearance feature grid $G_a$, which are composed of two overset tensors (Yin and Yang) [S6]. The appearance grid $G_a$ is a 4D tensor $\mathbb{R}^{2N_y^r \times N_y^\theta \times N_y^\phi \times C}$ [S6]. For the appearance feature mode ($C$), only vector components $b$ are assigned instead of matrix components [S6]. The decomposition for the Yin part of the appearance grid is:
$$
G_a^y = \sum_{n=1}^{N_a} \mathbf{v}_{a,n}^{y,R} \otimes \mathbf{M}_{a,n}^{y,\Theta\Phi} \otimes \mathbf{b}_{3n-2}^y + \mathbf{v}_{a,n}^{y,\Theta} \otimes \mathbf{M}_{a,n}^{y,\Phi R} \otimes \mathbf{b}_{3n-1}^y + \mathbf{v}_{a,n}^{y,\Phi} \otimes \mathbf{M}_{a,n}^{y,R\Theta} \otimes \mathbf{b}_{3n}^y = \sum_{n=1}^{N_a} \mathcal{A}_{a,n}^{y,R} \otimes \mathbf{b}_{3n-2}^y + \mathcal{A}_{a,n}^{y,\Theta} \otimes \mathbf{b}_{3n-1}^y + \mathcal{A}_{a,n}^{y,\Phi} \otimes \mathbf{b}_{3n}^y
$$
where $B \in \mathbb{R}^{C \times 6N_a}$ is a matrix obtained by stacking all $b^y$ s columnwise [S6]. The number of decomposed components for the density grid, $N_\sigma$, is typically 16 [S6].

### Hybrid (HY) Decomposition
Hybrid (HY) Decomposition is a decomposition strategy that combines vector-based CP and matrix-based TP (Triple Plane) decompositions, allowing flexible adjustment of the ratio between them to trade off between model size and performance [S7]. It uses $R_{vec}$ for the number of ranks using vector-based decomposition and $R_{mat}$ for the number of ranks using matrix-based (TP) decomposition [S7].

## Operating characteristics
**Time and Memory Complexity:**
*   **Memory:** VM decomposition reduces space complexity from $O(N^3)$ (dense grid) to $O(N^2)$ [S2, S3][S4, S5, unofficial].
*   **Reconstruction Time:** TensoRF with VM decomposition achieves reconstruction in less than 10 minutes, which is about 100x faster than NeRF [S2, S3][S4, S5, unofficial].

**Measured Performance:**
*   **Model Size:** TensoRF with VM decomposition retains a compact model size of less than 75 MB [S2, S3][S4, S5, unofficial].
*   **Quality:** It outperforms previous state-of-the-art methods in rendering quality [S2][S4, S5, unofficial].

**Strengths and Limitations:**
*   **Strengths:** Significantly faster reconstruction and lower memory footprint compared to dense grids and NeRF. Better rendering quality than CP decomposition due to higher expressivity per component [S2][S4, S5, unofficial].
*   **Limitations:** Increases model size per component compared to pure vector-based factorization in CP [S2][S4, S5, unofficial]. Requires careful selection of rank parameters $R_1, R_2, R_3$ [S4, S5, unofficial].

**When to Use:**
*   Use when high-quality novel view synthesis is required with fast reconstruction times and limited memory, and when CP decomposition's rank constraints are too limiting for the scene complexity [S2][S4, S5, unofficial].

## Background
VM decomposition was introduced in the TensoRF paper by Chen et al. in 2022 [S2][S4, S5, unofficial]. It was inspired by Canonical Polyadic (CP) decomposition and Block Term Decomposition (BTD) [S2][S4, S5, unofficial]. The method was proposed to address the high computational costs and memory footprint of previous radiance field representations like NeRF and explicit voxel grids [S2][S4, S5, unofficial]. It is used in 3D scene representation and novel view synthesis [S2][S4, S5, unofficial].

## Sources
[S1] One Is All: Bridging the Gap between Neural Radiance Fields Architectures with Progressive Volume Distillation, https://doi.org/10.1609/aaai.v37i1.25135, fetched 2026-10-26
[S2] TensoRF: Tensorial Radiance Fields, https://doi.org/10.1007/978-3-031-19824-3_20, fetched 2026-10-26
[S3] TensoRF: Tensorial Radiance Fields - GitHub Pages, https://apchenstu.github.io/TensoRF/, fetched 2026-10-29
[S4] PDF TensoRF: Tensorial Radiance Fields - ECVA, https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136920332.pdf, fetched 2026-10-29 (unofficial)
[S5] Tensorial Radiance Fields - TensoRF, https://www.cvlibs.net/publications/Chen2022ECCV.pdf, fetched 2026-10-29 (unofficial)
[S6] Balanced Spherical Grid for Egocentric View Synthesis, https://doi.org/10.1109/cvpr52729.2023.01592, fetched 2026-10-29
[S7] Compressible-Composable NeRF Via Rank-Residual Decomposition, https://doi.org/10.52202/068431-1076, fetched 2026-10-26
