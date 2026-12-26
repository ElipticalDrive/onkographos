# Shape Space (Tensor Eigenvalue Space)
Also called: Eigenvalue Space for Tensors, Tensor Shape Space

## Overview
Shape Space is a vector space spanned by the three eigenvalues of a symmetric tensor, where the tensor's shape is represented by a point whose coordinates are called shape descriptors [S1, book]. It solves the problem of visualizing tensor geometry by mapping invariants to a coordinate system, allowing for the isolation of specific shape properties from orientation [S1, book]. Unlike spherical coordinate systems (e.g., norm, fractional anisotropy, mode) used in Diffusion Tensor Imaging (DTI), which are unstable for tensors with small norms, Shape Space typically employs Cartesian-like descriptors that remain robust for indefinite tensors where eigenvalues may be positive, negative, or zero [S1, book]. It builds on [Tensor Shape and Invariant Analysis](22844-tensor-shape-and-invariant-analysis.md) by providing the foundational coordinate framework for subsequent transformations like [Shape Space Scaling](8892-shape-space-scaling.md) and [Mohr Diagram](8899-mohr-diagram.md).

## How it works
**Inputs and Outputs:**
*   **Input:** A symmetric tensor field $\mathbf{T}(\mathbf{x})$ defined over a volume. At each sample point $\mathbf{x}$, the tensor is a $3 \times 3$ symmetric matrix [G].
*   **Output:** A set of shape descriptors (coordinates in Shape Space) derived from the tensor's eigenvalues. These descriptors are used to compute visual attributes (color, opacity, glyph geometry) via transfer functions or geometric mappings [G].

**Data Structures:**
The core data structure is the set of three real eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of the symmetric tensor $\mathbf{T}$ [S1, book].

**Method Steps:**
1.  **Tensor Evaluation:** Sample the tensor field at the current voxel or sample point $\mathbf{x}$ to obtain the symmetric matrix $\mathbf{T}$ [G].
2.  **Eigenvalue Decomposition:** Compute the three real eigenvalues $\lambda_1, \lambda_2, \lambda_3$ of $\mathbf{T}$ [G].
3.  **Shape Descriptor Calculation:** Map the eigenvalues to a point in Shape Space. The choice of mapping defines the reference frame [S1, book]. Common orthogonal reference frames include Cartesian (using eigenvalues directly), Spherical (tensor norm, fractional anisotropy, tensor mode), and Cylindrical [S1, book].
4.  **Orthogonality Check:** Orthogonal invariants exhibit maximum independence by isolating changes of one invariant from variations of others [S1, book].
5.  **Visualization Mapping:** Apply a transfer function or geometric construction to the shape descriptors to determine rendering parameters [G]. For Mohr's Circle, the shape space is transformed via a change of basis corresponding to a rotation around the $\sigma_2$-axis by 45 degrees, followed by a mapping to $(\tau, c, R)$, where $R$ distinguishes planar and linear stresses [S1, book].

**Formulas:**
*   **Eigenvalue Problem:** $\mathbf{T}\mathbf{v}_i = \lambda_i \mathbf{v}_i$ for $i=1,2,3$, where $\mathbf{v}_i$ are the eigenvectors [G].
*   **Tensor Norm (for Spherical Coordinates):** $\|\mathbf{T}\|^2 = \lambda_1^2 + \lambda_2^2 + \lambda_3^2$ [S1, book].
*   **Mohr's Circle Transformation (Example):** The shape space (spanned by $\sigma_1, \sigma_2, \sigma_3$) is transformed via a change of basis [S1, book].

**Parameters:**
*   **Reference Frame:** The choice of coordinate system (Cartesian, Spherical, Cylindrical) is a key parameter [S1, book].

**Edge Cases and Pitfalls:**
*   **Small Norm Tensors:** Spherical coordinates (norm, fractional anisotropy, mode) are unstable and sensitive to small changes when the tensor norm is near zero ($\|\mathbf{T}\|^2 \approx 0$) [S1, book]. In such cases, Cartesian-like descriptors in Shape Space are preferred [S1, book].
*   **Indefinite Tensors:** Tensors with mixed positive and negative eigenvalues require descriptors that can handle negative values. Spherical coordinates, being based on relative entities, are not optimal for these cases [S1, book].
*   **Degenerate Eigenvalues:** When eigenvalues are equal, the tensor shape is degenerate [G]. The choice of descriptors should remain stable in these limits [G].

## Subtopics

### [Shape Space Scaling](8892-shape-space-scaling.md)
Shape Space Scaling maps tensor invariants (eigenvalues) to a scale suitable for visualization, addressing the challenge that indefinite tensors have positive, negative, or zero eigenvalues while many visualization methods require positive values. It enables the distinction between positive and negative eigenvalues for glyph sizing and diagram views. It is distinct from [Mohr Diagram](8899-mohr-diagram.md) and [Eigenvalue wheel](23571-eigenvalue-wheel.md) by focusing on the metric transformation of eigenvalues for rendering rather than geometric projection or invariant plotting.

### [Mohr Diagram](8899-mohr-diagram.md)
The Mohr Diagram is a visualization technique for stress tensors that plots normal stress against shear stress to represent the most important invariants. It sets itself apart from scalar volume rendering by explicitly mapping the relationship between the three eigenvalues of a symmetric tensor to geometric circles, allowing for the inspection of maximum shear stress and the transition between tensile and compressive forces. It builds on [Shape Space (Tensor Eigenvalue Space)](8885-shape-space-tensor-eigenvalue-space.md) by projecting tensor invariants onto a 2D plane.

### [Eigenvalue wheel](23571-eigenvalue-wheel.md)
The eigenvalue wheel is a geometric visualization method that maps the three real eigenvalues of a symmetric tensor to the projections of equally spaced spokes on a circle. It solves the problem of visualizing tensor shape by encoding the mean, variance, and skewness of the eigenvalues into the circle's center, radius, and spoke orientation, respectively. Unlike the Mohr circle diagram which uses nested circles to convey pairwise differences, or trilinear coordinate systems that map eigenvalues to a single point in a triangular space, the eigenvalue wheel uses continuous geometric parameters of a single circle to display the full shape information.

### Tensor Group Action and Invariants
This subtopic formalizes the concept of tensor shape using group theory [S2, unofficial]. A group action $\psi$ rotates a symmetric tensor $\mathbf{D}$ by a rotation matrix $\mathbf{R} \in SO_3$, producing a rotated tensor $\psi(\mathbf{R}, \mathbf{D}) = \mathbf{R}\mathbf{D}\mathbf{R}^t$ [S2, unofficial]. Two tensors have the same shape if they are in the same orbit under $\psi$, meaning one can be rotated to match the other ($\mathbf{D}_1 \sim \mathbf{D}_0 \Leftrightarrow \exists \mathbf{R} : \mathbf{D}_1 = \psi(\mathbf{R}, \mathbf{D}_0)$) [S2, unofficial]. A tensor invariant $J$ is a scalar function that remains constant on orbits, i.e., $J(\psi(\mathbf{R}, \mathbf{D})) = J(\mathbf{D})$ [S2, unofficial]. The trace and determinant are examples of such invariants [S2, unofficial].

## Operating characteristics
*   **Time Complexity:** The dominant cost is the eigenvalue decomposition of a $3 \times 3$ symmetric matrix, which is $O(1)$ per voxel but involves a constant number of floating-point operations (typically 10-20 FLOPs for analytical solutions or iterative methods) [G].
*   **Memory Complexity:** $O(1)$ auxiliary memory per voxel to store the three eigenvalues and shape descriptors [G].
*   **Strengths:** Provides a robust, coordinate-independent representation of tensor shape. Cartesian descriptors handle indefinite tensors well [S1, book]. Orthogonal descriptors allow for independent control of shape features [S1, book].
*   **Limitations:** Spherical descriptors are unstable for small-norm tensors. The interpretation of shape descriptors depends on the chosen reference frame [S1, book].
*   **When to Use:** When the visual focus is on the geometric shape of the tensor rather than its orientation or magnitude [S1, book]. Particularly useful for stress tensor visualization and diffusion tensor analysis where indefinite tensors are common [S1, book].
*   **When Not to Use:** When orientation is the primary feature of interest [G]. When the tensor field is noisy and small-norm tensors are prevalent, and spherical descriptors are chosen [G].

## Background
Shape Space was introduced as a fundamental concept for the analysis and visualization of tensor fields [S1, book]. The term "shape space" refers to the vector space spanned by the three eigenvalues of a tensor [S1, book]. The approach is detailed in "A Visual Approach to Analysis of Stress Tensor Fields" by Kratz, Meyer, and Hotz, which proposes using shape descriptors to answer specific domain-expert questions [S1, book]. The formalization using group actions and invariants is discussed in Kindlmann's PhD thesis "Visualization and Analysis of Diffusion Tensor Fields," which defines tensor shape via the orbit of the $SO_3$ group action [S2, unofficial].

## Sources
[S1] A Visual Approach to Analysis of Stress Tensor Fields, https://doi.org/10.4230/dfu.vol2.sciviz.2011.188, fetched 2026-10-26 (book)
[S2] Visualization and Analysis of Diffusion Tensor Fields Abstract, http://people.cs.uchicago.edu/~glk/pubs/pdf/Kindlmann-VisualizationAndAnalysisOfDiffusionTensorFields-PhD-2004.pdf, fetched 2026-10-30 (unofficial)
