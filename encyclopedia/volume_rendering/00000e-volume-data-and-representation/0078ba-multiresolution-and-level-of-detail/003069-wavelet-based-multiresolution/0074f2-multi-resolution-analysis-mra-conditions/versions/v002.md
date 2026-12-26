# Multi-Resolution Analysis (MRA) conditions

Also called: MRA theory, Mallat-Meyer conditions

## Overview
Multi-Resolution Analysis (MRA) conditions are a set of mathematical axioms that define valid hierarchical representations for signals or functions, ensuring self-similarity, nested subspaces, and completeness across scales [S1]. What sets MRA apart from its siblings is that it provides the theoretical guarantee that allows for safe, coarse-to-fine integration of observations, enabling early stopping criteria and efficient memory usage in volumetric mapping frameworks like wavemap [S1].

## Shared principles
The MRA conditions define a sequence of closed subspaces $\{V_j\}_{j \in \mathbb{Z}}$ of the Lebesgue space $L^2(\mathbb{R})$, where $j \in \mathbb{Z}$ is the scale index and $k \in \mathbb{Z}$ is the translation index [S1]. The scale $2^j$ corresponds to the cell width at resolution level $j$ [S1]. The conditions are:

1. **Self-similarity in space**: If a function $f(x)$ is in subspace $V_j$, then the shifted function $f(x - 2^j k)$ is also in $V_j$ for all integers $k$ [S1].
   $$ f(x) \in V_j \iff f(x - 2^j k) \in V_j \quad \text{for all } k \in \mathbb{Z} \quad (14) $$
2. **Nested subspaces**: The subspaces are nested such that any function contained in $V_{j+1}$ is also contained in $V_j$ and by extension in all finer subspaces [S1].
   $$ V_{j+1} \subset V_j \quad \text{for all } j \in \mathbb{Z} \quad (15) $$
3. **Self-similarity in scale**: If $V_j$ contains $f(x)$, then $V_{j+1}$ contains $f(x)$ dilated by 2 [S1].
   $$ f(x) \in V_j \iff f(x/2) \in V_{j+1} \quad \text{for all } j \in \mathbb{Z} \quad (16) $$
4. **Completeness at coarse scales**: At the coarsest scale ($j \to \infty$), the intersection of all subspaces contains only the zero element [S1].
   $$ \bigcap_{j=-\infty}^{\infty} V_j = \{0\} \quad (17) $$
5. **Completeness at fine scales**: Refining the scale ($j \to -\infty$) eventually allows representing any signal in $L^2$ [S1].
   $$ \lim_{j \to -\infty} V_j = \text{closure}\left(\bigcup_{j=-\infty}^{\infty} V_j\right) = L^2(\mathbb{R}) \quad (18) $$
6. **Riesz basis**: The subspace $V_0$ admits a Riesz basis [S1]. In robotics applications, the most common Riesz basis consists of box functions arranged to span the cells of a regular grid [S1].

These conditions ensure that any function in $L^2(\mathbb{R})$ can be represented by refining the scale from coarse to fine, and that details can be extracted between consecutive resolutions [S1].

## Subtopics

### [Projecting Detail Coefficients](1802-projecting-detail-coefficients.md)
Extracts the difference between consecutive resolutions ($W_j$) using the orthogonal complement structure derived from MRA. What sets it apart is its focus on detail extraction rather than approximation storage. When to choose it: Not given in the sources.

### [Wavelet Tree Overview Map](5354-wavelet-tree-overview-map.md)
Provides a visualization technique for navigating the hierarchical structure defined by MRA conditions. What sets it apart is its role in spatial navigation and coarse-to-fine inspection. When to choose it: Not given in the sources.

### [Wavelet Tree](5390-wavelet-tree.md)
Describes the data structure used to store the coefficients generated from the MRA decomposition. What sets it apart is its explicit parent-child linking for efficient traversal. When to choose it: Not given in the sources.

### [Cardinal B-spline wavelets](11756-cardinal-b-spline-wavelets.md)
A specific choice of basis functions that satisfy the MRA conditions, offering smoothness properties distinct from box functions. What sets it apart is its continuity and suitability for applications requiring differentiable representations. When to choose it: Not given in the sources.

## Background
The MRA conditions were formalized by Mallat and Meyer [S1]. They generalize earlier multi-resolution representations such as Laplacian image pyramids introduced by Burt and Adelson [S1]. The theory is used as the foundation for hierarchical volumetric mapping frameworks, specifically wavemap, which leverages these conditions to integrate new observations in a coarse-to-fine manner [S1]. This approach allows for the use of complex sensor models and efficient memory usage in scene reconstruction tasks involving RGB-D and LiDAR data [S1].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26
