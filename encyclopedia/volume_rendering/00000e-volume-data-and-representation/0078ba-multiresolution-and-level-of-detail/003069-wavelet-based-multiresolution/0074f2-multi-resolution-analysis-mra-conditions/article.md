# Multi-Resolution Analysis (MRA) conditions

Also called: MRA theory, Mallat-Meyer conditions

## Overview
Multi-Resolution Analysis (MRA) conditions are a set of mathematical axioms that define valid hierarchical representations for signals or functions, ensuring self-similarity, nested subspaces, and completeness across scales [S1]. They serve as the theoretical foundation for wavelet-based volumetric mapping frameworks like wavemap, enabling coarse-to-fine integration and early stopping criteria [S1]. What sets MRA apart from generic hierarchical structures is the rigorous guarantee that the sequence of subspaces $\{V_j\}$ forms a complete basis for $L^2(\mathbb{R})$ (or $L^2(\mathbb{R}^3)$) through specific scaling and translation invariances [S1].

## Shared principles
All methods in this family rely on the mathematical framework of Multi-Resolution Analysis (MRA) to define a hierarchy of nested subspaces [S1].

### Mathematical Foundation
The framework is defined by a sequence of closed subspaces $\{V_j\}_{j \in \mathbb{Z}}$ of the Lebesgue space $L^2(\mathbb{R})$ (or $L^2(\mathbb{R}^3)$ for volumes), where $j$ is the scale index [S1]. The scale $2^j$ corresponds to the cell width at resolution level $j$ [S1]. The subspaces must satisfy the following MRA conditions [S1]:

1.  **Self-similarity in space (Shift-invariance):** If $f(x) \in V_j$, then $f(x - 2^j k) \in V_j$ for all integers $k$ [S1].
    $$ f(x) \in V_j \iff f(x - 2^j k) \in V_j \quad \text{for all } k \in \mathbb{Z} $$
2.  **Nested subspaces:** The subspaces are nested such that finer resolutions are contained within coarser ones:
    $$ V_{j+1} \subset V_j \quad \text{for all } j \in \mathbb{Z} $$
3.  **Self-similarity in scale:** If $V_j$ contains $f(x)$, then $V_{j+1}$ contains $f(x)$ dilated by 2:
    $$ f(x) \in V_j \iff f(x/2) \in V_{j+1} \quad \text{for all } j \in \mathbb{Z} $$
4.  **Completeness at coarse scales:** At the coarsest scale ($j \to \infty$), the intersection of all subspaces contains only the zero element:
    $$ \bigcap_{j=-\infty}^{\infty} V_j = \{0\} $$
5.  **Completeness at fine scales:** Refining the scale ($j \to -\infty$) allows representing any signal in $L^2$:
    $$ \lim_{j \to -\infty} V_j = \text{closure}\left(\bigcup_{j=-\infty}^{\infty} V_j\right) = L^2(\mathbb{R}) $$
6.  **Riesz basis:** The subspace $V_0$ admits a Riesz basis $\{\phi(x-p)\}_{p \in \mathbb{Z}}$ [S1]. This ensures stability:
    $$ A \cdot \|c_p\|_{l^2}^2 \leq \left\| \sum_{p \in \mathbb{Z}} c_p \cdot \phi(\cdot - p) \right\| \leq B \cdot \|c_p\|_{l^2}^2 $$
    where $A > 0$ and $B < \infty$ [S1].

### Wavelet Subspaces
The difference between consecutive resolutions is captured in wavelet subspaces $W_j$, which span the orthogonal complement to $V_j$ [S1]:
$$ V_j \oplus W_j = V_{j-1} $$
This implies that by combining a signal’s representation $V_j$ with its wavelet details at the same resolution $W_j$, we obtain the signal’s representation at the next higher resolution $V_{j-1}$ [S1].

### Basis Functions
An orthogonal basis for all $V_j$ can be obtained by translating and dilating a single function $\phi$ [S1]:
$$ \phi_{jk}(x) = 2^{j/2} \phi(2^j x - k) $$
Note: PDF rendering errors in some sources may garble these as `21j ϕ( x−2 2j )`; the correct normalization is $2^{j/2}$ [S1].

### Decomposition and Reconstruction
Not given in the sources.

### Fast Wavelet Transform (FWT)
Not given in the sources.

## Subtopics

## Background
The MRA conditions were formalized by Stéphane Mallat and Yves Meyer [S1]. They provide the rigorous mathematical basis for multi-resolution representations, which had previously been used heuristically in contexts such as Laplacian image pyramids introduced by Burt and Adelson [S1]. In robotics and computer vision, these conditions guarantee that wavelet decomposition allows for safe and efficient integration of new observations in a coarse-to-fine manner [S1]. This theoretical guarantee enables the use of complex sensor models and early stopping criteria in volumetric mapping frameworks like wavemap [S1].

## Sources
[S1] Efficient volumetric mapping of multi-scale environments, https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26
