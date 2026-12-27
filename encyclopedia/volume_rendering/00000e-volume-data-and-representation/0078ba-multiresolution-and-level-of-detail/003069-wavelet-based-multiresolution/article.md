# Wavelet-based Multiresolution

Also called: Hierarchical Basis Decomposition, MRA wavelet subspaces, Multi-Resolution Analysis, Orthogonal Wavelet Bases

## Overview
Wavelet-based Multiresolution is a family of methods that decompose volumetric data into a hierarchy of approximation and detail coefficients using wavelet transforms, enabling efficient storage, compression, and view-dependent level-of-detail (LOD) rendering [S1, unofficial][S2]. It sets itself apart from spatial hierarchy methods (like [Bricking](2775-window-level-volume-raycasting-with-bricking.md)) by operating in the frequency domain, separating high-frequency details from low-frequency approximations to allow skipping of empty or low-intensity regions without geometric culling [S1, unofficial].

## Shared principles
All methods in this family rely on the mathematical framework of Multi-Resolution Analysis (MRA) to define a hierarchy of nested subspaces. The core mechanism involves decomposing a signal $f$ into a coarse approximation and a sequence of detail coefficients at increasing resolutions [S1, unofficial].

### Mathematical Foundation
The framework is defined by a sequence of closed subspaces $\{V_j\}_{j \in \mathbb{Z}}$ of the Lebesgue space $L^2(\mathbb{R})$, where $j$ is the scale index [S1, unofficial][S2]. The subspaces must satisfy the following MRA conditions [S1, unofficial][S2]:

1. **Self-similarity in space (Shift-invariance):** If $f(x) \in V_j$, then $f(x - 2^j k) \in V_j$ for all integers $k$ [S1, unofficial][S2].
   $$ f(x) \in V_j \iff f(x - 2^j k) \in V_j \quad \text{for all } k \in \mathbb{Z} $$
2. **Nested subspaces:** The subspaces are nested such that finer resolutions are contained within coarser ones:
   $$ V_{j+1} \subset V_j \quad \text{for all } j \in \mathbb{Z} $$
3. **Self-similarity in scale:** If $V_j$ contains $f(x)$, then $V_{j+1}$ contains $f(x)$ dilated by 2:
   $$ f(x) \in V_j \iff f(x/2) \in V_{j+1} \quad \text{for all } j \in \mathbb{Z} $$
4. **Completeness at coarse scales:** At the coarsest scale ($j \to \infty$), the intersection of all subspaces contains only the zero element:
   $$ \bigcap_{j=-\infty}^{\infty} V_j = \{0\} $$
5. **Completeness at fine scales:** Refining the scale ($j \to -\infty$) allows representing any signal in $L^2$:
   $$ \lim_{j \to -\infty} V_j = \text{closure}\left(\bigcup_{j=-\infty}^{\infty} V_j\right) = L^2(\mathbb{R}) $$
6. **Riesz basis:** The subspace $V_0$ admits a Riesz basis $\{\phi(x-p)\}_{p \in \mathbb{Z}}$ [S1, unofficial][S2]. This ensures stability:
   $$ A \cdot \|c_p\|_{l^2}^2 \leq \left\| \sum_{p \in \mathbb{Z}} c_p \cdot \phi(\cdot - p) \right\| \leq B \cdot \|c_p\|_{l^2}^2 $$
   where $A > 0$ and $B < \infty$ [S1, unofficial].

### Wavelet Subspaces
The difference between consecutive resolutions is captured in wavelet subspaces $W_j$, which span the orthogonal complement to $V_j$ [S2]:
$$ V_j \oplus W_j = V_{j-1} $$
This implies that a signal at resolution $j-1$ can be reconstructed by combining the approximation at $j$ with the detail coefficients at $j$ [S2].

### Basis Functions
The subspaces are spanned by scaled and translated versions of a scaling function $\phi$ and a wavelet function $\psi$ [S1, unofficial][S2]:
$$ \phi_{jk}(x) = 2^{j/2} \phi(2^j x - k) $$
$$ \psi_{jk}(x) = 2^{j/2} \psi(2^j x - k) $$
Note: PDF rendering errors in some sources may garble these as `21j ϕ( x−2 2j )`; the correct normalization is $2^{j/2}$ [S2].

The scaling function satisfies the two-scale relation:
$$ \phi(x) = \sqrt{2} \sum_{p \in \mathbb{Z}} h_p \cdot \phi(2x-p) $$
where $h_p$ are filter coefficients [S1, unofficial]. The wavelet function satisfies:
$$ \psi(x) = \sum_{p \in \mathbb{Z}} g_p \cdot \phi(2x-p) $$
where $g_p$ are wavelet filter coefficients [S1, unofficial]. An admissible wavelet must satisfy $\int_{-\infty}^{\infty} \psi(x) dx = 0$ [S2].

### Decomposition and Reconstruction
A function $f$ is decomposed into coarse scaling coefficients $c_{Mp}$ and detail coefficients $d_{mp}$ [S1, unofficial]:
$$ f(x) = \sum_{p \in \mathbb{Z}} c_{Mp} \phi_{Mp}(x) + \sum_{m=m_0}^M \sum_{p \in \mathbb{Z}} d_{mp} \psi_{mp}(x) $$
Coefficients are determined by inner products:
$$ c_{mp} = \langle f, \phi_{mp} \rangle, \quad d_{mp} = \langle f, \psi_{mp} \rangle $$
For real-valued domains, the inner product is $\langle f, g \rangle = \int_{-\infty}^{\infty} f(x) g(x) dx$ [S1, unofficial].

### Fast Wavelet Transform (FWT)
The decomposition is computed efficiently using the FWT, which iteratively filters and downsamples the signal to coarser scales [S2]. For a signal of length $N$ and wavelets with finite support, the FWT runs in $O(N)$ time [S2]. The filtering and downsampling steps reduce computational redundancy compared to direct coefficient calculation [S1, unofficial].

## Subtopics

### [Projecting Detail Coefficients](1802-projecting-detail-coefficients.md)
A rendering technique that accelerates Maximum Intensity Projection (MIP) by projecting wavelet detail coefficients directly to the screen as point primitives. It differs from tree-traversal methods by leveraging hardware parallelism for projection rather than culling.

### [Wavelet Tree Overview Map](5354-wavelet-tree-overview-map.md)
A visualization tool that maps the wavelet tree hierarchy into a 2D equilateral triangle to display error distributions and LOD cuts. It provides a global error landscape, unlike projection methods that focus on specific frequency bands.

### [Wavelet Tree](5390-wavelet-tree.md)
An adaptive LOD structure where nodes store low-resolution data blocks and wavelet coefficients, with an error metric ensuring parent error $\ge$ child error. It enables view-dependent traversal by skipping redundant samples.

### [Cardinal B-spline wavelets](11756-cardinal-b-spline-wavelets.md)
Semi-orthogonal wavelets with compact support and symmetry, defined by the $j$-th order cardinal B-spline. They offer fast linear-time transforms and analytic derivatives, though their duals lack compact support.

### [Fast Wavelet Transform (FWT)](20681-fast-wavelet-transform-fwt.md)
The algorithmic core for computing wavelet decompositions via iterative filtering and downsampling. It reduces redundancy compared to direct coefficient calculation.

### [Bayesian occupancy posterior update](20697-bayesian-occupancy-posterior-update.md)
An incremental map update method that operates on log-odds sidecars within a wavelet-based sparse grid, replacing TSDF per-voxel updates.

### [Multi-Resolution Analysis (MRA) conditions](23140-multi-resolution-analysis-mra-conditions.md)
The axiomatic definition of valid hierarchical representations, ensuring self-similarity, nestedness, and completeness. These conditions guarantee safe coarse-to-fine integration.

### [Wavelet-based Temporal Feature Extraction and Enhancement](23627-wavelet-based-temporal-feature-extraction-and-enhancement.md)
A compression technique for time-resolved volumes that uses wavelet analysis to detect temporal singularities, retaining time-varying features while suppressing static regions.

### Multiresolution Analysis (MRA) for Meshes
A technique using wavelets to guide subdivision, allowing smooth interpolation between LODs for polygonal models [S3, unofficial]. It creates a base mesh via Delaunay triangulation of Voronoi-like regions [S3, unofficial].

### Haar Wavelet Basis
The simplest orthogonal wavelet basis, using the unit box filter as the scaling function and its orthogonal complement as the wavelet function [S2]. It satisfies MRA conditions and allows $O(N)$ FWT computation [S2]. The scaling and wavelet functions are defined as:
$$ \phi(x) = \begin{cases} 1 & \text{if } 0 \le x < 1 \\ 0 & \text{otherwise} \end{cases}, \quad \psi(x) = \begin{cases} -1 & \text{if } 0 \le x < 1/2 \\ 1 & \text{if } 1/2 \le x < 1 \\ 0 & \text{otherwise} \end{cases} $$
The basis functions are constructed as $\phi_{jk}(x) = 2^{j/2} \phi(\frac{x-2^j k}{2^j})$ and $\psi_{jk}(x) = 2^{j/2} \psi(\frac{x-2^j k}{2^j})$ [S2]. Separable orthogonal bases for $\mathbb{R}^n$ are formed by $b = \prod_{k=1}^n \phi(x_k)^{1-o_k} \psi(x_k)^{o_k}$ for all $o \in \{0,1\}^n$ [S2]. The Riesz basis of box filters is already orthogonal, allowing direct use of the unit box filter as the scaling function [S2].

## Background
Multi-Resolution Analysis (MRA) was formalized by Mallat and Meyer in the context of image analysis, providing a mathematical framework for decomposing signals into low-resolution parts and detail information [S1, unofficial][S2]. The Haar basis, derived from the unit box filter, is the earliest orthogonal wavelet basis [S2]. The Fast Wavelet Transform (FWT) was developed to compute these decompositions efficiently in $O(N)$ time [S2]. In volume rendering, these methods are used for compression and adaptive LOD selection [S1, unofficial][S2].

## Sources
[S1] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
[S2] Efficient volumetric mapping of multi-scale environments ..., https://www.roboticsproceedings.org/rss19/p065.pdf, fetched 2026-10-26
[S3] Level-of-Detail Independent Voxel-Based Surface ..., https://studenttheses.uu.nl/items/a8b8233a-d142-43f1-8f6d-c0b0fe43a767, fetched 2026-10-27 (unofficial)
