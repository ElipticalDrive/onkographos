# Cardinal B-spline wavelets

Also called: B-spline Wavelet Construction, B-spline wavelets, B-wavelet, Cardinal Spline-Wavelets, Chui wavelets, Pre-wavelets, Unser wavelets

## Overview
Cardinal B-spline wavelets are a family of semi-orthogonal wavelets where the mother-scaling function is the $j$-th order cardinal B-spline function $\phi^{[j]}$ [S1, unofficial][S2, unofficial]. They solve the problem of defining wavelet bases with strict local support, smooth shape, symmetry, and fast frequency decay, which are required for efficient volume rendering and compression [S2, unofficial]. They are distinguished from orthogonal wavelets by being semi-orthogonal, which enables linear-time Fast Wavelet Transform (FWT) algorithms, and from general bi-orthogonal wavelets by the analytic tractability of their basis functions; while some notes suggest compactly supported duals enable linear-time transforms, the source texts clarify that the duals lack compact support but exhibit fast exponential decay [S1, unofficial][S2, unofficial].

## Shared principles
The family relies on the Multi-Resolution Analysis (MRA) framework defined in [Wavelet-based Multiresolution](6266-wavelet-based-multiresolution.md) [S1, unofficial][S2, unofficial]. The core mechanism constructs a semi-orthogonal basis where the approximation subspaces $V_m$ are spanned by scaled and translated cardinal B-splines, and the detail subspaces $W_m$ are spanned by B-spline wavelets [S1, unofficial][S2, unofficial].

### Scaling Function Definition
The mother-scaling function $\phi^{[j]}$ of order $j$ is defined recursively by convolution with the Haar scaling function $\phi^{[1]}$ [S1, unofficial][S2, unofficial]:

$$
\phi^{[j]}(x) = \int_{-\infty}^{\infty} \phi^{[j-1]}(x-t) \phi^{[1]}(t) dt = \int_0^1 \phi^{[j-1]}(x-t) dt
$$

with the base case (Haar scaling function) [S1, unofficial][S2, unofficial]:

$$
\phi^{[1]}(x) = \begin{cases} 1 & \text{if } 0 \leq x < 1 \\ 0 & \text{otherwise} \end{cases}
$$

Alternatively, for $j \geq 2$, the recurrence relation is [S2, unofficial]:

$$
N^j(x) = \frac{x}{j-1} N^{j-1}(x) + \frac{j-x}{j-1} N^{j-1}(x-1)
$$

where $N^j$ denotes the cardinal B-spline of order $j$ [S2, unofficial]. The support is compact: $\text{supp}(\phi^{[j]}) = [0, j]$ [S1, unofficial][S2, unofficial]. The derivative satisfies the recursive relation [S1, unofficial]:

$$
\phi^{[j]'}(x) = \phi^{[j-1]}(x) - \phi^{[j-1]}(x-1)
$$

### Wavelet Function Definition
The minimal support wavelet $\psi^{[j]}$ of order $j$ spans the orthogonal complement between approximation spaces $V_m$ and $V_{m-1}$ [S2, unofficial]. It is defined as a linear combination of scaled and shifted scaling functions [S1, unofficial][S2, unofficial]:

$$
\psi^{[j]}(x) = \sum_{k=0}^{3j-2} q_{j,k} \phi^{[j]}(2x-k)
$$

The support is $\text{supp}(\psi^{[j]}) = [0, 2j - 1]$ [S1, unofficial][S2, unofficial]. The coefficients $q_{j,k}$ are computed as [S1, unofficial][S2, unofficial]:

$$
q_{j,k} = \frac{(-1)^k}{2^{j-1}} \sum_{l=0}^j \binom{j}{l} \phi^{[2j]}(k+1-l)
$$

### Semi-Orthogonality and Duality
Wavelets satisfying $U_m = \tilde{U}_m$, $V_m = \tilde{V}_m$, and $V_m \perp U_m$ are semi-orthogonal and called pre-wavelets [S1, unofficial]. This implies the existence of dual functions $\tilde{\phi}$ and $\tilde{\psi}$ [S1, unofficial]. Unlike orthogonal wavelets, the duals of B-spline wavelets do not have compact support but exhibit fast exponential decay [S2, unofficial]. Decomposition uses the dual functions, while reconstruction uses the primal functions [S2, unofficial].

### Properties
- **Symmetry:** Wavelets are symmetric for even $j$ and anti-symmetric for odd $j$ [S2, unofficial].
- **Vanishing Moments:** The number of vanishing moments is $j-1$ [S2, unofficial].
- **Convergence:** As $j \to \infty$, the wavelets converge pointwise to Gabor functions [S1, unofficial].

## Subtopics

### [Endpoint-Interpolating B-spline MRA](11775-endpoint-interpolating-b-spline-mra.md)
Endpoint-Interpolating B-spline MRA constructs a Multi-Resolution Analysis on the bounded interval $[0, 1]$ by introducing multiple knots at the endpoints of the knot sequence. It solves the problem of artificial discontinuities and basis function count inflation that arise when naively truncating cardinal B-spline wavelets to a finite domain. It distinguishes itself from sibling methods by preserving the local support and smoothness of the interior basis functions while enforcing specific continuity constraints at the boundaries through knot multiplicity, unlike the Reflection or Periodization methods.

### [B-spline Wavelet Basis Construction](16466-b-spline-wavelet-basis-construction.md)
This method constructs the spatial-domain basis functions for the Chui and Wang cardinal B-spline wavelets, which form a semi-orthogonal multiresolution analysis (MRA). It solves the problem of defining the explicit scaling and wavelet functions required for volume data decomposition and reconstruction, providing analytic expressions that ensure smoothness and vanishing moments. It differs from [Endpoint-Interpolating B-spline MRA](11775-endpoint-interpolating-b-spline-mra.md) by using non-interpolating, semi-orthogonal bases, and from [3D Wavelet Construction via Tensor Product](23730-3d-wavelet-construction-via-tensor-product.md) by defining the 1D core functions recursively before extension.

### [3D Wavelet Construction via Tensor Product](23730-3d-wavelet-construction-via-tensor-product.md)
This method constructs a multiresolution analysis (MRA) for three-dimensional volumetric data by forming the tensor product of one-dimensional scaling functions and wavelets. It extends 1D wavelet theory to 3D volumes while preserving the local support and semi-orthogonality properties of the underlying 1D basis. It differs from non-separable 3D wavelets by decomposing the 3D detail space into 7 distinct directional subspaces, allowing for efficient implementation via cascaded 1D filters.

### Meyer's Gram-Schmidt Boundary Construction
Generates orthonormal basis functions on $[0,1]$ by restricting Daubechies functions to the interval and applying the Gram-Schmidt procedure to boundary functions [S1, unofficial]. The restricted space is $\mathbf{V}_m^{[0,1]} := \{f \in L^2[0, 1] : f(x) = h(x)|_{[0,1]}, h \in \mathbf{V}_m\}$ [S1, unofficial]. The support of Daubechies scaling functions is $[2^m p, 2^m(p + 2N - 1)]$ [S1, unofficial]. Index sets are defined as LB for $p \in [-2N + 2, -1]$, I for $p \in [0, 2^{-m} - 2N + 1]$, and RB for $p \in [2^{-m} - 2N + 2, 2^{-m} - 2N + 1]$ [S1, unofficial]. LB and RB functions are orthonormalized via Gram-Schmidt; inner functions remain orthonormal due to disjoint supports [S1, unofficial]. $N-1$ boundary wavelet functions are generated at each endpoint and orthogonalized [S1, unofficial]. The dimensions are $\dim \mathbf{V}_m^{[0,1]} = 2^{-m} + 2N - 2$ and $\dim \mathbf{U}_m^{[0,1]} = 2^{-m}$ [S1, unofficial]. This creates an imbalance between approximation and detail space dimensions, and computing adapted filter coefficients near boundaries requires inverting a badly conditioned matrix [S1, unofficial].

### Periodic Boundary Construction
Constructs periodic basis functions on a bounded interval by tiling and summing shifted copies of the original basis functions to satisfy periodic boundary conditions [S1, unofficial]. The periodic extension is defined as $\tilde{f}(x) := \tilde{f}(x+1)$ for $x < 0$, $f(x)$ for $x \in [0, 1]$, and $\tilde{f}(x-1)$ for $x > 1$ [S1, unofficial]. The periodized scaling function is $\phi_{mp}^{period}(x) := 2^{-m/2} \sum_i \phi_{mp}(2^{-m}x + 2^{-m}i - p)$ and the periodized wavelet is $\psi_{mp}^{period}(x) := 2^{-m/2} \sum_i \psi_{mp}(2^{-m}x + 2^{-m}i - p)$ [S1, unofficial]. The spaces $\mathbf{V}_m^{period}$ and $\mathbf{U}_m^{period}$ are spanned by $2^{-m}$ functions each [S1, unofficial].

## Background
Cardinal B-spline wavelets were developed independently by Chui and Unser [S2, unofficial]. They are widely used in computer graphics and modeling due to their strict local support, smooth shape, symmetry, and fast decay in the frequency domain [S2, unofficial]. They are representatives of semiorthogonal wavelets, introduced by [5, 21] in the context of spline wavelet bases [S1, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
[S2] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
