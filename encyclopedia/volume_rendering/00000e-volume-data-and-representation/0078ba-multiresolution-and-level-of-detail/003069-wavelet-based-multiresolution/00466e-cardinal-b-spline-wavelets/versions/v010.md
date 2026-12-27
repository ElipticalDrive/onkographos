# Cardinal B-spline wavelets

Also called: B-spline Wavelet Construction, B-spline wavelets, B-wavelet, Cardinal Spline-Wavelets, Chui wavelets, Pre-wavelets, Unser wavelets

## Overview
Cardinal B-spline wavelets are a class of semi-orthogonal wavelets where the mother scaling function is the $j$-th order cardinal B-spline [S1, S2, unofficial]. They solve the problem of providing bases with strict local support, smooth shapes, symmetry (for even orders), and fast frequency decay, which are required for efficient volume rendering and compression [S2, unofficial]. They are distinguished from orthogonal wavelets by their semi-orthogonality, which enables efficient linear-time transform algorithms [S2, unofficial]. While one source claims this allows for compactly supported dual basis functions, another notes the duals actually lack compact support but decay exponentially [S1, S2, unofficial]. They also provide analytic expressions for the functions and their derivatives [S1, unofficial].

## Shared principles
The family is defined by the following mathematical properties and construction rules common to all cardinal B-spline wavelets:

**1. Scaling Function Definition**
The mother scaling function $\phi^{[j]}$ is the cardinal B-spline of order $j$ [S1, S2, unofficial]. It is defined recursively via convolution with the Haar scaling function (order 1) [S1, S2, unofficial]:
$$
\phi^{[j]}(x) = \int_0^1 \phi^{[j-1]}(x-t) dt = \frac{x}{j-1} \phi^{[j-1]}(x) + \frac{j-x}{j-1} \phi^{[j-1]}(x-1), \quad j \geq 2
$$
The base case is the Haar function:
$$
\phi^{[1]}(x) = \begin{cases} 1 & \text{if } 0 \leq x < 1 \\ 0 & \text{otherwise} \end{cases}
$$
The support of the scaling function is compact: $\text{supp}(\phi^{[j]}) = [0, j]$ [S1, S2, unofficial].

**2. Wavelet Function Definition**
The wavelet function $\psi^{[j]}$ spans the orthogonal complement between approximation spaces $V_m$ and $V_{m-1}$ [S2, unofficial]. It is constructed as a linear combination of scaled and shifted scaling functions of the same order [S1, S2, unofficial]:
$$
\psi^{[j]}(x) = \sum_{k=0}^{3j-2} q_{j,k} \phi^{[j]}(2x-k)
$$
The support of the wavelet is $\text{supp}(\psi^{[j]}) = [0, 2j - 1]$ [S1, S2, unofficial].

**3. Wavelet Coefficients**
The coefficients $q_{j,k}$ are determined by the formula [S1, S2, unofficial]:
$$
q_{j,k} = \frac{(-1)^k}{2^{j-1}} \sum_{l=0}^j \binom{j}{l} \phi^{[2j]}(k+1-l)
$$
This requires evaluating the scaling function of order $2j$ [S1, S2, unofficial].

**4. Semi-orthogonality and Duality**
Cardinal B-spline wavelets are semi-orthogonal, meaning $V_m \perp U_m$ and $V_m = \tilde{V}_m$, $U_m = \tilde{U}_m$ [S1, S2, unofficial]. The dual functions $\tilde{\phi}$ and $\tilde{\psi}$ do not have compact support but decay exponentially [S1, S2, unofficial]. Decomposition (projection) requires the dual functions, while reconstruction uses the primary functions [S2, unofficial].

**5. Properties**
- **Symmetry:** Wavelets are symmetric for even $j$ and anti-symmetric for odd $j$ [S2, unofficial].
- **Vanishing Moments:** The number of vanishing moments is $j-1$, making them attractive for compression [S2, unofficial].
- **Derivatives:** The derivative satisfies $\phi^{[j]'} = \phi^{[j-1]}(x) - \phi^{[j-1]}(x-1)$ [S1, unofficial].

## Subtopics

### [Endpoint-Interpolating B-spline MRA](11775-endpoint-interpolating-b-spline-mra.md)
Constructs a multiresolution analysis on the bounded interval $[0, 1]$ by introducing multiple knots at the endpoints of the knot sequence. It solves the problem of artificial discontinuities and spectral artifacts that arise when naively truncating cardinal B-spline wavelets or using zero-padding. It distinguishes itself from sibling methods by enforcing specific continuity constraints through knot multiplicity, ensuring that the basis functions span the space $L^2[0, 1]$ without the global support issues of dual functions or the symmetry constraints of reflection.

### [B-spline Wavelet Basis Construction](16466-b-spline-wavelet-basis-construction.md)
Constructs the spatial basis functions (scaling and wavelet functions) for Chui and Wang cardinal B-spline wavelets of order $j$, which are used for volume data compression and rendering. It differs from interpolating wavelets by providing strict local support and smoothness through semi-orthogonal bases, where reconstruction uses primary functions and decomposition uses dual functions.

### [3D Wavelet Construction via Tensor Product](23730-3d-wavelet-construction-via-tensor-product.md)
Constructs 3D wavelet bases for volume data by taking the tensor product of 1D cardinal B-spline scaling functions $\phi$ and wavelets $\psi$. It solves the problem of extending 1D multiresolution analysis (MRA) to three dimensions while preserving the semi-orthogonality and local support properties of the parent basis. It differs from non-separable 3D wavelets by using 7 distinct detail subspaces (instead of 1) to capture directional information, and from isotropic constructions by maintaining anisotropic filter separability.

### Meyer's Gram-Schmidt Boundary Construction
Generates orthonormal basis functions on $[0,1]$ by restricting Daubechies functions to the interval and applying the Gram-Schmidt procedure to boundary functions [S1, unofficial].
- **Definition:** Define restricted space $\mathbf{V}_m^{[0,1]} := \{f \in L^2[0, 1] : f(x) = h(x)|_{[0,1]}, h \in \mathbf{V}_m\}$ [S1, unofficial].
- **Index Sets:** Based on Daubechies support $[2^m p, 2^m(p + 2N - 1)]$: LB for $p \in [-2N + 2, -1]$, I for $p \in [0, 2^{-m} - 2N + 1]$, RB for $p \in [2^{-m} - 2N + 2, 2^{-m} - 2N + 1]$ [S1, unofficial].
- **Procedure:** Apply Gram-Schmidt to LB and RB functions separately to orthonormalize them. Inner functions remain orthonormal due to disjoint supports [S1, unofficial]. Generate $N-1$ boundary wavelet functions at each endpoint and orthogonalize them via the Gram-Schmidt procedure [S1, unofficial].
- **Dimensions:** $\dim \mathbf{V}_m^{[0,1]} = 2^{-m} + 2N - 2$ and $\dim \mathbf{U}_m^{[0,1]} = 2^{-m}$ [S1, unofficial].
- **Pitfalls:** Creates an imbalance between approximation and detail space dimensions. Computing adapted filter coefficients near boundaries requires inverting a badly conditioned matrix [S1, unofficial].

### Periodic Boundary Construction
Constructs periodic basis functions on a bounded interval by tiling and summing shifted copies of the original basis functions to satisfy periodic boundary conditions [S1, unofficial].
- **Definition:** The periodic extension is defined as $\tilde{f}(x) := \begin{cases} \tilde{f}(x+1) & \text{if } x < 0 \\ f(x) & \text{if } x \in [0, 1] \\ \tilde{f}(x-1) & \text{if } x > 1 \end{cases}$ [S1, unofficial].
- **Formulas:** The periodized scaling function is computed as $\phi_{mp}^{period}(x) := 2^{-m/2} \sum_i \phi_{mp}(2^{-m}x + 2^{-m}i - p)$ and the periodized wavelet as $\psi_{mp}^{period}(x) := 2^{-m/2} \sum_i \psi_{mp}(2^{-m}x + 2^{-m}i - p)$ [S1, unofficial].
- **Dimensions:** The space $\mathbf{V}_m^{period}$ and its complement $\mathbf{U}_m^{period}$ are spanned by $2^{-m}$ functions each [S1, unofficial].

## Background
Cardinal B-spline wavelets were developed independently by Chui and Unser [S2, unofficial]. They are widely used in computer graphics and modeling due to their desirable properties for surface and volume representation [S2, unofficial]. The construction relies on the semi-orthogonal MRA framework, which allows for efficient fast wavelet transform algorithms using quadrature mirror pair filter cascades [S1, S2, unofficial].

## Sources
[S1] Ray–tracing of multiresolution B–Spline volumes, https://doi.org/10.3929/ethz-a-006651431, fetched 2026-10-26 (unofficial)
[S2] Multiresolution representation and compression of surfaces and volumes, https://doi.org/10.3929/ethz-a-004086690, fetched 2026-10-26 (unofficial)
