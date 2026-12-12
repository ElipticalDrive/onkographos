# Spline-based Deformation Field

Also called: Cubic B-spline deformation, Time-modulated spline deformation

## Overview
A deformation field parametrization using cubic B-splines with time-modulated weights to map spatial coordinates $(\mathbf{x}, t)$ to canonical coordinates $(\mathbf{x}_0)$, enabling reconstruction from sparse projections [S1, unofficial]. Unlike methods using general MLP architectures for deformation fields which require complex regularization like elastic energy, this method uses cubic B-splines to enable reconstruction from as few as two projections [S1, unofficial]. It builds on [Deformation Field Parametrization](12731-deformation-field-parametrization.md) and differs from [Neural Deformation Field](12724-neural-deformation-field.md) and [Polynomial Motion Field](19540-polynomial-motion-field.md) by relying on explicit spline basis functions rather than implicit networks [G].

## How it works
**Inputs and Outputs:**
*   **Inputs:** Sparse few-projection data recorded at intermediate times $t$ during a dynamic experiment; a pre-trained canonical volume $\mathbf{V}_0$ obtained from rich many-projection data [S1, unofficial].
*   **Outputs:** A deformation field $\mathbf{D}(\mathbf{x}, t)$ parametrized by cubic B-splines, allowing the reconstruction of full field spatio-temporal information [S1, unofficial].

**Data Structures:**
The deformation field is represented by a grid of cubic B-spline control points [S1, unofficial]. The temporal evolution is handled by time-modulated weights associated with these control points [S1, unofficial]. Specific bit-packing or grid dimensions are not given in the sources [G].

**Steps:**
1.  **Pre-training (Canonical Volume):** Reconstruct a static canonical volume $\mathbf{V}_0$ using computed tomography on rich many-projection data [S1, unofficial].
2.  **Deformation Field Calculation:** Calculate the deformation field $\mathbf{D}$ from the sparse few-projection data recorded at intermediate times $t$ [S1, unofficial]. This involves optimizing the B-spline parameters to map observed coordinates to the canonical space [S1, unofficial].
3.  **Reconstruction:** Obtain full field spatio-temporal information by combining the canonical volume $\mathbf{V}_0$ and the calculated deformation field $\mathbf{D}$ [S1, unofficial].

**Formulas:**
The coordinate transformation is:
$$ \mathbf{x}_0 = \mathbf{D}(\mathbf{x}, t) $$
The radiance field is queried as:
$$ \mathbf{V}(\mathbf{x}, t) = \mathbf{V}_0(\mathbf{D}(\mathbf{x}, t)) $$
The rendering integration step remains:
$$ C(r) = \sum_{i=1}^{N} T_i \left( 1 - \exp(-\sigma_i \delta_i) \right) c_i $$
with $T_i = \exp\left(-\sum_{j=1}^{i-1} \sigma_j \delta_j\right)$ [G].

**Parameters:**
*   **Spline Order:** Cubic (degree 3) [S1, unofficial].
*   **Minimum Projections:** As few as two [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Topology Changes:** Deformation fields based on canonical models fail when the scene topology changes over time, as they assume topology-preserving motion [S1, unofficial].
*   **Regularization:** Unlike MLP-based methods, this method does not require complex regularization like elastic energy, which can be problematic for topological variations [S1, unofficial].

## Subtopics

### Differentiable Variable-Knot Splines
Fully-differentiable variable-knot splines used as measurement representations [S2, unofficial]. They allow optimization of spline control points and control point weights via automatic differentiation [S2, unofficial]. The method optimizes spline control points and control point weights using automatic differentiation to fit the measurement representation [S2, unofficial]. Splines are faster to fit and simpler to interpret than implicit neural networks, while performing equally well in reconstruction quality [S2, unofficial].

## Operating characteristics
*   **Complexity:** Not given in the sources [G].
*   **Performance:** Enables reconstruction from as few as two projections [S1, unofficial].
*   **Strengths:** Avoids complex regularization (e.g., elastic energy) required by MLP-based deformation fields; simpler interpretation than neural networks [S1, unofficial][S2, unofficial].
*   **Limitations:** Fails when scene topology changes over time; assumes topology-preserving motion [S1, unofficial].
*   **When to use:** Sparse projection scenarios where topology is preserved [S1, unofficial].
*   **When not to use:** Dynamic scenes with topological changes [S1, unofficial].

## Background
Originated in the context of X-ray computed tomography (X-CT) for medical diagnosis and industrial component inspection [S1, unofficial]. The method combines traditional computed tomography in a data-rich regime with neural rendering in a data-sparse regime [S1, unofficial]. It addresses the trade-off between detail and time in tomographic reconstruction by efficiently encoding tomographic data to enable few-projection reconstruction [S1, unofficial].

## Sources
[S1] Neural rendering enables dynamic tomography, https://doi.org/10.48550/arxiv.2410.20558, fetched 2026-10-26 (unofficial)
[S2] Differentiable Uncalibrated Imaging, https://doi.org/10.48550/arXiv.2211.10525, fetched 2026-10-26 (unofficial)
