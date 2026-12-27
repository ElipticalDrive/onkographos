# L1 Shearlet Regularized CT Reconstruction (ADMM)
Also called: ADMM Shearlet Reconstruction, Bubba et al. Algorithm

## Overview
This method solves the L1 shearlet regularized computed tomography (CT) reconstruction problem using the Alternating Direction Method of Multipliers (ADMM) [S1, unofficial]. It minimizes a composite objective consisting of a weighted L1 norm of shearlet coefficients and a quadratic data fidelity term, subject to non-negativity constraints on the image [S1, unofficial]. It sets itself apart from standard filtered backprojection by enforcing sparsity in the shearlet domain to handle limited-angle artifacts, and from its parent [ADMM Solver](10107-admm-solver.md) by specifically structuring the proximal steps for shearlet shrinkage and non-negativity clamping [S1, unofficial].

## How it works
**Inputs and Outputs:**
- Input: `y` (measured sinogram), `radon` (forward Radon projection operator $R$), `shearlet` (shearlet transform operator $\mathcal{SH}$) [S1, unofficial].
- Output: `f` (reconstructed image volume) [S1, unofficial].

**Data Structures:**
- `f`: Image tensor, shape matching the backprojected image `bp` [S1, unofficial].
- `bp`: Backprojected image tensor, shape matching `f` [S1, unofficial].
- `sc`: Shearlet coefficients of `bp`, shape matching `sh_f` [S1, unofficial].
- `u1`, `z1`: Dual and primal variables for the shearlet constraint, shape matching `sc` [S1, unofficial].
- `u2`, `z2`: Dual and primal variables for the non-negativity constraint, shape matching `bp` [S1, unofficial].
- `cg_y`: Right-hand side vector for the conjugate gradient linear system [S1, unofficial].
- `w`: Weight vector for the L1 norm, shape matching `sh_f` [S1, unofficial].

**Parameters:**
- `p0`: Data fidelity weight. Typical value: $0.02$ [S1, unofficial].
- `p1`: Regularization weight. Typical value: $0.1$ [S1, unofficial].
- `num_iterations`: Number of ADMM iterations. Not given in the sources.
- `max_iter`: Maximum iterations for the inner Conjugate Gradient solver. Typical value: $50$ [S1, unofficial].
- `n_scales`: Number of shearlet scales. Typical value: $5$ [S1, unofficial].
- `w` calculation: $w = 3^{\text{n\_scales}} / 400$, reshaped to `(1, -1, 1, 1)` for broadcasting [S1, unofficial].

**Algorithm Steps:**
1. **Initialization:**
   - Initialize `u2`, `z2`, `u1`, `z1`, `f` to zero tensors with shapes matching `bp` and `sc` respectively [S1, unofficial].
   - Compute initial backprojection `bp = radon.backward(y)` [S1, unofficial].
   - Compute initial shearlet coefficients of backprojection `sc = shearlet.forward(bp)` [S1, unofficial].
   - Compute weights `w = 3**n_scales / 400` and reshape to broadcastable dimensions `(1, -1, 1, 1)` [S1, unofficial].
2. **ADMM Loop (for `i` in `range(num_iterations)`):**
   - **Compute CG RHS:**
     $$ cg\_y = p_0 \cdot bp + p_1 \cdot \text{shearlet.backward}(z_1 - u_1) + (z_2 - u_2) $$
     [S1, unofficial]
   - **Solve for `f` (Primal Update):**
     Solve the linear system for `f` using Conjugate Gradient Least Squares (CGLS):
     $$ \min_f \left( p_0 \cdot \| R f - y \|_2^2 + (1 + p_1) \cdot \| f \|_2^2 \right) $$
     This is equivalent to solving:
     $$ (p_0 \cdot R^T R + (1 + p_1) \cdot I) f = cg\_y $$
     Using the solver: `f = cg(lambda x: p0 * radon.backward(radon.forward(x)) + (1 + p1) * x, f.clone(), cg_y, max_iter=50)` [S1, unofficial].
   - **Shearlet Transform:**
     Compute shearlet coefficients of the new `f`:
     $$ sh\_f = \text{shearlet.forward}(f) $$
     [S1, unofficial]
   - **Update `z1` (Shearlet Proximal Step):**
     Apply soft-thresholding (shrinkage) to update the primal variable for the shearlet constraint:
     $$ z_1 = \text{shrink}(sh\_f + u_1, \frac{p_0}{p_1} \cdot w) $$
     [S1, unofficial]
   - **Update `z2` (Non-negativity Proximal Step):**
     Project onto the non-negative orthant:
     $$ z_2 = \max(0, f + u_2) $$
     Implemented as `z2 = (f + u2).clamp_min(0)` [S1, unofficial].
   - **Update Dual Variables:**
     $$ u_1 = u_1 + sh\_f - z_1 $$
     $$ u_2 = u_2 + f - z_2 $$
     [S1, unofficial]

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def l1_shearlet_admm(y, radon, shearlet, num_iterations=100, max_cg_iter=50):
    p0 = 0.02
    p1 = 0.1
    n_scales = 5

    bp = radon.backward(y)
    sc = shearlet.forward(bp)

    u2 = zeros_like(bp)
    z2 = zeros_like(bp)
    u1 = zeros_like(sc)
    z1 = zeros_like(sc)
    f = zeros_like(bp)

    w = (3 ** n_scales) / 400
    w = reshape(w, (1, -1, 1, 1))

    def linear_op(x):
        return p0 * radon.backward(radon.forward(x)) + (1 + p1) * x

    for i in range(num_iterations):
        cg_y = p0 * bp + p1 * shearlet.backward(z1 - u1) + (z2 - u2)
        f = conjugate_gradient(linear_op, f.clone(), cg_y, max_iter=max_cg_iter)
        sh_f = shearlet.forward(f)
        threshold = (p0 / p1) * w
        z1 = shrink(sh_f + u1, threshold)
        z2 = clamp(f + u2, min=0.0)
        u1 = u1 + sh_f - z1
        u2 = u2 + f - z2
    return f

def zeros_like(tensor):
    return full_like(tensor, 0.0)

def full_like(tensor, val):
    return [[val for _ in range(len(row))] for row in tensor]

def conjugate_gradient(A, x0, b, max_iter):
    x = x0.copy()
    r = b - A(x)
    p = r.copy()
    rs_old = dot(r, r)
    for _ in range(max_iter):
        Ap = A(p)
        alpha = rs_old / dot(p, Ap)
        x = x + alpha * p
        r = r - alpha * Ap
        rs_new = dot(r, r)
        if sqrt(rs_new) < 1e-6: break
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new
    return x

def shrink(a, b):
    return clamp(abs(a) - b, min=0.0) * sign(a)

def clamp(tensor, min=None, max=None):
    if min is not None: tensor = maximum(tensor, min)
    if max is not None: tensor = minimum(tensor, max)
    return tensor

def reshape(tensor, shape):
    # Standard array reshape operation; returns tensor with new memory layout
    return tensor

def maximum(a, b):
    return [[max(ai, bi) for ai, bi in zip(a_row, b_row)] for a_row, b_row in zip(a, b)]

def minimum(a, b):
    return [[min(ai, bi) for ai, bi in zip(a_row, b_row)] for a_row, b_row in zip(a, b)]
```
[S1, unofficial]

**Edge Cases and Pitfalls:**
- **Precision:** The implementation supports single and half precision [S1, unofficial]. Relative error between single and half precision for the Shepp-Logan phantom is $1.40 \cdot 10^{-4}$, and reconstruction MSE error difference is negligible ($2.0566 \cdot 10^{-4}$ vs $2.0567 \cdot 10^{-4}$) [S1, unofficial].
- **Limited Angles:** The method is designed for limited-angle tomography where $R$ represents forward projection with limited angles [S1, unofficial].
- **Numerical Stability:** The inner CG solver requires a well-conditioned system [G]. The term $(1+p_1)I$ acts as a regularization term to ensure invertibility [G].

## Subtopics

### [TomoAnchor V3 Z-Sharded ADMM-GMRES](12610-tomoanchor-v3-z-sharded-admm-gmres.md)
A GPU-based cone-beam CT reconstruction method that uses TIGRE for forward/backward projections and an ADMM solver with restarted GMRES for the x-update step to handle numerical mismatch between TIGRE's $Ax$ and $A^Tb$ operators. It sets itself apart from its parent [L1 Shearlet Regularized CT Reconstruction (ADMM)](10811-l1-shearlet-regularized-ct-reconstruction-admm.md) by returning to TIGRE reconstruction physics, using matched $A$ and $A^T$ operators from TIGRE, and employing GMRES to solve the linear system arising from the ADMM x-update due to potential numerical mismatch between the forward and adjoint operators.

## Operating characteristics
- **Time Complexity:** The dominant cost per iteration is the forward/backward Radon projections and the shearlet transform, plus the conjugate gradient solve [S1, unofficial]. The CG solve converges in up to `max_iter` (50) steps per ADMM iteration [S1, unofficial].
- **Memory Complexity:** Requires storage for `f`, `bp`, `sc`, `u1`, `z1`, `u2`, `z2`, and `cg_y` [S1, unofficial].
- **Measured Performance:** On a Tesla V100 GPU, the implementation runs in 1.6 seconds per reconstruction, compared to 2.5 minutes on an Intel i7 CPU in the original paper, representing a 125x speedup [S1, unofficial]. With batch processing, the average time is 1.2 seconds per image [S1, unofficial].
- **Strengths:** All operations (including shearlet transforms) are performed on the GPU, maximizing execution speed [S1, unofficial]. No CPU-GPU memory copies occur in the main loop [S1, unofficial]. Supports batch processing for parallel sinogram handling [S1, unofficial].
- **Limitations:** Performance depends on the convergence of the inner CG solver [G]. The method is specific to L1 shearlet regularization and may not be optimal for other priors [G].

## Background
The method is based on the work of Bubba et al. [4], who proposed solving the L1 shearlet regularized CT reconstruction problem as a preprocessing step for deep learning-based inverse problems [S1, unofficial]. The original implementation was on CPU, but a GPU-accelerated version using TorchRadon was developed to leverage modern hardware [S1, unofficial]. The algorithm uses the Alternating Direction Method of Multipliers (ADMM) to decouple the data fidelity term from the sparsity-promoting shearlet prior and the non-negativity constraint [S1, unofficial].

## Sources
[S1] TorchRadon: Fast Differentiable Routines for Computed Tomography, https://doi.org/10.48550/arxiv.2009.14788, fetched 2026-10-26 (unofficial)
