# BFGS Solver with Moreau Envelope

Also called: BFGS with Moreau Envelope, Huber Reconstruction

## Overview
This method minimizes a composite objective function for inverse problems, such as tomographic reconstruction, by combining a squared L2 data fidelity term with a regularizer smoothed via the Moreau envelope [S1, unofficial]. It replaces the non-smooth Group L1 norm with its Moreau envelope to ensure differentiability, enabling the use of the BFGS quasi-Newton solver [S1, unofficial].

## How it works
**Inputs:**
- `operator`: Linear forward operator $A$ (e.g., Ray Transform) [S1, unofficial].
- `data`: Noisy measurements $y$ [S1, unofficial].
- `space`: Discrete domain for the solution $x$ [S1, unofficial].
- `gradient`: Gradient operator $\nabla$ [S1, unofficial].
- `maxiter`: Maximum iterations for the solver (default 200) [S1, unofficial].
- `num_store`: Memory limit for L-BFGS direction vectors (default 10) [S1, unofficial].
- `sigma`: Smoothing parameter for the Moreau envelope (default 0.03) [S1, unofficial].
- `lam`: Regularization weight (default 0.3) [S1, unofficial].

**Outputs:**
- `x`: Reconstructed solution [S1, unofficial].

**Data Structures:**
- `hessinv_estimate`: An operator approximating the inverse Hessian, initialized as a scaled identity $H_0^{-1} = \frac{1}{2\|A\|^2} I$ [S1, unofficial].
- `obj_fun`: The composite objective functional $J(x) = f(x) + \lambda R(x)$ [S1, unofficial].

**Steps:**
1. **Compute Operator Norm:** Calculate $\|A\|$ using the power method [S1, unofficial].
2. **Initialize Hessian Inverse Estimate:** Set $H_0^{-1} = \frac{1}{2\|A\|^2} I$ [S1, unofficial].
3. **Define Data Term:** Construct $f(x) = \frac{1}{2}\|Ax - y\|_2^2$ [S1, unofficial].
4. **Define Regularizer:** Compute the Group L1 norm of the gradient $\|\nabla x\|_{1,2}$, then apply the Moreau envelope with parameter $\sigma$ to obtain $R(x)$ [S1, unofficial].
5. **Define Objective:** Combine terms as $J(x) = f(x) + \lambda R(x)$ [S1, unofficial].
6. **Solve:** Run the BFGS solver starting from an initial guess (typically the FBP pseudoinverse) with $H_0^{-1}$, `maxiter`, and `num_store` [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def bfgs_solver_with_moreau_envelope(operator, data, space, gradient,
                                     sigma=0.03, lam=0.3, maxiter=200,
                                     num_store=10, initial_guess=None):
    # 1. Compute operator norm via power iteration [G]
    def power_method_opnorm(op, num_iter=100):
        v = np.random.randn(op.domain.shape[0])
        v /= np.linalg.norm(v)
        for _ in range(num_iter):
            v = op(op.adjoint(v))
            v /= np.linalg.norm(v)
        return np.linalg.norm(op(v))

    opnorm = power_method_opnorm(operator)
    hessinv_scale = 0.5 / (opnorm ** 2)

    # 2. Define data term: 0.5 * ||A(x) - y||^2 [S1, unofficial]
    def data_discrepancy(x):
        residual = operator(x) - data
        return 0.5 * np.sum(residual ** 2)

    # 3. Define regularizer with Moreau envelope [S1, unofficial]
    def group_l1_norm(grad_blocks):
        return np.sum(np.sqrt(np.sum(grad_blocks ** 2, axis=1)))

    def moreau_envelope_l1(v, sigma):
        # Moreau envelope of L1 norm [G]
        return np.sum(np.where(np.abs(v) <= sigma, 0.5 * v**2 / sigma, np.abs(v) - 0.5 * sigma))

    def regularizer(x):
        grad = gradient(x)
        return moreau_envelope_l1(grad, sigma)

    # 4. Define full objective [S1, unofficial]
    def obj_fun(x):
        return data_discrepancy(x) + lam * regularizer(x)

    # 5. Initial guess via FBP with Hann filter [S1, unofficial]
    if initial_guess is None:
        # Compute FBP pseudoinverse with Hann filter [S1, unofficial]
        x = apply_fbp_pseudoinverse(operator, data, filter_type='Hann')
    else:
        x = initial_guess

    # 6. BFGS optimization loop [G]
    s_list, y_list = [], []
    for i in range(maxiter):
        g = grad(obj_fun, x)
        # L-BFGS two-loop recursion [G]
        m = len(s_list)
        alpha = np.zeros(m)
        q = g
        for j in range(m - 1, -1, -1):
            beta = np.dot(s_list[j], q) / np.dot(s_list[j], y_list[j])
            alpha[j] = beta
            q = q - beta * y_list[j]
        r = hessinv_scale * q
        for j in range(m):
            rho = 1.0 / np.dot(y_list[j], s_list[j])
            beta = rho * np.dot(y_list[j], r)
            r = r + s_list[j] * (alpha[j] - beta)
        p = -r

        # Backtracking line search [G]
        alpha_step = 1.0
        while obj_fun(x + alpha_step * p) > obj_fun(x) + 1e-4 * alpha_step * np.dot(g, p):
            alpha_step *= 0.5
        x = x + alpha_step * p

        # Update history
        s = alpha_step * p
        y = grad(obj_fun, x) - g
        s_list.append(s)
        y_list.append(y)
        if len(s_list) > num_store:
            s_list.pop(0)
            y_list.pop(0)
    return x
```

**Edge Cases and Pitfalls:**
- The FBP pseudoinverse used for initialization must use the 'Hann' filter to match the reference implementation [S1, unofficial].
- `num_store=10` limits the number of direction vectors stored for the L-BFGS approximation [S1, unofficial].
- `sigma=0.03` controls the smoothing strength of the Moreau envelope [S1, unofficial].

## Subtopics

### [Monte Carlo Path Contribution Estimation](14539-monte-carlo-path-contribution-estimation.md)
Estimates radiance for stationary paths found by the solver.

### [L-BFGS Optimizer with Line Search](24256-l-bfgs-optimizer-with-line-search.md)
Uses limited memory and line search for large-scale convex problems.

## Operating characteristics
- **Time Complexity:** Not given in the sources.
- **Memory Complexity:** Not given in the sources.
- **Strengths:** Not given in the sources.
- **Limitations:** Not given in the sources.

## Background
The method originates from the use of ODL (Open Data Lab) solvers for tomographic reconstruction, specifically in the context of learned gradient tomography [S1, unofficial]. It combines the BFGS quasi-Newton optimization algorithm with the Moreau envelope smoothing technique to handle L1-based regularization (like Total Variation) in a differentiable manner [S1, unofficial]. The reference implementation uses the 'Hann' filter for FBP initialization and specific parameters (`sigma=0.03`, `lam=0.3`) for Shepp-Logan phantom reconstruction [S1, unofficial].

## Sources
[S1] adler-j/learned_gradient_tomography, https://github.com/adler-j/learned_gradient_tomography, fetched 2026-10-27 (unofficial)
