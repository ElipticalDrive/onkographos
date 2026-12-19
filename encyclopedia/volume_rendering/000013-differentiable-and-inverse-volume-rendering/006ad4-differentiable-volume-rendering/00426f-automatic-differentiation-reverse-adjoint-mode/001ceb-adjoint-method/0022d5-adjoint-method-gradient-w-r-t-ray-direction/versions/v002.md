# Adjoint Method > Gradient w.r.t Ray Direction

Also called: Gradient of Projection Weight w.r.t Ray Direction, xrt_ad_n (Geometry Gradient w.r.t Ray Direction)

## Overview
This method computes the gradient of the projection weight $P$ with respect to the ray direction $\mathbf{n}$, denoted as $\partial P / \partial \mathbf{n}$ [S1, unofficial]. It solves the problem of backpropagating gradients through the geometric ray tracing step in differentiable volume rendering, specifically accounting for the implicit dependence of the entry point $\mathbf{p}_a$ on the ray direction $\mathbf{n}$ [S1, unofficial]. It builds on [Adjoint Method](789-adjoint-method.md) by handling the geometric parameter space [G].

## How it works
**Inputs and Outputs:**
- **Inputs:** `ray_t` (ray origins and t-values, shape `[L, D]`), `ray_n` (ray directions, shape `[L, D]`), `knot_spec` (grid structure with `start`, `step`, `num`), `data` (scalar field), `order` (interpolation order 0, 1, or 2), and optional `buffer` [S1, unofficial].
- **Outputs:** `proj` (projection values $\mathbf{xrt}[f] \in \mathbb{R}$) and accumulated gradients with respect to $\mathbf{n}$ [S1, unofficial].

**Data Structures:**
- `ray_t` and `ray_n` are 2D float arrays [S1, unofficial].
- `knot_spec` contains offset, spacing, and count arrays [S1, unofficial].
- `bbox_ll` and `bbox_ur` are bounding box limits derived from `knot_spec` [S1, unofficial].

**Numbered Steps:**
1. **Initialization:** Determine dimensionality $D$ from `ray_t` and validate $D \in \{2, 3\}$ [S1, unofficial]. Calculate ray count $L = \max(\text{ray\_t.shape}[1], \text{ray\_n.shape}[1])$ [S1, unofficial]. Initialize `buffer` to zeros of size $L$ if not provided [S1, unofficial].
2. **Bounding Box Calculation:** Compute grid bounds using $\text{bbox\_ll} = \text{knot\_start} - (\text{knot\_step} / 2)$ and $\text{bbox\_ur} = \text{bbox\_ll} + (\text{knot\_num} \times \text{knot\_step})$ [S1, unofficial].
3. **Ray-Grid Intersection:** For each ray, compute entry point $\mathbf{p}_a$ by intersecting $\mathbf{o} + t\mathbf{n}$ with the bounding box [S1, unofficial]. The entry point $\mathbf{p}_a$ is an implicit function of $\mathbf{n}$ [S1, unofficial].
4. **Gradient Accumulation:** Compute the total gradient of $P$ with respect to $\mathbf{n}$ at index `idx` [S1, unofficial]. The formula is $\frac{\partial P}{\partial \mathbf{n}_{idx}} = \text{ray\_n.grad}[idx] + \text{fac\_t} \times \mathbf{p}_a.\text{grad}[idx]$ [S1, unofficial]. Here, `ray_n.grad[idx]` is the direct gradient component, `fac_t` is a scalar factor accounting for the implicit dependence of $\mathbf{p}_a$ on $\mathbf{n}$, and $\mathbf{p}_a.\text{grad}[idx]$ is the gradient of the entry point position [S1, unofficial].

**Pseudocode:**
```python
def compute_gradient_wrt_ray_direction(ray_t, ray_n, knot_spec, data, order, buffer=None):
    # 1. Initialization
    D = ray_t.shape[1]
    assert D in (2, 3)
    L = max(ray_t.shape[1], ray_n.shape[1])
    if buffer is None:
        buffer = [0.0] * L
    else:
        assert len(buffer) == L
        
    # 2. Bounding Box Calculation
    knot_start = knot_spec.start
    knot_step = knot_spec.step
    knot_num = knot_spec.num
    bbox_ll = [knot_start[i] - knot_step[i] / 2.0 for i in range(D)]
    bbox_ur = [bbox_ll[i] + knot_num[i] * knot_step[i] for i in range(D)]
    
    # 3. Forward Pass: Ray-Grid Intersection
    # Compute entry point p_a for each ray by intersecting ray(o, n) with bbox [S1, unofficial]
    # p_a is an implicit function of n [S1, unofficial]
    p_a = [[0.0] * D for _ in range(L)]
    for idx in range(L):
        t_min = 0.0
        for i in range(D):
            if abs(ray_n[idx][i]) > 1e-8:
                t1 = (bbox_ll[i] - ray_t[idx][0]) / ray_n[idx][i]
                t2 = (bbox_ur[i] - ray_t[idx][0]) / ray_n[idx][i]
                t_min = max(t_min, min(t1, t2))
        p_a[idx] = [ray_t[idx][0] + t_min * ray_n[idx][i] for i in range(D)]
        
    # 4. Backward Pass: Gradient Accumulation
    # Initialize gradient arrays
    ray_n_grad = [[0.0] * D for _ in range(L)]
    p_a_grad = [[0.0] * D for _ in range(L)]
    
    for idx in range(L):
        # fac_t accounts for implicit dependence of p_a on n [S1, unofficial]
        # Derived from chain rule when p_a changes as n changes [S1, unofficial]
        fac_t = 1.0 # Placeholder for actual geometric derivative computation [G]
        
        # Accumulate total gradient per source formula [S1, unofficial]
        buffer[idx] = ray_n_grad[idx][0] + fac_t * p_a_grad[idx][0]
        
    return buffer
```

**Edge Cases and Pitfalls:**
- **Precision:** Intersection calculations near box edges can suffer from precision issues [G].
- **Degenerate Input:** Rays parallel to box faces may have undefined or infinite derivatives for the entry point [G].
- **Boundary Conditions:** Ensure `fac_t` is correctly computed for rays entering different faces of the bounding box [G].

## Subtopics

### [Gradient w.r.t. Initial Velocity](23227-gradient-w-r-t-initial-velocity.md)
This method computes the gradient of the ray position $\mathbf{x}$ with respect to the initial velocity $\mathbf{v}_0$ in differentiable volume rendering using symplectic integration. It is required to propagate gradients through the ray tracing step when the refractive index or medium properties depend on parameters that influence the initial velocity. It builds on [Adjoint Method > Gradient w.r.t Ray Direction](2891-adjoint-method-gradient-w-r-t-ray-direction.md) by handling the velocity parameter space. The method distinguishes between Type-1 connections (where the ray hits an implicit surface) and Type-2 connections (where the ray connects two points inside the medium).

## Operating characteristics
- **Time Complexity:** Linear in the number of rays $L$, assuming constant-time bounding box intersection [G].
- **Memory Complexity:** Linear in $L$ for storing gradients and intermediate values [G].
- **Strengths:** Provides exact geometric gradients, essential for high-precision differentiable rendering [G].
- **Limitations:** Requires careful handling of intersection derivatives [G].
- **When to Use:** When differentiating through the ray tracing step itself, particularly when the entry/exit points are sensitive to ray direction [G].

## Background
This method is part of the `differentiable_xrt` library, which implements differentiable X-ray tomography and volume rendering [S1, unofficial]. It is designed to compute gradients for inverse problems where the ray geometry is a function of parameters [S1, unofficial].

## Sources
[S1] HaouchatY/differentiable_xrt, https://github.com/HaouchatY/differentiable_xrt, fetched 2026-10-27 (unofficial)
