# Iterative Ray Casting with Adaptive Step Size

Also called: Iterative Marching

## Overview
Iterative Ray Casting with Adaptive Step Size is an iterative ray marching algorithm that advances rays along a direction, dynamically adjusting step size based on function classification and convergence checks, supporting multiple implicit functions [S1, unofficial]. It solves the problem of efficiently finding surface intersections for multiple rays simultaneously by adapting step sizes to local geometry and convergence criteria [S1, unofficial]. Unlike static ray marching, it grows steps in empty space and shrinks them near surfaces to balance speed and precision [S1, unofficial]. It builds on [Adaptive SDF Ray Marching with Cell Acceleration](3714-adaptive-sdf-ray-marching-with-cell-acceleration.md) by removing the spatial acceleration structure in favor of a purely iterative, function-evaluation-driven approach suitable for neural implicit queries [G].

## How it works
The algorithm processes a batch of rays in parallel [S1, unofficial]. It maintains the state of each ray (validity, current position, step size) and iteratively advances them until they hit a surface, exceed the maximum distance, or reach the maximum step count [S1, unofficial].

### Inputs and Outputs
**Inputs:**
- `root`: Ray origins, shape $(N, 3)$ [S1, unofficial].
- `dir`: Ray directions, shape $(N, 3)$ [S1, unofficial].
- `funcs_tuple`: A tuple of implicit function evaluators. Each function takes parameters and a position, returning a scalar SDF value [S1, unofficial].
- `params`: Parameters for the implicit functions [S1, unofficial].
- `max_dist`: Maximum ray distance [S1, unofficial].
- `n_max_step`: Maximum number of iterations per ray [S1, unofficial].
- `n_substeps`: Number of substeps per iteration [S1, unofficial].
- `interval_init_size`: Initial step size relative to `max_dist` [S1, unofficial].
- `hit_eps`: Convergence epsilon for sign change detection [S1, unofficial].
- `interval_grow_fac`: Factor to increase step size when safe [S1, unofficial].
- `interval_shrink_fac`: Factor to decrease step size when unsafe [S1, unofficial].
- `safety_factor`: Multiplier applied to step size to ensure safety [S1, unofficial].

**Outputs:**
- `hit_id`: Index of the function that was hit for each ray, or -1 if no hit [S1, unofficial].
- `hit_t`: Distance along the ray where the hit occurred [S1, unofficial].
- `hit_normal`: Normal vector at the hit point [G].
- `valid`: Boolean mask indicating which rays successfully terminated with a valid result [S1, unofficial].

### Data Structures
- `curr_t`: Array of shape $(N)$, current distance along the ray [S1, unofficial].
- `curr_valid`: Array of shape $(N)$, boolean mask of active rays [S1, unofficial].
- `step_size`: Array of shape $(N)$, current step size for each ray [S1, unofficial].
- `curr_count`: Array of shape $(N)$, step counter for each ray [S1, unofficial].
- `is_hit`: Array of shape $(N)$, boolean mask indicating if a hit was detected in the current iteration [S1, unofficial].
- `hit_id`: Array of shape $(N)$, stores the ID of the function that caused the hit [S1, unofficial].

### Parameters
- `hit_eps`: Default 0.001 [S1, unofficial].
- `max_dist`: Default 10.0 [S1, unofficial].
- `n_max_step`: Default 512 [S1, unofficial].
- `n_substeps`: Default 1 [S1, unofficial].
- `safety_factor`: Default 0.98 [S1, unofficial].
- `interval_grow_fac`: Default 1.5 [S1, unofficial].
- `interval_shrink_fac`: Default 0.5 [S1, unofficial].
- `interval_init_size`: Default 0.1 [S1, unofficial].

### Algorithm Steps
1. **Initialization**: Set `curr_t` to 0, `step_size` to `interval_init_size * max_dist`, `curr_valid` to all `True`, and `curr_count` to 0 [S1, unofficial].
2. **Iteration Loop**: While `sum(curr_valid) > 0` and `curr_count < n_max_step`:
   a. **Substep Loop** (repeat `n_substeps` times):
      i. Calculate positions: $$ pos\_start = root + curr\_t \times dir $$ and $$ pos\_eps = root + (curr\_t + hit\_eps) \times dir $$ [S1, unofficial].
      ii. Evaluate functions: $$ val\_start = func(params, pos\_start) $$ and $$ val\_eps = func(params, pos\_eps) $$ for each function in `funcs_tuple` [S1, unofficial].
      iii. Detect hits: $$ this\_is\_hit = \text{sign}(val\_start) \neq \text{sign}(val\_eps) $$ [S1, unofficial]. If true, set `hit_id` to the function ID and set `is_hit` to `True` [S1, unofficial].
   b. **Update Step Size**: If `can_step` (no hit detected in this iteration), `step_size *= interval_grow_fac`; else `step_size *= interval_shrink_fac` [S1, unofficial]. Clip `step_size` to `a_min=hit_eps` [S1, unofficial].
   c. **Advance Ray**: $$ curr\_t = curr\_t + step\_size $$ and $$ curr\_count = curr\_count + 1 $$ [G].
   d. **Check Termination**: $$ is\_miss = curr\_t > max\_dist $$ and $$ is\_count\_terminate = curr\_count \ge n\_max\_step $$ [S1, unofficial]. $$ terminated = (is\_hit \lor is\_miss \lor is\_count\_terminate) \land curr\_valid $$ [S1, unofficial].
   e. **Write Results**: Write results to output arrays using indices where `terminated` is `True`, using `mode='drop'` to avoid overwriting [S1, unofficial].
   f. **Update Validity**: $$ curr\_valid = curr\_valid \land \lnot terminated $$ [S1, unofficial]. If `sum(curr_valid) == 0`, break loop [S1, unofficial].

### Pseudocode
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import jax.numpy as jnp

def iterative_ray_casting(root, dir, funcs_tuple, params, max_dist=10.0, n_max_step=512, 
                          n_substeps=1, interval_init_size=0.1, hit_eps=0.001, 
                          interval_grow_fac=1.5, interval_shrink_fac=0.5, safety_factor=0.98):
    root = jnp.asarray(root)
    dir = jnp.asarray(dir)
    N = root.shape[0]
    
    curr_t = jnp.zeros(N)
    curr_valid = jnp.ones(N, dtype=bool)
    curr_count = jnp.zeros(N, dtype=int)
    step_size = jnp.full(N, interval_init_size * max_dist)
    
    hit_id = jnp.full(N, -1, dtype=int)
    hit_t = jnp.full(N, max_dist)
    hit_normal = jnp.zeros((N, 3))
    
    for step in range(n_max_step):
        if not jnp.any(curr_valid):
            break
            
        is_hit = jnp.zeros(N, dtype=bool)
        
        for substep in range(n_substeps):
            pos_start = root + curr_t[:, None] * dir
            pos_eps = root + (curr_t + hit_eps)[:, None] * dir
            
            for func_id, func in enumerate(funcs_tuple):
                val_start = func(params, pos_start)
                val_eps = func(params, pos_eps)
                
                this_is_hit = jnp.sign(val_start) != jnp.sign(val_eps)
                is_hit = is_hit | this_is_hit
                hit_id = jnp.where(this_is_hit, func_id, hit_id)
        
        can_step = ~is_hit
        step_size = jnp.where(can_step, step_size * interval_grow_fac, step_size * interval_shrink_fac)
        step_size = jnp.clip(step_size, a_min=hit_eps)
        
        curr_t = curr_t + step_size
        curr_count = curr_count + 1
        
        is_miss = curr_t > max_dist
        is_count_terminate = curr_count >= n_max_step
        terminated = (is_hit | is_miss | is_count_terminate) & curr_valid
        
        # Write results using mode='drop' logic (conditional update)
        hit_t = jnp.where(terminated, curr_t, hit_t)
        # hit_normal computation not provided in sources [G]
        
        curr_valid = curr_valid & ~terminated
        if jnp.sum(curr_valid) == 0:
            break
            
    return hit_id, hit_t, hit_normal, curr_valid
```

### Edge Cases and Pitfalls
- **Precision**: Use `hit_eps` to avoid infinite loops when the ray is very close to a surface [S1, unofficial].
- **Boundaries**: Rays that have hit or exceeded `max_dist` are marked as invalid to prevent further computation, but their results are written to output buffers using `mode='drop'` to handle potential index collisions or sparse writes [S1, unofficial].
- **Degenerate Input**: If `funcs_tuple` is empty, the algorithm will terminate immediately with no hits [G]. If `root` or `dir` contain invalid values (e.g., NaN), the results will be undefined [G].

## Operating characteristics
- **Time Complexity**: Not given in the sources.
- **Memory Complexity**: Not given in the sources.
- **Performance**: Not given in the sources.
- **Strengths**: Not given in the sources.
- **Limitations**: Not given in the sources.
- **When to Use**: Not given in the sources.
- **When Not to Use**: Not given in the sources.

## Background
The algorithm is designed to work with neural implicit representations, where the SDF is evaluated by a neural network [S1, unofficial]. It supports multiple implicit functions and dynamically adjusts step sizes based on function classification and convergence checks [S1, unofficial].

## Sources
[S1] nmwsharp/neural-implicit-queries, https://github.com/nmwsharp/neural-implicit-queries, fetched 2026-11-04 (unofficial)
