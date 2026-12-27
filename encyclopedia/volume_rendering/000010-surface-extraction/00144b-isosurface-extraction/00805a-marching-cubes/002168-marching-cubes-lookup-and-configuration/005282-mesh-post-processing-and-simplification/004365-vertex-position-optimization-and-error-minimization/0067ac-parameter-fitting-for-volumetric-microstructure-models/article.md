# Parameter Fitting for Volumetric Microstructure Models

Also called: Fitting template model to surface points, Optimization of FRep parameters

## Overview
This method fits the parameters of a procedural Function Representation (FRep) microstructure template model to a set of 3D points scattered on an object's surface by optimizing an objective function [S1]. It automates the generation of compact, precise volumetric models from point cloud data, eliminating the tedious manual parameterization required for each microstructure instance [S1]. Unlike direct mesh geometry adjustments, this approach optimizes the underlying mathematical volume definition, preserving C1-continuity for lattice models or supporting arbitrary geometry for cellular structures [S1].

## How it works
**Inputs:**
- A set of $N$ surface points $P_s = \{p_s[0], \dots, p_s[N-1]\}$ scattered on the target object's surface [S1].
- A microstructure template model function $f(\mathbf{x}, \mathbf{p})$ defined by a parameter vector $\mathbf{p}$ of length $D$ [S1].
- An objective function type: Least Squares or Decreasing Exponential [S1].
- Optimization hyperparameters: Initial temperature $T_0$, minimum temperature $T_{min}$, cooling reduction factor $r_T$, cooling step interval $N_T$, and convergence tolerance $\epsilon$ [S1].

**Outputs:**
- The optimized parameter vector $\mathbf{p}_{opt}$ that best fits the surface points [S1].

**Data Structures:**
- `points`: Array of $N$ 3D vectors.
- `params`: Array of $D$ floats representing the current model parameters.
- `best_params`: Array of $D$ floats storing the parameters yielding the best objective value found so far [S1].
- `history`: List tracking the last five best objective values for convergence monitoring [S1].

**Formulas:**
1. **Least Squares Objective (Minimization):**
   $$g(\mathbf{p}) = \sum_{i=0}^{N-1} f(p_s[i], \mathbf{p})^2$$
   [S1]

2. **Decreasing Exponential Objective (Maximization):**
   $$g(\mathbf{p}) = \sum_{i=0}^{N-1} e^{\frac{-f^2(p_s[i], \mathbf{p})}{\sigma^2}}$$
   This function acts similarly to counting points within distance $\sigma$ to the surface $f=0$ [S1]. When using this function, the optimization direction is reversed to maximization, and the acceptance criterion signs are inverted accordingly [S1].

**Parameters (Typical Values from [S1]):**
- $\sigma = 10^{-3}$ (for exponential objective) [S1].
- $T_0 = 1000$ (Initial temperature) [S1].
- $T_{min} = 10^{-5}$ (Termination threshold) [S1].
- $\epsilon = 100$ (Convergence tolerance) [S1].
- $r_T = 0.85$ (Cooling schedule reduction factor) [S1].
- $N_T = 200$ (Cooling schedule step interval) [S1].

**Algorithm Steps:**
1. **Initialization:** Randomly initialize the parameter vector $\mathbf{p}$ and set current temperature $T = T_0$ [S1].
2. **Evaluation:** Calculate the objective function value $G_0 = g(\mathbf{p})$ [S1].
3. **Tracking:** Store $G_0$ in `history`. Track the best solution found so far as $G_{OPT}$ and $\mathbf{p}_{OPT}$ [S1].
4. **Optimization Loop:**
   a. Generate a candidate parameter vector $\mathbf{p}'$ by perturbing $\mathbf{p}$ with a random step scaled by $T$ [G].
   b. Calculate $G' = g(\mathbf{p}')$ [S1].
   c. Determine acceptance. For minimization, accept if $G' < G_0$ or with probability $e^{-(G' - G_0)/T}$ [G]. For maximization, invert the comparison and exponent signs per the source specification [S1].
   d. If accepted, update $\mathbf{p} = \mathbf{p}'$ and $G_0 = G'$ [S1].
   e. Increment iteration counter.
   f. **Cooling:** If iteration counter is a multiple of $N_T$, update $T = T \times r_T$ [S1].
   g. **Convergence Check:** Terminate if $T < T_{min}$ or if $G_{OPT} - G_0 < \epsilon$ AND the difference between $G_0$ and the last five best values of $G_0$ do not exceed $\epsilon$ [S1].
5. **Result:** Return `best_params` [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def fit_microstructure(points, model_func, objective_type='exp', 
                       sigma=1e-3, T0=1000, Tmin=1e-5, 
                       epsilon=100, r_T=0.85, N_T=200):
    """
    Fits microstructure parameters to surface points using Simulated Annealing.
    
    Args:
        points: List of 3D points (N, 3).
        model_func: Function f(x, p) returning the scalar field value at x for params p.
        objective_type: 'ls' for Least Squares (minimize), 'exp' for Exponential (maximize).
        sigma: Width parameter for exponential objective.
        T0: Initial temperature.
        Tmin: Minimum temperature.
        epsilon: Convergence tolerance.
        r_T: Cooling factor.
        N_T: Cooling step interval.
        
    Returns:
        best_params: Optimized parameter vector.
    """
    import random
    import math
    
    # 1. Initialize parameters randomly
    D = len(points[0]) if points else 7  # Fallback dimensionality
    current_params = [random.uniform(-1, 1) for _ in range(D)]
    
    # 2. Evaluate initial objective
    current_obj = evaluate_objective(points, current_params, model_func, objective_type, sigma)
    
    best_params = list(current_params)
    best_obj = current_obj
    
    # History for convergence check (last 5 best values)
    history = [current_obj] * 5
    temperature = T0
    iteration = 0
    
    while temperature > Tmin:
        # 3. Generate candidate
        step_scale = temperature * 0.1 
        candidate_params = [p + random.gauss(0, step_scale) for p in current_params]
        
        # 4. Evaluate candidate
        candidate_obj = evaluate_objective(points, candidate_params, model_func, objective_type, sigma)
        
        # 5. Acceptance criterion
        accept = False
        if objective_type == 'ls':
            # Minimization
            if candidate_obj < current_obj:
                accept = True
            else:
                prob = math.exp(-(candidate_obj - current_obj) / temperature)
                if random.random() < prob:
                    accept = True
        else:
            # Maximization (Exponential) - signs inverted per source
            if candidate_obj > current_obj:
                accept = True
            else:
                prob = math.exp(-(current_obj - candidate_obj) / temperature)
                if random.random() < prob:
                    accept = True
        
        if accept:
            current_params = candidate_params
            current_obj = candidate_obj
            
            # Update best if improved
            if objective_type == 'ls':
                if current_obj < best_obj:
                    best_obj = current_obj
                    best_params = list(current_params)
            else:
                if current_obj > best_obj:
                    best_obj = current_obj
                    best_params = list(current_params)
        
        # Update history for convergence check
        history.append(current_obj)
        if len(history) > 5:
            history.pop(0)
            
        # 6. Cooling
        if iteration % N_T == 0:
            temperature *= r_T
            
        # 7. Convergence Check
        # Terminate if T < Tmin OR (G_OPT - G_0 < epsilon AND diff between G_0 and last 5 best <= epsilon)
        if temperature <= Tmin:
            break
            
        current_diff = abs(best_obj - current_obj)
        history_range = max(history) - min(history)
        if current_diff < epsilon and history_range < epsilon:
            break
            
        iteration += 1
        
    return best_params

def evaluate_objective(points, params, model_func, objective_type, sigma):
    total = 0.0
    for p in points:
        f_val = model_func(p, params)
        if objective_type == 'ls':
            total += f_val ** 2
        else:
            # Exponential: maximize sum of e^(-f^2 / sigma^2)
            total += math.exp(-(f_val ** 2) / (sigma ** 2))
    return total
```

**Edge Cases and Pitfalls:**
- **Blending Operations:** Fitting parameters for blending operations (e.g., bounded blend union) is difficult because the parameter space is extremely flat, making optimization hard [S1].
- **Cooling Schedule Sensitivity:** If the cooling schedule is too slow, the algorithm takes a long time to run. If it is too fast, the algorithm may converge to a local optimum [S1].
- **Model Complexity:** Simple cooling schedules (lower $T_0$, smaller $N_T$) work for simple models (slabs) but may fail for complex blended cellular models [S1].

## Operating characteristics
- **Time Complexity:** The algorithm's runtime scales linearly with the number of surface points $N$ and the number of optimization iterations. Each iteration requires evaluating the model function for all points, but the objective function computation is independent per point, allowing straightforward parallelization on multi-core CPUs [S1].
- **Measured Performance:**
    - 7-parameter slab model: 42 iterations, ~20 minutes on a Sun workstation with 2.8GHz Intel Xeon processors [S1].
    - 14-parameter cellular microstructure: 35 iterations, ~10 minutes [S1].
    - 14-parameter cellular microstructure with blending union: 35 iterations, ~20 minutes [S1].
- **Strengths:** The resulting models are extremely compact (10-20 lines of HyperFun or 30-40 lines of C) and provide precise, spatially coherent representations [S1]. FRep parametrization offers robust and dynamic control, including parameter-dependent topological changes [S1].
- **Limitations:** The optimization can get stuck in local optima if the cooling schedule is not tuned correctly. Blending parameters are particularly difficult to fit due to flat parameter spaces [S1].
- **When to use:** When a compact, procedural representation of a complex microstructure is needed from point cloud data, and the underlying geometry can be described by a template model (lattice or cellular) [S1].
- **When not to use:** When high-fidelity surface details that cannot be captured by the template model are required, or when the parameter space is too complex for the optimization to converge reliably [S1].

## Background
The method originates from research on procedural function-based modelling of volumetric microstructures [S1]. It was developed to automate the creation of microstructure models, which is traditionally a tedious manual process [S1]. The approach leverages Function Representation (FRep) models, which can be either lattice-based (offering C1-continuity suitable for blending) or cellular-based (supporting arbitrary geometry) [S1]. The implementation is noted for its simplicity, fitting into very few lines of code in specialized languages like HyperFun or standard C [S1].

## Sources
[S1] Procedural function-based modelling of volumetric microstructures, https://doi.org/10.1016/j.gmod.2011.03.001, fetched 2026-10-26
