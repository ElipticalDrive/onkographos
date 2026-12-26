# Automatic Differentiation (Reverse/Adjoint Mode)

Also called: Adjoint mode, Backward mode, Reverse-Mode AD, Adjoint Differentiation, Reverse-mode derivative, Reverse mode differentiation, Backward-Mode Differentiation, Reverse-Mode Automatic Differentiation, Backward-mode Automatic Differentiation

## Overview
Reverse-mode automatic differentiation (AD) computes the gradient of a scalar loss function with respect to high-dimensional input parameters by propagating sensitivities backward through the computational graph [S1][S2, unofficial]. It solves the problem of efficiently calculating gradients in differentiable volume rendering where the number of unknowns (e.g., voxel densities, transfer function coefficients) is in the millions, while the output is a single scalar loss [S1]. Unlike forward-mode AD, which scales with the number of inputs, reverse-mode AD scales with the number of outputs, making it the standard choice for inverse rendering and optimization tasks [S1][S2, unofficial]. It builds on [Differentiable volume rendering](43-differentiable-volume-rendering.md) by providing the mechanism to compute $\frac{\partial L}{\partial \theta}$ for parameters $\theta$ [G].

## How it works
**Inputs and Outputs:**
*   **Input:** A primal computational graph representing the forward rendering pass and a scalar loss variable $L$ [S3].
*   **Output:** The gradient of the loss with respect to all input variables (e.g., density $\sigma$, color $\mathbf{c}$, camera pose) [S3].

**Data Structures:**
*   **Forward-Backward Map (`fwd_bwds_map`):** A dictionary mapping each variable $v$ in the forward pass to a list of gradient variables $\{g_v\}$ accumulating the partial derivatives $\frac{\partial L}{\partial v}$ [S3].
*   **Function Queue (`func_queue`):** A priority queue storing functions (operations) to be processed in reverse dependency order [S3].

**Numbered Steps:**
1.  **Initialization:** Initialize `fwd_bwds_map` with the loss variable $L$. Set the initial gradient for the loss to 1.0 (the derivative of the loss with respect to itself) [S3].
    $$ \text{fwd\_bwds\_map}[L] = \{1.0\} $$
2.  **Queue Setup:** Identify the function that produced the loss variable (the final operation in the forward pass) and push it to `func_queue` [S3].
3.  **Traversal Loop:** While `func_queue` is not empty:
    a. Pop the next function $f$ from the queue. If $f$ has already been processed, skip it [S3].
    b. Retrieve the output variable $y$ of $f$ and its accumulated gradients $G_y = \text{fwd\_bwds\_map}[y]$ [S3].
    c. Aggregate the gradients for $y$ (e.g., sum pixel-wise if $y$ is a tensor) to obtain the total sensitivity $g_y$ [S3].
    d. Remove $y$ from `fwd_bwds_map` to mark it as processed [S3].
    e. Retrieve the input variables $x_1, \dots, x_k$ of $f$ [S3].
    f. For each input $x_i$:
        i. If $x_i$ does not require gradients, skip it [S3].
        ii. Compute the local gradient contribution $g_{x_i}$ by applying the adjoint rule of $f$ to $g_y$ and $x_i$ [S3]. This is the Vector-Jacobian Product (VJP) step [S1].
        iii. If $g_{x_i}$ is non-zero, add it to `fwd_bwds_map[x_i]` [S3].
        iv. If $x_i$ was produced by another function $f_{prev}$, push $f_{prev}$ to `func_queue` [S3].
4.  **Collection:** After the queue is empty, iterate through `fwd_bwds_map`. For each remaining variable $x$, sum its gradient list to get the final gradient $\frac{\partial L}{\partial x}$ [S3].

**Formulas:**
The core operation is the Vector-Jacobian Product (VJP). If the forward pass computes $y = f(x)$, the reverse pass computes:
$$ \delta x = \delta y^T J_f $$
where $J_f$ is the Jacobian of $f$ [S1]. When available, custom adjoints are generally preferable to checkpointing for high-level constructs to reduce storage and reevaluation overheads [S1].

**Parameters:**
*   **Checkpointing Interval:** The frequency of storing intermediate states to balance memory and recomputation overhead [S1].

**Edge Cases and Pitfalls:**
*   **Memory Usage:** Exhaustive storage of intermediate states is required for standard reverse-mode AD, which can consume terabytes of memory for high-resolution rendering [S1]. This is mitigated by checkpointing (storing only sparse states and recomputing intermediates) [S1]. Automatic recursive usage of checkpointing reduces storage and runtime overheads of a program with $t$ operations to a factor of $O(\log t)$ [S1].
*   **Discontinuities:** Standard AD fails at discontinuities (e.g., Heaviside step functions, visibility changes). Special approximations or custom adjoints are required [S4].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reverse_mode_ad(forward_graph, loss_var):
    # fwd_bwds_map: Variable -> List[Gradient]
    fwd_bwds_map = {}
    # func_queue: List[Function]
    func_queue = []
    
    # 1. Initialize loss gradient
    fwd_bwds_map[loss_var] = [1.0]
    
    # 2. Get the function that created the loss
    loss_func = loss_var.get_creator()
    if loss_func:
        func_queue.append(loss_func)
    
    processed_functions = set()
    
    while func_queue:
        func = func_queue.pop()
        
        # Skip if already processed
        if func in processed_functions:
            continue
        processed_functions.add(func)
        
        # 3. Get output variable and its gradients
        y = func.get_output_var()
        if y not in fwd_bwds_map:
            continue
            
        grad_list_y = fwd_bwds_map[y]
        # Aggregate gradients (e.g., sum for pixel-wise operations)
        gy = sum(grad_list_y)
        
        # Remove y from map to free memory
        del fwd_bwds_map[y]
        
        # 4. Process inputs
        input_vars = func.get_input_vars()
        for i, x in enumerate(input_vars):
            if not x.requires_grad:
                continue
            
            # Compute local gradient (VJP)
            # func.build_bwd implements the specific adjoint rule for 'func'
            gx = func.build_bwd(gy, i)
            
            if not gy:
                continue
                
            if gx is not None and gx != 0:
                if x not in fwd_bwds_map:
                    fwd_bwds_map[x] = []
                fwd_bwds_map[x].append(gx)
                
                # Push creator to queue if it exists
                x_creator = x.get_creator()
                if x_creator:
                    func_queue.append(x_creator)
    
    # 5. Collect final gradients
    final_gradients = {}
    for x, grad_list in fwd_bwds_map.items():
        final_gradients[x] = sum(grad_list)
        
    return final_gradients
```

## Subtopics

### [Adjoint Method](789-adjoint-method.md)
The Adjoint Method is a reverse-mode automatic differentiation technique that computes the gradient of a scalar loss with respect to input parameters (e.g., volume density, transfer function, camera) by propagating adjoint variables backward through the computational graph. It solves the problem of efficiently computing gradients for high-dimensional parameter spaces in differentiable volume rendering, where the number of parameters far exceeds the number of output pixels. Unlike the Forward Method, which scales with the number of parameters, the Adjoint Method's time complexity is independent of the parameter count, scaling instead with the number of operations in the forward pass. It is preferred for optimizing many parameters (e.g., transfer functions) but requires storing intermediate states or using tricks like the Inversion Trick to manage memory. See [Adjoint Method](789-adjoint-method.md).

### [Forward-Mode Automatic Differentiation](853-forward-mode-automatic-differentiation.md)
Forward-mode automatic differentiation (AD) computes derivatives by propagating tangent vectors from input parameters to output variables through the computational graph, evaluating the chain rule locally at each operation. It solves the problem of obtaining exact gradients without the truncation errors of finite differences or the symbolic explosion of symbolic differentiation. Unlike reverse-mode AD (backpropagation), which is efficient for high-dimensional inputs and scalar outputs, forward-mode is efficient when the input dimension is low and the output dimension is high, making it suitable for optimizing a few scene parameters (e.g., camera pose) but infeasible for high-dimensional fields like transfer functions or volumetric densities. See [Forward-Mode Automatic Differentiation](853-forward-mode-automatic-differentiation.md).

### [Neural Field Derivatives via Autograd](1266-neural-field-derivatives-via-autograd.md)
This method computes differential operators (gradient, divergence, Laplacian) of neural field outputs with respect to their spatial inputs using automatic differentiation. It enables supervision on gradient targets by leveraging the computational graph built by the neural network. See [Neural Field Derivatives via Autograd](1266-neural-field-derivatives-via-autograd.md).

### [Differentiable Rendering via Gradient-Based Optimization](1989-differentiable-rendering-via-gradient-based-optimization.md)
An iterative optimization algorithm that updates scene parameters (e.g., volumetric density $\rho$, material properties, geometry, or illumination) to minimize a loss function, typically the Mean Squared Error (MSE) between input reference images $I$ and rendered images $L_{out}$, using gradients computed by a differentiable renderer. It sets itself apart from finite-difference methods by providing exact gradients via automatic differentiation (AD), achieving significant speedups and accuracy improvements, and from purely analytical adjoint methods by leveraging source-to-source AD tools to handle complex procedural materials and neural fields without hand-coded derivatives. See [Differentiable Rendering via Gradient-Based Optimization](1989-differentiable-rendering-via-gradient-based-optimization.md).

### [Automatic Differentiation for Rendering](6806-automatic-differentiation-for-rendering.md)
Automatic Differentiation (AD) for rendering computes the derivatives of interior rendering integrands by applying reverse-mode automatic differentiation directly to the rendering program. It solves the problem of efficiently obtaining gradients for optimization-based inverse rendering by leveraging the fact that discretization commutes with differentiation for smooth interior integrands. Unlike the Adjoint Method, which derives custom adjoint equations for specific rendering paths, AD treats the renderer as a black-box computational graph, allowing the use of existing AD frameworks [G]. See [Automatic Differentiation for Rendering](6806-automatic-differentiation-for-rendering.md).

### [Custom Adjoint Interface](11534-custom-adjoint-interface.md)
The Custom Adjoint Interface is a mechanism in differentiable programming systems that allows users to define custom forward and reverse-mode derivatives for functions, extending standard automatic differentiation (AD) by tracking implicit inputs and outputs (dependencies on global state) in addition to explicit function arguments and return values. It sets itself apart from standard AD interfaces by explicitly monitoring variable accesses during primal evaluation to automatically register implicit dependencies, ensuring correct gradient flow for operations involving global state such as scene parameters or texture lookups. See [Custom Adjoint Interface](11534-custom-adjoint-interface.md).

### [Heaviside Step Derivative Approximation](20427-heaviside-step-derivative-approximation.md)
This method provides a gradient approximation for the Heaviside step function $H(g)$ within reverse-mode automatic differentiation, avoiding the undefined derivative at discontinuities by using a finite difference approximation derived from intermediate forward-pass values. It sets itself apart from standard Analytic Differentiation (AD) by handling step functions and boolean operators (rewritten via De Morgan’s law) where AD rules fail or require complex custom adjoints, while maintaining $O(1)$ complexity relative to the number of parameters, unlike naive finite difference which scales as $O(n)$. See [Heaviside Step Derivative Approximation](20427-heaviside-step-derivative-approximation.md).

### [LRB-3-pass](23400-lrb-3-pass.md)
LRB-3-pass is a constant-memory reverse-mode differentiable light tracing method that retains all per-path sensor connections by introducing a third traversal to precompute and consume adjoint-weighted radiance sums. It matches naive reverse-mode automatic differentiation in gradient quality (expectation) without the variance penalty of reservoir-based approximations, at the cost of an additional path replay. See [LRB-3-pass](23400-lrb-3-pass.md).

### Efficient Ternary Select Operator
An extended primitive in the DSL for the ternary if/select operator, designed to differentiate it using a similar number of registers to the AD rule while maintaining first-order correctness, avoiding register spilling caused by the multiplication rule's extra samples [S4]. The compiler applies static analysis before multiplication; if both arguments are statically continuous, it switches to AD [S4]. The ternary if/select operator is frequently expressed as multiplications of discontinuous values using minimum DSL syntax because branching values can be discontinuous or conditions are expanded into multiplications of step functions using De Morgan's rule [S4]. Appendix C of the source contains details of the specialized optimizations [S4].

## Operating characteristics
**Time and Memory Complexity:**
*   **Time:** The time complexity of reverse-mode AD is proportional to the number of operations in the forward pass, $O(N)$, where $N$ is the number of primitives [S1][S2, unofficial]. It is independent of the number of input parameters, making it efficient for high-dimensional inputs [S1].
*   **Memory:** Standard reverse-mode AD requires storing all intermediate states, leading to $O(N)$ memory usage. This can be prohibitive for large scenes. Checkpointing reduces storage and runtime overheads of a program with $t$ operations to a factor of $O(\log t)$ with recursive usage [S1].

**Measured Performance:**
*   Performance depends heavily on the hardware (GPU vs. CPU) and the efficiency of the AD framework (e.g., JAX, PyTorch, Dr.Jit) [S1][S2, unofficial].
*   Register spilling can occur with complex operators (like the ternary select operator) if not optimized, leading to slower run-times [S4].

**Scaling:**
*   Scales with the number of operations in the forward pass, independent of the number of input parameters [S1][S2, unofficial].
*   Forward-mode scales with the number of inputs, while reverse-mode scales with the number of outputs [S1].

**Strengths and Limitations:**
*   **Strengths:** Exact gradients (no finite difference error), efficient for high-dimensional inputs, leverages existing AD frameworks [S1, S4].
*   **Limitations:** High memory consumption without checkpointing, struggles with discontinuities (requires custom adjoints or approximations) [S1, S4].

**When to Use:**
*   Use when the number of parameters is large (e.g., volume density fields, transfer functions) and the loss is scalar [S1][S2, unofficial].
*   Use when exact gradients are required for optimization [S4].

**When Not to Use:**
*   Do not use when the number of inputs is small and outputs are high-dimensional (use Forward-Mode AD) [S1][S2, unofficial].
*   Do not use if memory is extremely constrained and checkpointing is not feasible [S1].

## Background
Reverse-mode automatic differentiation was described in the Dr.Jit documentation and is a core concept in differentiable rendering [S1][S2, unofficial]. It is based on the chain rule of calculus and has been used in optimization and physics simulations for decades [S1]. The term "adjoint" is often used interchangeably, particularly in the context of solving inverse problems and differential equations [S1]. Referenced in documentation for frameworks like Mitsuba 3 and Sionna RT [S2, unofficial].

## Sources
[S1] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S2] Differentiable ray tracing — from paths to gradients | Bai Liping, https://bailiping.com/differentiable-ray-tracing/, fetched 2026-10-28 (unofficial)
[S3] Dressi: A Hardware‐Agnostic Differentiable Renderer with Reactive Shader Packing and Soft Rasterization, https://doi.org/10.1111/cgf.14455, fetched 2026-10-29
[S4] A δ, https://doi.org/10.1145/3528223.3530125, fetched 2026-10-30
