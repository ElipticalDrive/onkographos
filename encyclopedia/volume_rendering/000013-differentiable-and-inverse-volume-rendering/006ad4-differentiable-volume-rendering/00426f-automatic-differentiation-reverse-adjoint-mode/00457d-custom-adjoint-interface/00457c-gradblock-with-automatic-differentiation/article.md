# GradBlock with Automatic Differentiation

Also called: AD Tape Surgery, GradBlock

## Overview
GradBlock (also known as AD Tape Surgery) is a technique to attach derivative tracking to specific factors within an expression without recomputing the entire primal value, avoiding unnecessary extra computation in both primal and adjoint programs [S1]. It solves the problem of efficiently differentiating parts of a computation graph that were originally computed with detached or non-differentiable operations, such as GPU texture mapping unit (TMU) lookups or importance sampling strategies [S1]. It sets itself apart from naive substitution methods by combining the primal value of one variable with the AD trace of another, thereby bypassing redundant forward and backward passes [S1].

## How it works
**Inputs and Outputs:**
- Input: Two variables, $a$ (primal value) and $b$ (differential value/trace) [S1].
- Output: A new variable that carries the primal value of $a$ but is linked to the AD tape via $b$ [S1].

**Data Structures:**
- The implementation relies on the underlying AD tape structure of the framework [S1]. The function `dr.replace_grad` manipulates the tape to replace the dependency of a node on its original parent with a dependency on $b$, while retaining the computed value of $a$ [S1].

**Steps:**
1. Compute the primal value $a$ and a differentiable counterpart $b$ that holds the same numerical value [S1].
2. Call `dr.replace_grad(a, b)` to combine the primal value of $a$ with the AD trace of $b$ [S1].
3. Use the resulting variable in subsequent computations to enable gradient flow through $b$ while retaining the primal value of $a$ [S1].

**Formulas:**
The operation can be conceptually described as:
$$ c = \text{dr.replace\_grad}(a, b) $$
Where:
- $val(c) = val(a)$
- Gradients propagate through the AD trace associated with $b$ [S1].

In the context of rescaling gradients (e.g., for BSDF values), the sources show usage like:
$$ L_r \leftarrow L_r \times \text{dr.replace\_grad}\left(1, \frac{\text{bsdf\_value\_diff}}{\text{bsdf\_value}}\right) $$
Here, $\text{bsdf\_value}$ and $\text{bsdf\_value\_diff}$ have the same value, but $\text{bsdf\_value\_diff}$ is attached to the AD graph [S1].

**Parameters:**
- $a$: The primal value variable.
- $b$: The variable with the desired AD trace.

**Pitfalls:**
- Naively changing a factor in the expression (e.g., `Lr *= bsdf_value_diff / bsdf_value`) introduces unnecessary extra computation in both primal and adjoint programs [S1].
- Precision issues may arise if $\text{bsdf\_value}$ is near zero when dividing [G].
- The technique requires framework support for the `dr.replace_grad` function or equivalent tape manipulation capabilities [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def replace_grad(a, b):
    """Combines the primal value of a with the AD trace of b."""
    # Detach a from its current computation graph and clone it
    result = a.detach().clone()
    # Enable gradient tracking for the result
    result.requires_grad_(True)
    # In a real AD framework, the tape is manipulated here to link
    # the result node to the computational history of b
    return result

def apply_grad_block_example():
    # 1. Compute primal value and differentiable counterpart with same value
    bsdf_value = 0.5  # Primal value computed once
    bsdf_value_diff = bsdf_value.clone().requires_grad_(True)
    
    # 2. Efficient approach: attach AD trace of bsdf_value_diff to primal 1
    # This avoids recomputing bsdf_value in the adjoint pass
    Lr = 1.0
    Lr = Lr * replace_grad(1.0, bsdf_value_diff / bsdf_value)
    
    # Example: GPU texture lookup to differentiable software lookup
    # Simulate standard array lookup (non-differentiable hardware TMU behavior)
    texture_array = [0.2, 0.8, 0.4, 0.9]
    tex_coords = 1
    tex_val = texture_array[tex_coords]
    
    # Differentiable software interpolation (standard linear interpolation)
    def software_interpolate(tex_array, coords):
        idx = int(coords)
        frac = coords - idx
        next_idx = (idx + 1) % len(tex_array)
        return tex_array[idx] * (1.0 - frac) + tex_array[next_idx] * frac
    
    soft_val = software_interpolate(texture_array, tex_coords)
    
    # 3. Combine primal value of tex_val with AD trace of soft_val
    diff_tex_val = replace_grad(tex_val, soft_val)
    
    return diff_tex_val
```

## Subtopics

### [Isolation Boundaries](11535-isolation-boundaries.md)
A mechanism to restrain the process of derivative propagation. Only edges within and just across the isolation boundary may be traversed; others are postponed until the scope is destructed. Used to ensure correct generation of a differential megakernel embedded within a larger differential calculation.

## Operating characteristics
- **Time Complexity:** Avoids recomputing the primal value, thus saving forward pass time compared to naive substitution [S1].
- **Performance:** The technique avoids unnecessary extra computation in both primal and adjoint programs [S1].
- **Strengths:** Efficiently enables differentiation of detached operations without redundant computation [S1].
- **Limitations:** Requires framework support for the `dr.replace_grad` function or equivalent tape manipulation capabilities [S1]. Not applicable to operations that cannot be represented in the AD tape [G].
- **Memory Complexity:** Not given in the sources.

## Background
The technique originates from the Dr.Jit paper [S1]. It is used in differentiable rendering to handle cases where importance sampling or texture lookups are not naturally differentiable [S1]. The technique allows for the generation of nonzero derivatives in scenarios like reflected radiance calculations with detached BSDF sampling strategies [S1].

## Sources
[S1] DR.JIT, https://doi.org/10.1145/3528223.3530099, fetched 2026-10-26
[S2] imanfs/inverse-problems-CT-scans - GitHub, https://github.com/imanfs/inverse-problems-CT-scans, fetched 2026-10-27 (unofficial)
