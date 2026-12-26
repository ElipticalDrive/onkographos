# Multiphase Signed Distance Field

Also called: Multiphase SDF

## Overview
Multiphase Signed Distance Fields (MP-SDFs), also known as the PhaseTree, extend classical signed distance functions by integrating phase information directly into a construction tree, enabling the native representation of multi-material and multiphase objects [S1]. Unlike standard SDFs that model a single scalar field, MP-SDFs maintain a vector of phase functions $\Phi(\mathbf{p}) = (\phi_1(\mathbf{p}), \dots, \phi_n(\mathbf{p}))$ that partition space into distinct material regions while preserving the 1-Lipschitz property required for algorithmic compatibility with Sphere Tracing [S1]. This approach supports constructive solid geometry (CSG) workflows and novel operators like thin shells and phase merging, which are not directly supported by monolithic SDF representations [S1].

## How it works
### Inputs and Outputs
*   **Input:** A construction tree (PhaseTree) where leaves are monophase SDFs or standard SDF primitives, and internal nodes are operators (conversion, thin shell, merging, combination) [S1].
*   **Output:** A multiphase field $\Phi: \mathbb{R}^3 \to \mathbb{R}^n$ and an associated empty-phase function $\phi_0$, allowing ray marching to determine both geometry and material identity [S1].

### Data Structures
The core data structure is the PhaseTree, a binary or n-ary tree where each node evaluates to a multiphase model [S1].
*   **Leaf Node:** Represents a monophase SDF $f$ [S1]. It is converted into a multiphase model with $n$ phases using the Set $k$ conversion operator [S1].
*   **Internal Node:** Represents an operator combining child nodes [S1]. It maintains the 1-Lipschitz property if its children do and the operator is Lipschitz-preserving [S1].
*   **Phase Vector:** At any point $\mathbf{p}$, the state is defined by the vector $\Phi(\mathbf{p}) = [\phi_1(\mathbf{p}), \dots, \phi_n(\mathbf{p})]$ [S1].

### Definitions and Invariants
The MP-SDF model relies on the **Single-Negative-Phase Invariant**: for any point $\mathbf{p} \in \mathbb{R}^3$, there exists a unique index $k \in [1, n]$ such that $\phi_k(\mathbf{p}) < 0$ [S1]. If no phase is negative, the point is in the empty region $\Omega_0$ [S1].

The **Phase Type** $\mu(\mathbf{p})$ at a point is the index of the minimum phase function value:
$$ \mu(\mathbf{p}) = \arg \min_{i \in [1,n]} \phi_i(\mathbf{p}) $$
If $\min_i \phi_i(\mathbf{p}) > 0$, then $\mu(\mathbf{p}) = 0$ (empty space) [S1].

The **Phase Regions** $\Omega_i$ are defined as the partition of space where phase $i$ is negative and all other phases $j \neq i$ are positive:
$$ \Omega_i = \{\mathbf{p} \in \mathbb{R}^3 \mid \phi_i(\mathbf{p}) < 0, \text{ and } \phi_j(\mathbf{p}) > 0 \forall j \neq i\} $$
The **Empty Region** $\Omega_0$ consists of points not belonging to any phase:
$$ \Omega_0 = \mathbb{R}^3 - \bigcup_{i \in [1,n]} \Omega_i - \bigcup_{(i,j) \in \text{Interfaces}} \Omega_{ij} $$
The signed distance to the outside (empty space) is computed as:
$$ \phi_0(\mathbf{p}) = - \min_{i \in [1,n]} \phi_i(\mathbf{p}) $$
Inside the object union (within a phase region $\Omega_i$), $\phi_i(\mathbf{p}) < 0$ implies $\phi_0(\mathbf{p}) > 0$, while in empty space all $\phi_i(\mathbf{p}) > 0$ implies $\phi_0(\mathbf{p}) < 0$ [S1].

The **Interface** between phase $i$ and $j$ is the set of points where both phase functions are zero:
$$ \Omega_{ij} = \{\mathbf{p} \in \mathbb{R}^3 \mid \phi_i(\mathbf{p}) = 0 \text{ and } \phi_j(\mathbf{p}) = 0\} $$
At these interfaces, the gradients $\nabla \phi_i$ and $\nabla \phi_j$ are collinear, ensuring consistent normal directions $\mathbf{n}_i(\mathbf{p}) = -\mathbf{n}_j(\mathbf{p})$ [S1].

### Operators
The PhaseTree supports several operators. All operators described below preserve the 1-Lipschitz property if their inputs are 1-Lipschitz [S1].

#### 1. Set $k$ Conversion Operator
Converts a standard SDF $f$ into a multiphase model where phase $k$ is $f$ and all other phases $i \neq k$ are infinity [S1]. This allows standard SDF sub-trees to be integrated into the multiphase framework [S1].
$$ \Phi = \begin{cases} \phi_k = f \\ \phi_i = \infty \quad \forall i \neq k \end{cases} $$
Defining $\phi_i(\mathbf{p}) = \infty$ indicates that phase $i$ does not exist at $\mathbf{p}$ [S1].

#### 2. Thin Shell Operator
Generates two phases from a control shape SDF $f$ and a thickness parameter $t$ [S1]. Phase $i$ defines the shell volume where $\phi_i(\mathbf{p}) < 0$, and phase $j$ defines the complementary region [S1].
$$ \Phi = \begin{cases} \phi_i = |f(\mathbf{p})| - t \\ \phi_j = f + t \end{cases} $$
Here, $t$ is the thickness of the generated shell [S1]. The shell exists where $\phi_i < 0$ [S1].

#### 3. Phase Merging Operator
Fuses a subset of phases $\mathcal{K}$ into a single standard SDF $f$ [S1]. This is useful for applying single-phase algorithms to a subset of materials [S1].
$$ f = \min_{i \in \mathcal{K}} \phi_i $$
The resulting function $f$ is 1-Lipschitz [S1]. However, $f(\mathbf{p}) = 0$ at the interfaces $\partial\Omega_{ij}$ between the original phases in $\mathcal{K}$, which may require handling for smooth rendering or further operations [S1].

#### 4. Under Operator ($\cup_-$)
A non-commutative combination operator that performs a union of phases while replacing the phases of the first argument with those of the second [S1]. It is defined as:
$$ \mathcal{A} \cup_- \mathcal{B} = \left\{ (\mathcal{A}_i \cup \mathcal{B}_i) - \bigcup_{j \neq i} \mathcal{B}_j \right\}_{i \in [1, n]} $$
The corresponding phase functions for the result are computed as:
$$ \forall i \in [1, n], \quad \phi_i = \max(\min(\phi_{\mathcal{A}_i}, \phi_{\mathcal{B}_i}), -\min(\phi_{\mathcal{B}_i})) $$
This operator allows for complex layering and material replacement effects [S1].

### Pseudocode
The following Python-like pseudocode implements the evaluation of a multiphase SDF at a point $\mathbf{p}$, assuming a tree structure where each node has an `evaluate` method.

```python
import numpy as np

def evaluate_node(node, p):
    """
    Evaluates a PhaseTree node at point p.
    Returns a numpy array of size n_phases + 1: [phi_1, ..., phi_n, phi_0].
    """
    if node.is_leaf():
        f = node.sdf_value(p)
        k = node.phase_index  # 1-based index
        phi = np.full(node.n_phases, np.inf)
        phi[k - 1] = f
        phi_0 = -np.min(phi)
        return np.append(phi, phi_0)
    
    elif node.op == 'under':
        phi_a = evaluate_node(node.left, p)
        phi_b = evaluate_node(node.right, p)
        phases_a = phi_a[:-1]
        phases_b = phi_b[:-1]
        result_phases = np.zeros(node.n_phases)
        for i in range(node.n_phases):
            result_phases[i] = max(min(phases_a[i], phases_b[i]), -np.min(phases_b))
        phi_0 = -np.min(result_phases)
        return np.append(result_phases, phi_0)
        
    elif node.op == 'thin_shell':
        f = node.left.sdf_value(p)
        t = node.thickness
        i_idx = node.phase_i - 1
        j_idx = node.phase_j - 1
        phi = np.full(node.n_phases, np.inf)
        phi[i_idx] = abs(f) - t
        phi[j_idx] = f + t
        phi_0 = -np.min(phi)
        return np.append(phi, phi_0)
        
    elif node.op == 'merge':
        # Fuses a subset of phases into a single SDF
        k_indices = node.merge_indices  # 0-based indices of phases to merge
        merged_val = np.inf
        for idx in k_indices:
            merged_val = min(merged_val, evaluate_node(node.children[idx], p)[idx])
        phi = np.full(node.n_phases, np.inf)
        phi[k_indices[0]] = merged_val
        phi_0 = -np.min(phi)
        return np.append(phi, phi_0)
        
    else:
        raise ValueError(f"Unknown operator: {node.op}")

def compute_normal(tree, p, phase_idx):
    """Computes the normal via central finite differences on the active phase."""
    eps = 1e-4
    dx = np.array([eps, 0.0, 0.0])
    dy = np.array([0.0, eps, 0.0])
    dz = np.array([0.0, 0.0, eps])
    phi_p = evaluate_node(tree, p)[phase_idx - 1]
    phi_x = evaluate_node(tree, p + dx)[phase_idx - 1]
    phi_y = evaluate_node(tree, p + dy)[phase_idx - 1]
    phi_z = evaluate_node(tree, p + dz)[phase_idx - 1]
    grad = np.array([(phi_x - phi_p) / eps, (phi_y - phi_p) / eps, (phi_z - phi_p) / eps])
    return grad / np.linalg.norm(grad)

def ray_march_mp_sdf(origin, direction, tree, max_steps=100, max_dist=100.0):
    t = 0.0
    for _ in range(max_steps):
        if t > max_dist:
            return False, t, 0, np.zeros(3)
        p = origin + t * direction
        phi = evaluate_node(tree, p)
        min_phi = np.min(phi[:-1])
        if abs(min_phi) < 1e-4:
            phase_idx = np.argmin(phi[:-1]) + 1
            normal = compute_normal(tree, p, phase_idx)
            return True, t, phase_idx, normal
        step = min_phi if min_phi > 0 else -min_phi
        t += step
    return False, t, 0, np.zeros(3)
```

### Parameters
*   **Thickness ($t$):** Used in the Thin Shell operator to define the thickness of the generated shell [S1].
*   **Phase Indices ($i, j, k$):** Integer indices identifying specific phases in the vector $\Phi$ [S1].

### Edge Cases and Pitfalls
*   **Merging Interfaces:** When using the Phase Merging operator, the resulting function satisfies $f(\mathbf{p}) = 0$ at the interfaces $\partial\Omega_{ij}$ between the original phases, which may require handling for smooth rendering or further operations [S1].
*   **Conservative Functions:** Conservative functions (where $|\phi_i(\mathbf{p})| \leq d(\mathbf{p}, \partial\Omega_i)$) can be used but generally do not accommodate smooth or extended blending operations, unlike 1-Lipschitz functions [S1]. The MP-SDF formulation prioritizes 1-Lipschitz continuity to ensure robust CSG and blending [S1].
*   **Infinity Handling:** The Set $k$ conversion operator uses $\infty$ for non-active phases [S1]. Standard IEEE 754 floating-point infinity is used, where $\min(\infty, x) = x$ and $\max(\infty, x) = \infty$ for finite $x$, ensuring correct propagation without special guards [G].

## Operating characteristics
*   **Time Complexity:** Evaluation of a point $\mathbf{p}$ is proportional to the depth of the PhaseTree [G]. Each node performs constant-time operations (min, max, abs) on vectors of size $n$ (number of phases) [G]. Thus, evaluation is $O(D \cdot n)$, where $D$ is tree depth [G]. Ray marching step count is similar to standard SDFs, depending on the Lipschitz constant (which is 1) [G].
*   **Memory Complexity:** The memory footprint is proportional to the number of nodes in the PhaseTree and the number of phases $n$ [G]. Each node stores operator metadata and references to children [G]. The phase vector size is $O(n)$ [G].
*   **Strengths:** Native support for multi-material objects; compatibility with Sphere Tracing; supports complex operators like thin shells and phase merging; preserves 1-Lipschitz property for robust marching [S1].
*   **Limitations:** Increased computational cost per evaluation due to vector operations on $n$ phases; complexity in implementing gradient computation for normals in multiphase contexts; merging phases can introduce zero-level set artifacts at interfaces [S1].
*   **When to Use:** When rendering scenes with multiple distinct materials or phases that interact geometrically (e.g., shells, composites) and require efficient ray marching [S1].
*   **When Not to Use:** For simple single-material scenes where standard SDFs are sufficient; when smooth blending between phases is required without the overhead of multiphase management (though MP-SDF supports blending, it is more complex) [S1].

## Background
The Multiphase Signed Distance Field, also known as the PhaseTree, was introduced by Hubert-Brierre et al. in 2025 [S1]. It extends the classical SDF framework to support multi-material objects while maintaining the efficiency and robustness of sphere tracing [S1]. The work builds on the BlobTree [Wyvill et al. 1999] and addresses limitations of conservative distance fields in handling smooth blending [Dekkers et al. 2004]. It is used in computer graphics for modeling and rendering complex multiphase objects [S1].

## Sources
[S1] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
