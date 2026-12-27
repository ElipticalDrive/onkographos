# Local Phase Change

Also called: Phase Change Operator, Phase Replacement

## Overview
The Local Phase Change operator modifies the phase labels of a multiphase Signed Distance Field (SDF) within a specific spatial region defined by another SDF [S1]. It selectively reassigns material identities in a composite object by changing all instances of a source phase $i$ into a target phase $k$ inside a region $\mathcal{S}$ [S1]. It differs from global phase reassignment by being spatially localized and from geometric Boolean operations by operating directly on phase indices rather than merging or subtracting volumes [S1].

## How it works
**Inputs:** A multiphase SDF object $\mathcal{A}$ represented by phase functions $\{\phi_{\mathcal{A}_j}\}$, a region $\mathcal{S}$ defined by an SDF $f$, and two phase indices $i$ (source) and $k$ (target) [S1].
**Outputs:** An updated multiphase SDF object $\mathcal{B}$ with phase functions $\{\phi_j\}$ [S1].
**Data Structures:** The state is stored as an array or vector of $N$ scalar fields, one per phase [S1].
**Algorithm:**
1. Subtract phase $i$ from region $\mathcal{S}$ by taking the maximum of the original phase $i$ distance and the negative of the region SDF [S1].
2. Add phase $k$ to the intersection of $\mathcal{S}$ and the original phase $i$ by taking the minimum of the original phase $k$ and the maximum of the updated phase $i$ and the region SDF [S1].
**Formulas:** The resulting phase functions $\Phi$ are computed as follows [S1]:
$$
\Phi = \begin{cases} 
\phi_i = \max(\phi_{\mathcal{A}_i}, -f) \\
\phi_k = \min(\phi_{\mathcal{A}_k}, \max(\phi_i, f)) \\
\phi_j = \phi_{\mathcal{A}_j} & \forall j \neq i, k
\end{cases}
$$
Where $\phi_{\mathcal{A}_i}$ and $\phi_{\mathcal{A}_k}$ are the original distance fields for phases $i$ and $k$, $f$ defines $\mathcal{S}$, and $\phi_i$ in the second equation refers to the updated value from the first line [S1].
**Pseudocode:** The following Python-like pseudocode computes the updated phase fields for a grid of points. SDF evaluation is typically pointwise, but the logic is shown for array inputs to match standard implementation patterns [G].
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def local_phase_change(phi_A, f, i, k):
    """
    Computes updated phase fields after applying local phase change.
    phi_A: list of arrays for each phase.
    f: array defining region S.
    i: source phase index.
    k: target phase index.
    Returns: list of updated arrays.
    """
    n = len(phi_A)
    # Step 1: Update phase i
    phi_i_new = [max(a, -b) for a, b in zip(phi_A[i], f)]
    # Step 2: Update phase k using the updated phi_i
    phi_k_new = [min(a, max(b, c)) for a, b, c in zip(phi_A[k], phi_i_new, f)]
    # Step 3: Return updated fields, copying others unchanged
    return [phi_i_new if j == i else (phi_k_new if j == k else phi_A[j]) for j in range(n)]
```
**Edge Cases and Pitfalls:**
* **Identity of Indices:** If $i = k$, the operation modifies $\phi_k$ to $\min(\phi_{\mathcal{A}_k}, \max(\phi_{\mathcal{A}_k}, f))$, which clamps the distance to $f$ when $f < \phi_{\mathcal{A}_k}$ [G].
* **Precision:** Near $f=0$, floating-point errors in `max`/`min` operations can cause artifacts in the resulting distance field [G].
* **Region Definition:** The region $\mathcal{S}$ must be a valid SDF to preserve topological guarantees; non-SDF inputs break the distance field properties [G].

## Subtopics

### Deformed Phase Operator
A high-level operator that deforms a specific target phase $k$ within a multiphase set $\mathcal{A}$, while optionally preserving or replacing other phases using over/under operators [S1]. It is defined as $D(\mathcal{A}, k) = D(\mathcal{A}_k) \cup_+ (\mathcal{A} - \mathcal{A}_k)$, where $\cup_+$ is the over operator [S1]. The resulting phase functions are:
$$
\Phi = \begin{cases} 
\phi_i = \max(\phi_{\mathcal{A}_i}, -\phi_{\mathcal{A}_i} \circ \omega^{-1}/\lambda) & \forall i \neq k \\
\phi_k = \phi_{\mathcal{A}_k} \circ \omega^{-1}/\lambda & 
\end{cases}
$$
where $\omega$ is the deformation map, $\lambda$ is a scaling factor, and $\circ$ denotes composition [S1].

### Global Phase Removal
A unary operator that removes a prescribed phase $k$ from a multiphase object [S1]. The resulting phase functions set the target phase to infinity and preserve all others:
$$
\Phi = \begin{cases} 
\phi_k = \infty \\
\phi_i = \phi_{\mathcal{A}_i} & \forall i \neq k
\end{cases}
$$
[S1]

## Operating characteristics
* **Time Complexity:** $O(N)$ per evaluation point, where $N$ is the number of phases, due to a constant number of arithmetic operations per phase [G].
* **Memory Complexity:** $O(N \cdot V)$, where $V$ is the number of voxels or evaluation points, as all phase fields must be stored or recomputed [G].
* **Strengths:** Enables complex material editing without reconstructing geometry, efficient for interactive editing of multiphase models [S1].
* **Limitations:** The resulting distance field may not be a perfect SDF if $\mathcal{S}$ is non-convex or creates topological inconsistencies; distance values for phase $k$ are clamped, potentially affecting subsequent smoothing or offsetting [S1].

## Background
The Local Phase Change operator was introduced in the PhaseTree model for multiphase Signed Distance Fields [S1]. It is part of a suite of smooth-Boolean operators designed to handle complex multiphase objects in computer graphics and geometric modeling [S1]. The operator extends traditional Boolean operations to multiphase contexts by manipulating material identities directly on implicit surfaces [S1].

## Sources
[S1] The PhaseTree: Multiphase Signed Distance Fields, https://doi.org/10.1145/3811379, fetched 2026-10-26
