# Batch Active View Selection

Also called: Greedy Batch Selection

## Overview
Batch Active View Selection selects a batch of $B$ candidate views to maximize the expected information gain for a scene representation, explicitly avoiding the selection of highly redundant or similar views [S1]. It employs a greedy optimization algorithm that yields a $1/e$-approximation of the optimal Fisher Information gain [S1]. The method is designed for active mapping scenarios where an agent plans a trajectory to acquire new training data, rather than for static dataset subsampling [S1].

## How it works
**Inputs:** $D_{pool}$ (candidate acquisition views), $D_{train}$ (existing training views), $w^*$ (current optimized model parameters), $B$ (batch size), $H''[w^* | x_{acq}]$ (Hessian of the negative log-likelihood for view $x_{acq}$ at $w^*$), $H[w^* | D_{train}]$ (accumulated Fisher Information Matrix from training data) [S1].
**Outputs:** $S_B$ (set of $B$ selected views) [S1].
**Data Structures:** $S_b$ (set of selected view indices after step $b$), $H_b$ (accumulated Fisher Information Matrix after step $b$) [S1].
**Algorithm Steps:**
1. Initialize $S_0 = \emptyset$ and $H_0 = H[w^* | D_{train}]$ [S1].
2. For $b$ from $1$ to $B$:
   a. Select view $i$ from $D_{pool} \setminus S_{b-1}$ that maximizes $\text{tr}(H''[y_{i,acq} | x_{acq}, w^*] H_{b-1}^{-1})$ [S1].
   b. Update $S_b = S_{b-1} \cup \{i\}$ [S1].
   c. Update $H_b = H_{b-1} + H''[y_{i,acq} | x_{acq}, w^*]$ [S1].
3. Return $S_B$ [S1].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def batch_active_view_selection(D_pool, D_train, w_star, B, get_hessian):
    S_b = []
    H_b = get_fisher_information(D_train, w_star)
    for b in range(1, B + 1):
        best_view = None
        max_trace = -float('inf')
        H_b_inv = matrix_inverse(H_b)
        for view in D_pool:
            if view in S_b:
                continue
            H_cand = get_hessian(view, w_star)
            prod = matrix_multiply(H_cand, H_b_inv)
            t = trace(prod)
            if t > max_trace:
                max_trace = t
                best_view = view
        S_b.append(best_view)
        H_new = get_hessian(best_view, w_star)
        H_b = matrix_add(H_b, H_new)
    return S_b

def get_fisher_information(D_train, w_star):
    M = get_hessian(D_train[0], w_star).shape[0]
    H = [[0.0] * M for _ in range(M)]
    for x in D_train:
        H = matrix_add(H, get_hessian(x, w_star))
    return H

def trace(M): return sum(M[i][i] for i in range(len(M)))
def matrix_multiply(A, B): return [[sum(A[i][k] * B[k][j] for k in range(len(A))) for j in range(len(B[0]))] for i in range(len(A))]
def matrix_inverse(M): return ... # Standard linear algebra inversion [G]
def matrix_add(A, B): return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]
```
**Parameters and Edge Cases:**
*   **Batch Size $B$**: When $B=1$, the algorithm reduces to single-view active selection [S1].
*   **Approximation Guarantee**: The greedy approach provides a $1/e$-approximation of the optimal solution for the submodular objective function defined by Fisher Information [S1].
*   **Matrix Inversion**: Computing $H_{b-1}^{-1}$ at each step is required; standard numerical linear algebra routines should be used [G].
*   **Hessian Computation**: The Hessian $H''$ must be computed at the current optimal parameters $w^*$ [S1].

## Subtopics

### [Greedy Representative View Selection](17038-greedy-representative-view-selection.md)
Greedy Representative View Selection is a greedy scheme to select a set of views that show information not captured in the best view, avoiding similar information under different directions. It differs from global maximization approaches by yielding similar results with linear cost instead of quadratic cost in the number of views.

## Operating characteristics
*   **Time Complexity**: Not given in the sources.
*   **Memory Complexity**: Requires storing the accumulated Fisher Information matrix $H_b$ of size $M \times M$ and the candidate pool [S1].
*   **Strengths**: Avoids combinatorial explosion of selecting multiple views simultaneously; provides a theoretical approximation guarantee ($1/e$) [S1].
*   **Limitations**: Not given in the sources.
*   **Use Cases**: Active mapping with 3D Gaussian Splatting and radiance fields where an agent needs to plan a trajectory to acquire informative views [S1].

## Background
Batch Active View Selection was introduced in the context of active mapping with 3D Gaussian Splatting and radiance fields [S1]. The method leverages Fisher Information to quantify the information gain of new views, addressing the challenge of selecting multiple views without incurring the computational cost of global optimization [S1]. It is particularly relevant for real-world scenarios where an agent plans a trajectory to acquire more training views [S1].

## Sources
[S1] FisherRF: Active View Selection and Mapping with Radiance Fields Using Fisher Information, https://doi.org/10.1007/978-3-031-72624-8_24, fetched 2026-10-31
