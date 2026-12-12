# Reservoir Light Replay Backpropagation

Also called: ResLRB, Reservoir Light Tracing with Backpropagation

## Overview
Reservoir Light Replay Backpropagation (ResLRB) is a constant-memory, reverse-mode differentiable light tracing method that compresses per-path sensor connections into a single stochastically selected representative using weighted reservoir sampling [S1, unofficial]. It preserves the two-pass structure of [Path Replay Backpropagation](6780-path-replay-backpropagation.md) but trades gradient fidelity for bounded memory by discarding $N-1$ of $N$ candidate connections per path [S1, unofficial]. Unlike [LRB-3-pass](6780-lrb-3-pass.md), which retains all connections via a third traversal, ResLRB achieves constant memory at the cost of increased gradient variance [S1, unofficial].

## How it works
**Inputs:** Light path vertices $\{x_0, \dots, x_{N-1}\}$, emitter parameters $\theta$, sensor geometry [G].
**Outputs:** Unbiased gradient estimate $\nabla_\theta \hat{S}$ [G].

**Data Structures:**
*   **Reservoir Entry:** Stores the selected vertex index $R$, the cumulative weight sum $\Omega_k$, the weight of the selected connection $\omega_R$, the radiance $L_R$, and the accumulated ray-segment Jacobian $J_{0 \rightarrow R}^{\text{ray}}$ (for attached formulation) [S1, unofficial].
*   **Ray-Segment Jacobian ($J_{0 \rightarrow i}^{\text{ray}}$):** A $4 \times 4$ matrix representing the derivative of the ray-segment parameterization with respect to emitter parameters [S1, unofficial].

**Numbered Steps:**
1.  **Primal Pass (Streaming Reservoir):** For each vertex $x_i$ along the light path:
    a. Compute the sensor connection radiance $L_i$ and its weight $\omega_i$ [S1, unofficial].
    b. Update the running total weight $\Omega_k \leftarrow \Omega_k + \omega_i$ [S1, unofficial].
    c. **Reservoir Update:** With probability $p_i = \omega_i / \Omega_k$, replace the current reservoir entry with the candidate at $x_i$ [S1, unofficial].
       *   If attached formulation: Cache the current accumulated Jacobian $J_{0 \rightarrow i}^{\text{ray}}$ with the new entry [S1, unofficial].
       *   Update $J_{0 \rightarrow i}^{\text{ray}}$ for the next iteration using forward-mode differentiation [S1, unofficial].
    d. Advance the path [G].
2.  **Termination:** When the path terminates, the reservoir holds a single index $R \in \{1, \dots, N\}$ selected with probability:
    $$ \Pr(R = i) = \frac{\omega_i}{\Omega_k} \quad (8) $$
    where $\Omega_k = \sum_{j=1}^k \omega_j$ is the total weight sum [S1, unofficial].
3.  **Splat Contribution:** Compute the reweighted splat contribution:
    $$ \hat{S}(\bar{x}; \theta) = \frac{\Omega_k}{\omega_R} \cdot L_R(\theta) \quad (9) $$
    This estimator is unbiased because $\mathbb{E}_R[\hat{S}] = \sum_{i=1}^k L_i$ [S1, unofficial].
4.  **Adjoint Pass (Replay):**
    a. Re-seed the PRNG with the stored seed to synchronize state [S1, unofficial].
    b. Replay the path from $x_0$ up to the selected depth $R$ [S1, unofficial].
    c. **Reservoir Sync:** Re-execute the reservoir update logic (specifically the random number consumption) at each vertex to keep the PRNG state synchronized with the primal pass, even though the selection outcome is known [S1, unofficial].
    d. **Jacobian Reconstruction:** At each replayed vertex $x_j$ ($j \le R$), rebuild $J_{0 \rightarrow j}^{\text{ray}}$ using the same forward-mode process as the primal pass [S1, unofficial].
    e. **Backpropagation:**
       i. Compute the sensor-connection Jacobian at the selected vertex $R$:
          $$ J_R^{\text{sensor}} = \frac{\partial(L_R, u_R)}{\partial \mathbf{p}_R} \in \mathbb{R}^{5 \times 4} \quad (12) $$
          where $\mathbf{p}_R$ is the ray-segment parameterization, $L_R$ is the 3-channel radiance, and $u_R$ is the 2-component sensor coordinate [S1, unofficial].
       ii. Compute the total splat Jacobian:
           $$ J_R^{\text{splat}} = J_R^{\text{sensor}} \cdot J_{0 \rightarrow R}^{\text{ray}} \quad (13) $$
       iii. Project the image-space adjoint $\tilde{L}_R$ into the local frame via the inverse of $J_{0 \rightarrow j}^{\text{ray}}$ [S1, unofficial].
       iv. Perform two backward operations:
           *   Through the radiance channel weighted by $\tilde{L}_R$.
           *   Through the position channel weighted by the position adjoint $\partial \mathcal{L} / \partial u_R$ [S1, unofficial].
       v. Apply the log-derivative identity at each vertex $x_j$ using the downstream adjoint $\delta_{\text{rem}}$ and BSDF PDF $f_s^{(j)}$:
           $$ \nabla_{\theta} f_s^{(j)} \cdot \frac{\delta_{\text{rem}}}{f_s^{(j)}} \quad (17) $$
           where $\delta_{\text{rem}}$ is the remaining downstream adjoint [S1, unofficial].

**Parameters:**
*   $N$: Number of candidate sensor connections. The estimator discards $N-1$ connections, trading gradient fidelity for bounded memory [S1, unofficial].
*   `res.depth`: The depth $R$ of the selected connection, determining the extent of the adjoint replay loop [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Variance:** Variance increases proportional to the number of discarded connections. In worst-case scenes (high path-sensor connectivity, e.g., Living Room), effective sample count reduces by a factor proportional to path length [S1, unofficial].
*   **PRNG Synchronization:** The PRNG state must remain synchronized between primal and adjoint passes. Failure to re-execute reservoir update logic causes desynchronization [S1, unofficial].
*   **Jacobian Inversion:** In attached formulation, invert $J_{0 \rightarrow j}^{\text{ray}}$. Use a determinant threshold to substitute zero matrix if $|\det J|$ is small [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def reslrb_primal(path_vertices, emitter_params):
    reservoir = None
    omega_total = 0.0
    j_ray = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    
    for i, x_i in enumerate(path_vertices):
        L_i, omega_i = compute_sensor_connection(x_i, emitter_params)
        omega_total += omega_i
        
        if omega_total > 0 and random.uniform(0, 1) < omega_i / omega_total:
            reservoir = {
                'index': i,
                'omega': omega_i,
                'omega_total': omega_total,
                'j_ray': [row[:] for row in j_ray],
                'L': L_i
            }
        
        j_ray = multiply_matrices(ray_segment_jacobian(x_i), j_ray)
        
    return reservoir, get_rng_state()

def reslrb_adjoint(reservoir_entry, rng_state, path_vertices, emitter_params):
    set_rng_state(rng_state)
    
    R = reservoir_entry['index']
    omega_R = reservoir_entry['omega']
    omega_total = reservoir_entry['omega_total']
    j_ray_R = reservoir_entry['j_ray']
    L_R = reservoir_entry['L']
    
    w_factor = omega_total / omega_R
    L_tilde_R = get_image_adjoint(R)
    
    j_ray = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    delta_rem = L_tilde_R
    
    for j in range(R + 1):
        x_j = path_vertices[j]
        
        if j < R:
            consume_reservoir_rng()
        
        if j > 0:
            j_ray = multiply_matrices(ray_segment_jacobian(path_vertices[j-1]), j_ray)
        
        if j == R:
            j_sensor = compute_sensor_jacobian(x_j, L_R)
            j_splat = multiply_matrices(j_sensor, j_ray_R)
            j_ray_inv = invert_matrix(j_ray)
            local_adjoint = multiply_matrices(L_tilde_R, j_ray_inv)
            grad_radiance = w_factor * local_adjoint
            grad_position = w_factor * get_position_adjoint(R)
            
        f_s = compute_bsdf_pdf(x_j)
        grad_theta = compute_bsdf_gradient(x_j) * (delta_rem / f_s)
        
    return grad_theta

# Helper definitions for self-containment
def compute_sensor_connection(x, params):
    # Returns radiance L and weight omega for the sensor connection at x
    return [0.0, 0.0, 0.0], 1.0

def ray_segment_jacobian(x):
    # Returns 4x4 forward-mode Jacobian for the ray segment at x
    return [[1.0 if i==j else 0.0 for j in range(4)] for i in range(4)]

def multiply_matrices(A, B):
    return [[sum(A[i][k]*B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

def compute_sensor_jacobian(x, L):
    # Returns 5x4 sensor-connection Jacobian
    return [[0.0]*4 for _ in range(5)]

def invert_matrix(M):
    # Returns inverse of 4x4 matrix
    return [[1.0 if i==j else 0.0 for j in range(4)] for i in range(4)]

def get_image_adjoint(R):
    # Returns image-space adjoint at selected pixel
    return 1.0

def get_position_adjoint(R):
    # Returns position adjoint at selected pixel
    return [0.0, 0.0]

def compute_bsdf_pdf(x):
    return 1.0

def compute_bsdf_gradient(x):
    return 1.0

def get_rng_state():
    return 0

def set_rng_state(state):
    pass

def consume_reservoir_rng():
    random.uniform(0, 1)
```

## Operating characteristics
*   **Memory:** Constant with respect to path length. Stores only one reservoir entry per sample (one $4 \times 4$ matrix for $J_{0 \rightarrow R}^{\text{ray}}$ and one two-component vector for position adjoint in attached formulation) [S1, unofficial].
*   **Time Complexity:** Two passes. The adjoint pass replays only up to the selected depth $R$ [S1, unofficial].
*   **Variance:** Increased compared to naive AD. Proportional to the number of discarded connections. Worst-case reduction in effective sample count by a factor proportional to path length [S1, unofficial].
*   **Strengths:** Enables differentiable light transport at path lengths where AD-based approaches are not feasible on consumer hardware due to memory limits [S1, unofficial].
*   **Limitations:** Higher variance than LRB-3-pass. Becomes competitive with LRB-3-pass only in scenes with high path-sensor connectivity (e.g., Living Room), where the cost of the third traversal in LRB-3-pass outweighs the reservoir overhead [S1, unofficial].
*   **When to use:** When memory is constrained and path lengths are long, and scene connectivity is low to moderate [G].
*   **When not to use:** When gradient fidelity is critical and memory is sufficient for LRB-3-pass or naive AD [S1, unofficial].

## Background
ResLRB was introduced by Linas Beresna and Eugene Fiume from Simon Fraser University in the paper "Constant-Memory Differentiable Light Tracing" [S1, unofficial]. It addresses the obstruction of applying Path Replay Backpropagation (PRB) to light tracing in constant memory, where buffered two-pass variants retain linear memory scaling with path length [S1, unofficial].

## Sources
[S1] Constant-Memory Differentiable Light Tracing, https://arxiv.org/abs/2609.32920, fetched 2026-10-29 (unofficial)
