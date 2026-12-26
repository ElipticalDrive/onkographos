# Analytic Marching

Also called: Analytic Meshing

## Overview
Analytic Marching (AM) is a meshing algorithm that extracts the exact zero-level isosurface of an implicit function represented by a ReLU-based Multi-Layer Perceptron (MLP) as a polygon mesh, recovering the mesh exactly as captured by the network without relying on discrete 3D grid sampling [S2]. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) and its siblings which discretize 3D space and suffer from resolution-dependent precision loss, AM exploits the piecewise linear nature of ReLU MLPs to identify analytic cells and faces, ensuring accuracy is independent of grid resolution [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** An implicit surface field function $F: \mathbb{R}^3 \rightarrow \mathbb{R}$ implemented by a ReLU-based MLP $T$ with $L$ hidden layers and $n_l$ neurons per layer (assuming constant width $n_1 = \dots = n_L = n$) [S1, unofficial][S2]. The input dimension is $n_0 = 3$ [S2].
*   **Output:** A polygon mesh $Z = \{V, \{P\}\}$ representing the exact zero-level isosurface, where $V$ is the set of vertices and $\{P\}$ is the set of connected polygon faces [S2].

**Data Structures:**
*   **State Vector:** A binary vector $s(r) \in \{0, 1\}^N$ (where $N = \sum_{l=1}^L n_l$) uniquely indexing a linear region $r$ of the MLP based on neuron activation states [S2].
*   **Active Set ($S^\bullet$):** Stores state vectors of analytic cells to be processed [S1, unofficial][S2].
*   **Inactive Set ($S^\circ$):** Stores state vectors of processed analytic cells [S1, unofficial][S2].
*   **Boundary Planes:** For a region $r$, the set of planes $\{H_{lk}^r\}$ defined by $a_{lk}^r \cdot x = 0$ for $l \in \{1, \dots, L\}, k \in \{1, \dots, n_l\}$ [S1, unofficial][S2].

**Numbered Steps:**
1.  **Initialization (Triggering):** Identify a point $x \in \mathbb{R}^3$ such that $F(x) \approx 0$ and $|\nabla_x F(x)| \neq 0$ [S2]. This is typically done by minimizing $|F(x)|$ using Stochastic Gradient Descent (SGD), Sphere Tracing (ST), or Dichotomy (DICH) [S2]. DICH is recommended as the default, especially for occupancy fields where SGD/ST may fail [S2]. If the surface is not closed or isolated components exist, initialize with multiple points (e.g., 100 random samples) [S1, unofficial].
2.  **State Computation:** Compute the state vector $s(x)$ for the initial point [S2]. This vector specifies the analytic cell $C_F^{\tilde{r}}$ and face $P_F^{\tilde{r}}$ containing $x$ [S2].
3.  **Set Initialization:** Initialize active set $S^\bullet = \emptyset$ and inactive set $S^\circ = \emptyset$ [S2]. Push $s(x)$ into $S^\bullet$ [S1, unofficial][S2].
4.  **Marching Loop:** While $S^\bullet \neq \emptyset$:
    a.  Pop an active state $s(\tilde{r})$ from $S^\bullet$ [S2]. This defines the current analytic cell $C_F^{\tilde{r}}$ and face $P_F^{\tilde{r}}$ [S1, unofficial][S2].
    b.  **Vertex Enumeration:** Enumerate all pairs of boundary planes $(H_{lk}^{\tilde{r}}, H_{l'k'}^{\tilde{r}})$ from the set defined in (9) [S1, unofficial][S2]. For each pair, solve the $3 \times 3$ linear system:
        $$ B_{\tilde{r}} v = 0, \quad \text{where } B_{\tilde{r}} = [a_{lk}^{\tilde{r}}; a_{l'k'}^{\tilde{r}}; a_F^{\tilde{r}}] \in \mathbb{R}^{3 \times 3} $$
        to obtain a potential vertex $v \in \mathbb{R}^3$ [S1, unofficial][S2].
    c.  **Validity Check:** Verify if $v$ satisfies the boundary condition of the cell $C_F^{\tilde{r}}$:
        $$ (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}}) v \preceq 0 $$
        If valid, $v$ is added to the local vertex set $V_P^{\tilde{r}}$ for the face [S1, unofficial], and subsequently to the global vertex set $V$ [S2].
    d.  **Face Construction:** Form the polygon face $P_F^{\tilde{r}}$ from valid vertices $V_P^{\tilde{r}}$ [S2]. Add vertices to global set $V$ and the face to mesh $Z$ [S2].
    e.  **Neighbor Inference:** Record boundary planes yielding valid vertices [S2]. For each such plane $H_{lk}^{\tilde{r}}$, infer the state $s(\tilde{r}_{\text{Neighbor}})$ of the neighboring analytic cell by flipping the bit $s(\tilde{r})_{lk}$ corresponding to that neuron [S1, unofficial][S2].
    f.  **Set Update:** Move $s(\tilde{r})$ from $S^\bullet$ to $S^\circ$ [S2]. Push any unvisited neighbors $s(\tilde{r}_{\text{Neighbor}}) \notin S^\circ$ into $S^\bullet$ [S1, unofficial][S2].

**Formulas:**
The implicit function is defined as:
$$ F(x) = f \circ T(x) = w_f^T g(W_L \dots g(W_1 x)) $$
where $w_f$ is the regressor weight vector, $g$ is the ReLU activation, and $W_l$ are layer weights [S1, unofficial][S2].

The neuron-wise linear mapping $a_{lk}^r$ for neuron $k$ in layer $l$ within region $r$ is:
$$ a_{lk}^r = \pi_k W_l \prod_{i=1}^{l-1} W_i^r \quad \text{for } l > 1, \quad a_{lk}^r = \pi_k W_l \quad \text{for } l = 1 $$
where $\pi_k$ selects the $k$-th row [S1, unofficial][S2]. The final regressor mapping is:
$$ a_F^r = w_f^T \prod_{i=1}^L W_i^r $$
where $W_i^r$ represents the effective weight matrix in region $r$ [S1, unofficial][S2].

The analytic cell $C_F^{\tilde{r}}$ for region $\tilde{r}$ is:
$$ C_F^{\tilde{r}} = \{ x \in \mathbb{R}^3 \mid (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}}) x \preceq 0 \} $$
where $A_{\tilde{r}}$ collects the coefficients of the inequalities defining the region boundaries [S1, unofficial].

The analytic face $P_F^{\tilde{r}}$ is the intersection of the cell and the zero-level set:
$$ P_F^{\tilde{r}} = \{ x \in \mathbb{R}^3 \mid a_{\tilde{r}}^F x = 0, \ (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}}) x \preceq 0 \} $$
[S1, unofficial][S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def analytic_marching(MLP_weights, w_f, triggering_scheme='DICH', num_init_points=100, bounds=(-1, 1)):
    """
    Extracts the exact zero-level isosurface of a ReLU-MLP implicit function.
    
    Args:
        MLP_weights: List of weight matrices W_l for each layer.
        w_f: Weight vector w_f for the final regression layer.
        triggering_scheme: Method to find initial surface points ('SGD', 'ST', 'DICH').
        num_init_points: Number of initial points to sample if triggering fails or surface is disconnected.
        bounds: Tuple (min, max) for random sampling bounds.
        
    Returns:
        Z: Polygon mesh {V, {P}}
    """
    V = []
    P = []
    S_bullet = []
    visited_states = set()

    def implicit_eval(x):
        # Forward pass through MLP [G]
        h = x
        for W in MLP_weights:
            h = np.maximum(0, W @ h) # ReLU
        return w_f @ h

    def compute_state_vector(x):
        # Compute activation states for all neurons [G]
        h = x
        state = []
        for W in MLP_weights:
            pre_act = W @ h
            state.extend([1 if p > 0 else 0 for p in pre_act])
            h = np.maximum(0, pre_act)
        return tuple(state)

    def compute_A_and_aF(state_s):
        # Compute A_matrix rows (a_lk^r) and a_F^r for a given state [G]
        A_rows = []
        a_F = w_f.copy()
        h = np.eye(3) # Identity for input space
        for W in MLP_weights:
            mask = np.diag([1 if s else 0 for s in state_s[:W.shape[0]]])
            h = mask @ h
            for k in range(W.shape[0]):
                a_lk = W[k, :] @ h
                A_rows.append(a_lk)
            a_F = a_F @ h
        return np.array(A_rows), a_F

    def solve_vertex(a1, a2, aF):
        # Solve [a1; a2; aF] v = 0 using SVD to find null space vector [G]
        B = np.vstack([a1, a2, aF])
        U, S, Vt = np.linalg.svd(B, full_matrices=False)
        if S[-1] > 1e-8:
            return None # No non-trivial solution
        return Vt[-1, :]

    def is_valid_vertex(v, state_s, A_matrix):
        # Check (I - 2*diag(s) A) v <= 0 with float tolerance [G]
        lhs = (np.eye(len(state_s)) - 2 * np.diag(state_s) @ A_matrix) @ v
        return np.all(lhs <= 1e-9)

    def create_ordered_polygon(vertices):
        # Sort vertices by angle around centroid to form convex polygon [G]
        centroid = np.mean(vertices, axis=0)
        angles = np.arctan2(vertices[:, 1] - centroid[1], vertices[:, 0] - centroid[0])
        return vertices[np.argsort(angles)]

    # Step 1: Initialization (Triggering) [G]
    initial_points = []
    if triggering_scheme == 'SGD':
        x = np.random.uniform(bounds[0], bounds[1], 3)
        for _ in range(1000):
            # Compute gradient analytically or via finite differences [G]
            eps = 1e-5
            grad = np.zeros(3)
            for d in range(3):
                x_plus = x.copy(); x_plus[d] += eps
                x_minus = x.copy(); x_minus[d] -= eps
                grad[d] = (implicit_eval(x_plus) - implicit_eval(x_minus)) / (2 * eps)
            x -= 0.01 * grad
        initial_points.append(x)
    elif triggering_scheme == 'DICH':
        for _ in range(num_init_points):
            origin = np.random.uniform(bounds[0], bounds[1], 3)
            direction = np.random.randn(3)
            direction /= np.linalg.norm(direction)
            t_min, t_max = 0.0, 10.0
            for _ in range(20):
                t = (t_min + t_max) / 2
                pt = origin + t * direction
                if implicit_eval(pt) > 0:
                    t_max = t
                else:
                    t_min = t
            initial_points.append(origin + t_max * direction)
    else:
        for _ in range(num_init_points):
            initial_points.append(np.random.uniform(bounds[0], bounds[1], 3))

    # Step 2 & 3: State Computation & Set Initialization
    for x in initial_points:
        if abs(implicit_eval(x)) > 1e-3:
            continue
        s_x = compute_state_vector(x)
        if s_x not in visited_states:
            S_bullet.append(s_x)
            visited_states.add(s_x)

    # Step 4: Marching Loop
    while S_bullet:
        s_current = S_bullet.pop(0)
        
        # Compute A_matrix and a_F for current state
        A_matrix, a_F = compute_A_and_aF(s_current)
        
        valid_vertices = []
        valid_plane_indices = []
        
        # Step 4b: Vertex Enumeration
        for i in range(len(A_matrix)):
            for j in range(i + 1, len(A_matrix)):
                v = solve_vertex(A_matrix[i], A_matrix[j], a_F)
                if v is not None:
                    # Step 4c: Validity Check
                    if is_valid_vertex(v, s_current, A_matrix):
                        valid_vertices.append(v)
                        valid_plane_indices.append(i)
                        valid_plane_indices.append(j)
                        
        # Step 4d: Face Construction
        if valid_vertices:
            face_verts = create_ordered_polygon(np.array(valid_vertices))
            face_indices = [len(V) + idx for idx in range(len(face_verts))]
            V.extend(face_verts.tolist())
            P.append(face_indices)
            
        # Step 4e & 4f: Neighbor Inference & Set Update
        for plane_idx in valid_plane_indices:
            s_neighbor = list(s_current)
            s_neighbor[plane_idx] = 1 - s_neighbor[plane_idx]
            s_neighbor_tuple = tuple(s_neighbor)
            if s_neighbor_tuple not in visited_states:
                S_bullet.append(s_neighbor_tuple)
                visited_states.add(s_neighbor_tuple)

    return {'V': V, 'P': P}
```

**Parameters:**
*   $L$: Number of hidden layers in the MLP [S1, unofficial].
*   $n$: Number of neurons per hidden layer (assumed constant) [S1, unofficial].
*   $\tau$: F-score distance threshold for evaluating mesh reconstruction accuracy, default $5 \times 10^{-3}$ [S2].

**Edge Cases and Pitfalls:**
*   **Degenerate Surfaces:** The method requires $|\nabla_x F(x)| \neq 0$ to ensure the zero-level set is a proper isosurface [S2].
*   **Non-Closed Surfaces:** The learned SDF zero-level isosurface may not be exactly closed or satisfy theoretical conditions for a single component. Solution: Initialize with multiple points (e.g., 100 randomly sampled) to recover isolated components [S1, unofficial].
*   **Occupancy Fields:** SGD and Sphere Tracing fail to efficiently trigger AM for occupancy fields; only Dichotomy (DICH) successfully converges [S2].
*   **High Face Counts:** AM tends to produce meshes with extremely high face counts, requiring post-processing simplification. Preserving 10% of original faces results in negligible precision loss [S2].
*   **Precision:** The initial point $x$ does not need to exactly satisfy $F(x)=0$, only sufficiently small to fall into an analytic cell [S2].

## Operating characteristics
*   **Complexity:** The naive complexity per analytic cell is $O(n^3 L^3)$ for enumerating plane pairs [S1, unofficial][S2]. Source [S1, unofficial] states that with pivoting optimization, this reduces to $O(|V_P| n^2 L^2)$ per cell, where $|V_P| < 10$ is the number of vertices per face [S1, unofficial]. Source [S2] gives the overall complexity as $O((n/2)^{2(L-1)} n^5 L^3)$ [S2], while [S1, unofficial] gives $O((n/2)^{2(L-1)} |V_P| n^4 L^2)$ [S1, unofficial]. Both agree the complexity is exponential in network depth $L$ and polynomial in width $n$, contrasting with Marching Cubes where complexity depends on discretized resolution [S1, unofficial][S2].
*   **Performance:** On Nvidia GPUs, parallel marching with ST triggering for 1,024 points is nearly an order-of-magnitude faster than CPU-based SGD triggering [S2]. AM is generally faster than comparative methods (GM, MC, MT, DC) at similar precision levels, even when competitors offload SDF evaluation to GPU [S1, unofficial].
*   **Strengths:** Exact recovery of the MLP's implicit surface; high precision on high-curvature areas; accuracy independent of grid resolution; naturally parallelizable [S1, unofficial][S2].
*   **Limitations:** High face counts require simplification; complexity grows exponentially with MLP depth; requires the surface to be representable by the ReLU MLP's linear regions [S1, unofficial][S2].

## Background
Analytic Marching was introduced to address the precision loss of discrete meshing methods like Marching Cubes when applied to deep implicit surface networks [S2]. It leverages the property that ReLU-based MLPs partition input space into linear regions, allowing the zero-level isosurface to be identified analytically [S1, unofficial][S2]. The method was proposed in papers by researchers from the School of ... (specific authors not fully listed in snippets, but associated with deep learning mesh reconstruction) [S1, unofficial][S2]. It is implemented in the publicly released AnalyticMesh package and tested on Nvidia GPUs [S2].

## Sources
[S1] Analytic Marching: An Analytic Meshing Solution from Deep Implicit Surface Networks, https://arxiv.org/abs/2002.06597v1, fetched 2026-10-26 (unofficial)
[S2] Learning and Meshing From Deep Implicit Surface Networks Using an Efficient Implementation of Analytic Marching, https://doi.org/10.1109/tpami.2021.3135007, fetched 2026-10-26
