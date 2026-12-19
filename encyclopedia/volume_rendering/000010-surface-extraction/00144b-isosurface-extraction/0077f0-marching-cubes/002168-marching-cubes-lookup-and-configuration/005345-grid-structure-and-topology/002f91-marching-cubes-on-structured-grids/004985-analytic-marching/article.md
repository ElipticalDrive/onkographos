# Analytic Marching

Also called: Analytic Meshing

## Overview
Analytic Marching (AM) is a meshing algorithm that extracts the exact zero-level isosurface of an implicit function represented by a ReLU-based Multi-Layer Perceptron (MLP) as a polygon mesh, recovering the mesh exactly as captured by the network without relying on discrete 3D grid sampling [S1, unofficial][S2]. Unlike [Marching Cubes on Structured Grids](6051-marching-cubes-on-structured-grids.md) and its siblings which discretize 3D space and suffer from resolution-dependent precision loss, AM exploits the piecewise linear nature of ReLU MLPs to identify analytic cells and faces, ensuring accuracy is independent of grid resolution [S1, unofficial][S2].

## How it works
**Inputs and Outputs:**
*   **Input:** An implicit surface field function $F: \mathbb{R}^3 \rightarrow \mathbb{R}$ implemented by a ReLU-based MLP $T$ with $L$ hidden layers and $n$ neurons per layer (assuming constant width $n_1 = \dots = n_L = n$) [S1, unofficial][S2]. The input dimension is $n_0 = 3$ [S2].
*   **Output:** A polygon mesh $Z = \{V, \{P\}\}$ representing the exact zero-level isosurface, where $V$ is the set of vertices and $\{P\}$ is the set of connected polygon faces [S2].

**Data Structures:**
*   **State Vector:** A binary vector $s(r) \in \{0, 1\}^N$ (where $N = nL$) uniquely indexing a linear region $r$ of the MLP based on neuron activation states [S2].
*   **Active Set ($S^\bullet$):** Stores state vectors of analytic cells to be processed.
*   **Inactive Set ($S^\circ$):** Stores state vectors of processed analytic cells.
*   **Boundary Planes:** For a region $r$, the set of planes $\{H_{lk}^r\}$ defined by $a_{lk}^r \cdot x = 0$ for $l \in \{1, \dots, L\}, k \in \{1, \dots, n_l\}$ [S1, unofficial][S2].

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
$$ C_F^{\tilde{r}} = \{ x \in \mathbb{R}^3 \mid (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}} x \preceq 0) \} $$
where $A_{\tilde{r}}$ collects the coefficients of the inequalities defining the region boundaries [S1, unofficial].

The analytic face $P_F^{\tilde{r}}$ is the intersection of the cell and the zero-level set:
$$ P_F^{\tilde{r}} = \{ x \in \mathbb{R}^3 \mid a_{\tilde{r}}^F x = 0, \ (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}} x \preceq 0) \} $$
[ S1, S2].

**Algorithm Steps:**

1.  **Initialization (Triggering):** Identify a point $x \in \mathbb{R}^3$ such that $F(x) \approx 0$ and $|\nabla_x F(x)| \neq 0$ [S2]. This is typically done by minimizing $|F(x)|$ using Stochastic Gradient Descent (SGD), Sphere Tracing (ST), or Dichotomy (DICH). DICH is recommended as the default, especially for occupancy fields where SGD/ST may fail [S2]. If the surface is not closed or isolated components exist, initialize with multiple points (e.g., 100 random samples) [S1, unofficial].
2.  **State Computation:** Compute the state vector $s(x)$ for the initial point. This vector specifies the analytic cell $C_F^{\tilde{r}}$ and face $P_F^{\tilde{r}}$ containing $x$ [S1, unofficial][S2].
3.  **Set Initialization:** Initialize active set $S^\bullet = \emptyset$ and inactive set $S^\circ = \emptyset$. Push $s(x)$ into $S^\bullet$ [S1, unofficial][S2].
4.  **Marching Loop:** While $S^\bullet \neq \emptyset$:
    a.  Pop an active state $s(\tilde{r})$ from $S^\bullet$. This defines the current analytic cell $C_F^{\tilde{r}}$ and face $P_F^{\tilde{r}}$ [S1, unofficial][S2].
    b.  **Vertex Enumeration:** Enumerate all pairs of boundary planes $(H_{lk}^{\tilde{r}}, H_{l'k'}^{\tilde{r}})$ from the set defined in (9) [S1, unofficial][S2]. For each pair, solve the $3 \times 3$ linear system:
        $$ B_{\tilde{r}} v = 0, \quad \text{where } B_{\tilde{r}} = [a_{lk}^{\tilde{r}}; a_{l'k'}^{\tilde{r}}; a_F^{\tilde{r}}] \in \mathbb{R}^{3 \times 3} $$
        to obtain a potential vertex $v \in \mathbb{R}^3$ [S1, unofficial][S2].
    c.  **Validity Check:** Verify if $v$ satisfies the boundary condition of the cell $C_F^{\tilde{r}}$:
        $$ (I - 2\text{diag}(s(\tilde{r})) A_{\tilde{r}}) v \preceq 0 $$
        If valid, $v$ is added to the vertex set $V_P^{\tilde{r}}$ for the face [S1, unofficial][S2].
    d.  **Face Construction:** Form the polygon face $P_F^{\tilde{r}}$ from valid vertices $V_P^{\tilde{r}}$. Add vertices to global set $V$ and the face to mesh $Z$ [S2].
    e.  **Neighbor Inference:** Record boundary planes yielding valid vertices. For each such plane $H_{lk}^{\tilde{r}}$, infer the state $s(\tilde{r}_{\text{Neighbor}})$ of the neighboring analytic cell by flipping the bit $s(\tilde{r})_{lk}$ corresponding to that neuron [S1, unofficial][S2].
    f.  **Set Update:** Move $s(\tilde{r})$ from $S^\bullet$ to $S^\circ$. Push any unvisited neighbors $s(\tilde{r}_{\text{Neighbor}}) \notin S^\circ$ into $S^\bullet$ [S1, unofficial][S2].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def analytic_marching(MLP_T, regressor_w_f, triggering_scheme='DICH', num_init_points=1):
    """
    Extracts the exact zero-level isosurface of a ReLU-MLP implicit function.
    
    Args:
        MLP_T: The ReLU-based MLP structure (weights W_l, layers L).
        regressor_w_f: Weight vector w_f for the final regression layer.
        triggering_scheme: Method to find initial surface points ('SGD', 'ST', 'DICH').
        num_init_points: Number of initial points to sample if triggering fails or surface is disconnected.
        
    Returns:
        Z: Polygon mesh {V, {P}}
    """
    V = []  # List of vertices
    P = []  # List of polygon faces (list of vertex indices)
    S_bullet = []  # Active set of state vectors
    S_circle = []  # Inactive set of state vectors
    visited_states = set() # To track processed states efficiently

    # Helper: Compute linear mapping coefficients for a given region state s
    def get_linear_coeffs(state_s, MLP_T, regressor_w_f):
        # Reconstruct effective weight matrices W_i^r based on activation state s
        # This involves masking weights based on ReLU thresholds determined by s
        # Returns: a_F, A_matrix (coefficients for boundary inequalities)
        # Implementation detail: W_i^r is derived from W_i and the binary mask s
        # a_F = w_f^T * product(W_i^r)
        # A_matrix rows are a_lk^r derived from W_l and previous W_i^r
        pass 

    # Helper: Solve 3x3 system [a1; a2; aF] * v = 0
    def solve_vertex(a1, a2, aF):
        # Construct matrix B = [a1; a2; aF]
        # Solve B * v = 0. Since it's homogeneous, find null space or solve 
        # if rank is 3 (should be singular for intersection, but practically 
        # we solve for intersection of 3 planes).
        # In practice, solve linear system for intersection of 3 planes.
        # If planes are parallel or coincident, handle degenerate case.
        pass

    # Helper: Check if point v is inside cell defined by state s
    def is_valid_vertex(v, state_s, A_matrix):
        # Check (I - 2*diag(s) * A) * v <= 0
        lhs = (np.eye(len(state_s)) - 2 * np.diag(state_s) @ A_matrix) @ v
        return np.all(lhs <= 1e-6) # Tolerance for numerical precision

    # Step 1: Initialization
    initial_points = []
    if triggering_scheme == 'SGD':
        # Minimize |F(x)| using SGD
        x = minimize_abs_F_SGD(MLP_T, regressor_w_f)
        initial_points.append(x)
    elif triggering_scheme == 'ST':
        # Sphere tracing from random rays
        initial_points.extend(sphere_tracing_points(MLP_T, regressor_w_f))
    elif triggering_scheme == 'DICH':
        # Dichotomy/Binary search
        initial_points.extend(dichotomy_points(MLP_T, regressor_w_f))
    
    # Fallback: Random sampling if no points found or for disconnected components
    if not initial_points:
        for _ in range(num_init_points):
            x = random_point_in_bounding_box()
            initial_points.append(x)
            
    # Process each initial point
    for x in initial_points:
        # Ensure F(x) is small enough to be in a linear region
        if abs(implicit_eval(x, MLP_T, regressor_w_f)) > 1e-3:
            continue
            
        # Compute state vector s(x)
        s_x = compute_state_vector(x, MLP_T)
        
        if s_x not in visited_states:
            S_bullet.append(s_x)
            visited_states.add(s_x)

    # Step 2: Marching Loop
    while S_bullet:
        s_current = S_bullet.pop(0)
        
        # Get linear coefficients for current region
        a_F, A_matrix = get_linear_coeffs(s_current, MLP_T, regressor_w_f)
        
        # Enumerate boundary plane pairs
        # Boundary planes are defined by neurons. 
        # For each layer l and neuron k, plane normal is a_lk^r
        boundary_normals = []
        for l in range(1, MLP_T.num_layers + 1):
            for k in range(MLP_T.num_neurons[l]):
                # Compute a_lk^r for current state
                a_lk = compute_neuron_mapping(l, k, s_current, MLP_T)
                boundary_normals.append((l, k, a_lk))
                
        valid_vertices = []
        valid_planes = [] # Planes that contributed to valid vertices
        
        for i in range(len(boundary_normals)):
            for j in range(i + 1, len(boundary_normals)):
                l1, k1, a1 = boundary_normals[i]
                l2, k2, a2 = boundary_normals[j]
                
                # Solve for intersection of plane a1, plane a2, and surface plane a_F
                v = solve_vertex(a1, a2, a_F)
                
                if v is not None:
                    if is_valid_vertex(v, s_current, A_matrix):
                        valid_vertices.append(v)
                        valid_planes.append((l1, k1))
                        valid_planes.append((l2, k2))
                        
        # Add face to mesh
        if valid_vertices:
            # Create face from vertices
            # Note: Vertices must be ordered to form a convex polygon
            face_vertices = create_ordered_polygon(valid_vertices)
            face_indices = [len(V) + idx for idx in range(len(face_vertices))]
            V.extend(face_vertices)
            P.append(face_indices)
            
            # Add vertices to global list if not already present (deduplication)
            # In analytic marching, vertices are unique per intersection, 
            # but sharing between faces is handled by topology.
            # Here we assume V stores unique geometric points.
            
        # Step 3: Neighbor Inference
        # For each boundary plane that yielded a valid vertex, 
        # flip the corresponding bit in s_current to get neighbor state
        for l, k, _ in set(valid_planes): # Use set to avoid duplicates
            s_neighbor = list(s_current)
            # Find index of neuron (l, k) in the global state vector
            neuron_idx = get_neuron_index(l, k, MLP_T)
            s_neighbor[neuron_idx] = 1 - s_neighbor[neuron_idx]
            s_neighbor_tuple = tuple(s_neighbor)
            
            if s_neighbor_tuple not in visited_states:
                S_bullet.append(s_neighbor_tuple)
                visited_states.add(s_neighbor_tuple)
                
        # Move current state to inactive
        # (Implicitly handled by visited_states check in future iterations)

    Z = {'V': V, 'P': P}
    return Z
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
*   **Complexity:** The naive complexity per analytic cell is $O(n^3 L^3)$ for enumerating plane pairs. With pivoting optimization, this reduces to $O(|V_P| n^2 L^2)$, where $|V_P| < 10$ is the number of vertices per face [S1, unofficial][S2]. The overall complexity is $O((n/2)^{2(L-1)} |V_P| n^4 L^2)$, which is exponential in network depth $L$ and polynomial in width $n$ [S1, unofficial][S2]. This contrasts with Marching Cubes, where complexity depends on discretized resolution [S1, unofficial][S2].
*   **Performance:** On Nvidia GPUs, parallel marching with ST triggering for 1,024 points is nearly an order-of-magnitude faster than CPU-based SGD triggering [S2]. AM is generally faster than comparative methods (GM, MC, MT, DC) at similar precision levels, even when competitors offload SDF evaluation to GPU [S1, unofficial].
*   **Strengths:** Exact recovery of the MLP's implicit surface; high precision on high-curvature areas; accuracy independent of grid resolution; naturally parallelizable [S1, unofficial][S2].
*   **Limitations:** High face counts require simplification; complexity grows exponentially with MLP depth; requires the surface to be representable by the ReLU MLP's linear regions [S1, unofficial][S2].

## Background
Analytic Marching was introduced to address the precision loss of discrete meshing methods like Marching Cubes when applied to deep implicit surface networks. It leverages the property that ReLU-based MLPs partition input space into linear regions, allowing the zero-level isosurface to be identified analytically [S1, unofficial][S2]. The method was proposed in papers by researchers from the School of ... (specific authors not fully listed in snippets, but associated with deep learning mesh reconstruction) [S1, unofficial][S2]. It is implemented in the publicly released AnalyticMesh package and tested on Nvidia GPUs [S2].

## Sources
[S1] Analytic Marching: An Analytic Meshing Solution from Deep Implicit Surface Networks, https://arxiv.org/abs/2002.06597v1, fetched 2026-10-26 (unofficial)
[S2] Learning and Meshing From Deep Implicit Surface Networks Using an Efficient Implementation of Analytic Marching, https://doi.org/10.1109/tpami.2021.3135007, fetched 2026-10-26
