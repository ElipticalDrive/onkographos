# Time-varying Contour Topology Tracking

Also called: Contour Tree Labeling, JT/ST Intersection Method, Join Tree Correspondence Computation, Time-Varying Contour Topology Correspondence (Steps 2-4), Time-varying contour topology tracking via Join/Separate Trees

## Overview
Time-varying Contour Topology Tracking establishes temporal correspondence between isosurfaces in time-varying scalar fields by maintaining and intersecting labeled Join Trees (JT) and Separate Trees (ST) across consecutive timesteps [S1]. It solves the problem of tracking topological changes (merges, splits, collisions) in contour evolution by labeling the JT from time $t$ with edge sets derived from time $t+1$, then intersecting these labels with those from the ST to determine precise contour mapping [S1]. Unlike static contour tree analysis, this method explicitly handles the dynamic intersection of upper and lower objects between timesteps to resolve topology changes [S1].

## How it works
The method operates on a simplicial mesh domain where vertex positions and connectivity are assumed identical across timesteps $t$ and $t+1$ [S1]. It constructs labeled Join Trees (JT) and Separate Trees (ST) for both timesteps and computes correspondence through five steps [S1]. The core output is a Topology Change Graph (TCG) or labeled contour trees that map contours $C_{kt}$ at time $t$ to contours $C_{k't+1}$ at time $t+1$ [S1].

**Inputs and Outputs:**
*   **Inputs:** Augmented Contour Trees $ACT_t, ACT_{t+1}$; domain mesh vertices $V_t, V_{t+1}$ (sorted by function value); scalar field values $f_t, f_{t+1}$ [S1].
*   **Outputs:** Labeled Join Tree $JTE_{t+1}$; Labeled Separate Tree $STE_{t+1}$; Topology Change Graph (TCG) nodes and edges representing contour evolution [S1].

**Data Structures:**
*   **$N_t[v]$:** An array storing the latest node in the join tree belonging to the same object as vertex $v$ at time $t$ [S1].
*   **$ESET(edge)$:** A set of edge IDs (labels) associated with an edge in the output tree, determined when one of the two nodes in the edge is created [S1].
*   **$E(v_1, v_2)$:** A function returning a Contour Tree (CT) edge ID for the location of vertices $v_1$ and $v_2$ [S1].
*   **$P(v)$ and $C(v)$:** Functions returning the parent and child vertex connected to $v$ in the Augmented Contour Tree (ACT) [S1]. If $v$ is a join or split, these may return multiple vertices, requiring multiple function applications [S1].
*   **$LowestVtx(X_{kt})$:** Returns the vertex with the lowest function value belonging to upper object $X_{kt}$ [S1].
*   **$V2X(v, t_0)$:** Returns the upper object at time $t_0$ covering the location of $v$, or `None` if no upper object covers $v$ [S1].
*   **Union-Find:** Used to maintain object membership for each vertex $v$, enabling efficient implementation of $LowestVtx$ and $V2X$ [S1].

**Numbered Steps:**

1.  **Sort Vertices:** Sort vertices of the domain mesh $M_t$ in increasing order of function value [S1]. Complexity: $O(N \log N + M)$ [S1].
2.  **Label Join Tree at Time $t$ ($JTE_t$):** Process vertices of $M_t$ in decreasing order of function value to build and label the Join Tree $JT_t$ [S1].
    *   For each vertex $v$:
        *   If $v$ is an **upper leaf**: Create node $n$ with value $f_t(v)$ and label $\{E(v, C(v))\}$ [S1].
        *   If $v$ is a **join or split**: Create node $n$ with value $f_t(v)$ and label $ESET(N_t[P(v)]) \setminus \{E(v, P(v))\} \cup \{E(v, C(v))\}$ [S1].
        *   If $v$ is a **lower leaf**: Create node $n$ with value $f_t(v)$ and label $ESET(N_t[P(v)]) \setminus \{E(v, P(v))\}$ [S1].
        *   If $v$ is **regular**: $N_t[v] \leftarrow N_t[P(v)]$ [S1].
        *   Otherwise (if $v$ is a critical point processed above): $N_t[v] \leftarrow n$ [S1].
    *   Complexity: $O(N \log N + (c_t)^2)$ [S1].
3.  **Compute Correspondence ($JTC_{t+1}$):** Process vertices from $M_t$ and $M_{t+1}$ in decreasing order of function value [S1]. Mark regions $\{x | f_t(x) \ge f_t(v)\}$ and $\{x | f_{t+1}(x) \ge f_{t+1}(v)\}$ incrementally [S1]. Detect three events: collision of upper objects, topology change in $t+1$, and topology change in $t$ [S1].
    *   **Collision Detection:** Check neighboring vertices $v'$ of current vertex $v$ [S1]. If $v'$ is covered by an upper object from the other timestep but $v$ is not, compute collision point $x_c$ on edge $(v, v')$ using Piecewise Linear (PL) interpolation [S1]. Compute $f(x_c)$ using $f_t(v), f_{t+1}(v), f_t(v'), f_{t+1}(v')$ [S1].
    *   **Label Update on Collision:** If two objects meeting at $x_c$ have not collided yet, create a new node in $JT_{t+1}$ with value $f(x_c)$, connect to parent, and update label to the union of edge sets of the two colliding objects [S1].
    *   **Significant Overlap Check:** Maintain a table of overlapping object pairs [S1]. Each object maintains a list of collided objects and the number of vertices in the overlap region [S1]. If the number of overlapping vertices exceeds a predefined threshold, update the label as in the collision case [S1].
    *   **Leaf/Join Handling in $t+1$:**
        *   If $v$ is an **upper leaf** at $t+1$: Create node $n$ with value $f_{t+1}(v)$ [S1]. If an upper object $X_{kt}$ exists at $t$ at $v$'s location, label $n$ with $X_{kt}$'s edge set; else empty set [S1].
        *   If $v$ is a **join** at $t+1$: Create node $n$, label with union of edge sets of merged objects, connect to parents [S1].
    *   **Leaf/Join Handling in $t$:**
        *   If $v$ is an **upper leaf** at $t$: Insert $CT_t$ edge ID into the edge set of the object at $t+1$ containing $v$ [S1].
        *   If $v$ is a **join, split, or lower leaf** at $t$: Find overlapping objects $X_{k't+1}$ at $t+1$ and update their edge sets [S1].
    *   Complexity: $O(N \log N + M + (c_t)^2 \cdot c_{t+1})$ [S1].
4.  **Transfer Labels to $JT_{t+1}$:** Visit each edge of $JT_{t+1}$ [S1]. Copy its label to all corresponding edges in $CT_{t+1}$ [S1]. One edge in $JT_{t+1}$ may correspond to multiple edges in $CT_{t+1}$ [S1].
    *   Let $ea$ be sorted edges of $JTE_{t+1}$ [S1].
    *   For each edge $ea[i]$ with nodes $(n_a, n_b)$: Decompose $(n_a, n_b)$ into $(n_a, n_1), (n_1, n_2), \dots, (n_m, n_b)$ based on labels of $JTC_{t+1}$ [S1].
    *   For each $e_k \in ESET(ea[i])$: Copy labels of $(n_a, n_1), \dots, (n_m, n_b)$ to $e_k$ from $JTC_{t+1}$ [S1].
    *   Complexity: $O((c_{t+1})^2 \cdot c_t)$ [S1].
5.  **Intersect Labels (ST/JT):** Visit each edge of $CT_{t+1}$ [S1]. Compute the intersection of edge sets (labels) from the two contour trees ($JT_{t+1}$ and $ST_{t+1}$) to determine the final contour correspondence [S1].
    *   Complexity: $O((c_{t+1})^2 \cdot (c_t)^2)$ [S1].

**Runtime TCG Construction:**
To construct the Topology Change Graph (TCG) for a selected isovalue $w_0$:
1.  Find intersection points between $CT_t, CT_{t+1}$ and the line $y=w_0$ [S1].
2.  Each intersection point in $CT_{t+1}$ represents a contour $C_{k't+1}$ with an edge set $E$ [S1].
3.  $C_{k't+1}$ evolves from contours with $w_0$ on edges in $E$ [S1].
4.  Map points to construct TCG nodes $N_{kt}$ and edges representing evolution [S1].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def Step2_LabelJT(ACT_t, va, N_t, f_t, E, C, P, CreateNode, Connect, ESET):
    # va is vertices of Mt sorted in increasing order
    for i in range(len(va) - 1, -1, -1):
        v = va[i]
        if v.is_upper_leaf():
            n = CreateNode(f_t(v), {E(v, C(v))})
            N_t[v] = n
        elif v.is_join_or_split():
            label = ESET(N_t[P(v)]) - {E(v, P(v))} | {E(v, C(v))}
            n = CreateNode(f_t(v), label)
            Connect(n, N_t[P(v)])
            N_t[v] = n
        elif v.is_lower_leaf():
            label = ESET(N_t[P(v)]) - {E(v, P(v))}
            n = CreateNode(f_t(v), label)
            Connect(n, N_t[P(v)])
            N_t[v] = n
        elif v.is_regular():
            N_t[v] = N_t[P(v)]

def Step3_ComputeCorrespondence(JTE_t, ACT_t, ACT_t_plus_1, va2, N_t, N_t_plus_1, f_t, f_t_plus_1, E, C, P, CreateNode, Connect, ESET, LowestVtx, V2X):
    # va2 is vertices of Mt and Mt_plus_1 sorted in increasing order, tagged with time
    for i in range(2 * len(va2) - 1, -1, -1):
        v, time = va2[i]
        # Collision Detection: Check neighboring vertices v' of v.
        # If v' is covered by an upper object from the other timestep but v is not,
        # compute collision point xc on edge (v, v') using PL interpolation.
        # Compute f(xc) using f_t(v), f_t_plus_1(v), f_t(v'), f_t_plus_1(v').
        # If collisions between object sets Xt and Xt_plus_1 occur when w decreases:
        # Source does not specify implementation for collision detection loop
        for xc in detected_collision_points:
            lv1 = LowestVtx(Xkt)
            lv2 = LowestVtx(Xk_prime_t_plus_1)
            label = ESET(N_t[lv1]) | ESET(N_t_plus_1[lv2])
            n = CreateNode(f(xc), label)
            Connect(n, N_t_plus_1[lv2])
            N_t_plus_1[lv2] = n
        if time == t_plus_1:
            if v.is_upper_leaf():
                obj_t = V2X(v, t)
                if obj_t is not None:
                    label = ESET(N_t[LowestVtx(obj_t)])
                else:
                    label = set()
                n = CreateNode(f_t_plus_1(v), label)
                N_t_plus_1[v] = n
            elif v.is_join():
                n = CreateNode(f_t_plus_1(v), ESET(N_t_plus_1[P(v)]))
                Connect(n, N_t_plus_1[P(v)])
                N_t_plus_1[v] = n
            elif v.is_split_or_lower_leaf_or_regular():
                if v.is_lowest_of_whole_tree():
                    n = CreateNode(f_t_plus_1(v), set())
                    Connect(n, N_t_plus_1[P(v)])
                else:
                    N_t_plus_1[v] = n
        elif time == t:
            if v.is_upper_leaf():
                obj_t_plus_1 = V2X(v, t_plus_1)
                if obj_t_plus_1 is not None:
                    n_prime = N_t_plus_1[LowestVtx(obj_t_plus_1)]
                    label = {E(v, C(v))} | ESET(n_prime)
                    n = CreateNode(f_t(v), label)
                    Connect(n, n_prime)
                    N_t_plus_1[LowestVtx(obj_t_plus_1)] = n
            elif v.is_join_or_split_or_lower_leaf():
                obj_t = V2X(v, t)
                # Source does not specify implementation for overlapping objects iteration
                for Xk_prime_t_plus_1 in overlapping_objects(obj_t, t_plus_1):
                    w = LowestVtx(Xk_prime_t_plus_1)
                    label = ESET(N_t_plus_1[w]) - {E(v, P(v))} | {E(v, C(v))}
                    n = CreateNode(f_t(v), label)
                    Connect(n, N_t_plus_1[w])
                    N_t_plus_1[w] = n

def Step4_TransferLabels(JTC_t_plus_1, JTE_t_plus_1):
    ea = sorted_edges(JTE_t_plus_1)
    for i in range(len(ea) - 1, -1, -1):
        na, nb = nodes_of_edge(ea[i])
        # Decompose edge based on labels in JTC_t_plus_1
        segments = Decompose(na, nb, JTC_t_plus_1)
        for ek in ESET(ea[i]):
            for segment in segments:
                CopyLabels(segment, ek, from=JTC_t_plus_1)
```

## Subtopics

### Interactive Contour Tracking via Topology Change Graph
An interactive algorithm that selects, extracts, and tracks specific contours over time using the Topology Change Graph (TCG) and contour trees [S1]. When a user selects a point on an edge of the Contour Tree (CT), the seed cell intersecting that contour is computed at runtime, and the contour is extracted using seed set propagation [S1]. For tracking, the TCG for an isovalue $w_0$ is used: selecting a node $N_{kt}$ identifies the corresponding point in $CT_t$, extracts $C_{kt}$, and uses TCG edge connectivity to identify and extract contours in $t+1$ (and $t-1$) connected to $N_{kt}$ [S1]. This allows efficient extraction by avoiding unnecessary cell visits [S1].

## Operating characteristics
*   **Time Complexity:**
    *   Step 1: $O(N \log N + M)$ [S1].
    *   Step 2: $O(N \log N + (c_t)^2)$ [S1].
    *   Step 3: $O(N \log N + M + (c_t)^2 \cdot c_{t+1})$ [S1].
    *   Step 4: $O((c_{t+1})^2 \cdot c_t)$ [S1].
    *   Step 5: $O((c_{t+1})^2 \cdot (c_t)^2)$ [S1].
    *   Where $N$ is vertices, $M$ is tetrahedra, and $c_t, c_{t+1}$ are critical points [S1].
*   **Measured Performance:**
    *   **Hemoglobin Dataset:** Step 1: 116s, Step 2: 13s, Step 3: 357s, Step 4: 5241s, Step 5: 25118s [S1].
    *   **Vortex Dataset:** Step 1: 244s, Step 2: 9s, Step 3: 411s, Step 4: 3683s, Step 5: 3412s [S1].
*   **Strengths:** Precomputes geometric properties (area, volume) for all possible contours per timestep, allowing real-time evaluation and coloring based on quantities [S1]. Efficiently tracks topological events (create, disappear, merge, split, continue, genus change) [S1].
*   **Limitations:** Steps 4 and 5 are generally slow due to the complexity of label transfer and intersection [S1]. The algorithm requires simplicial meshes; converting rectilinear grids to tetrahedra can reduce speed and introduce artifacts [S1].
*   **Optimization:** In practice, only Steps 1, 2, and 3 are performed to save preprocessing time [S1]. Labeled $JT_{t+1}$ and $ST_{t+1}$ are maintained, and runtime correspondence is computed by intersecting edge sets at mapped points $p_{JT_t}$ and $p_{ST_t}$ [S1].

## Background
The method was introduced in [S1]. It builds on the contour tree [Parent](9312-contour-tree.md), which uses concepts from Morse theory to capture changes in the topology of a scalar field at critical points. The approach addresses the challenge of finding correspondence between contours of consecutive isosurfaces in time-varying data, such as hemoglobin dynamics and turbulent vortex simulations [S1]. The Topology Change Graph (TCG) was developed to visualize these topological events and aid in interactive feature selection [S1].

## Sources
[S1] Time-varying contour topology, https://doi.org/10.1109/tvcg.2006.16, fetched 2026-11-08
