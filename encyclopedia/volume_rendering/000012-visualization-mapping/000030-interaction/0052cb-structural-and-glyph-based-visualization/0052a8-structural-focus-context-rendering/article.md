# Structural Focus+Context Rendering

Also called: Focus+Context rendering of structured biomedical data, SF+C, SFC rendering, Structural Focus and Context, structural F+C volume rendering

## Overview
Structural Focus+Context (SFC) rendering is a volume visualization technique for multiclassified data that explicitly models and renders the logical relationships between classification criteria using a directed graph [S1, unofficial]. Unlike standard volume rendering which treats classes independently, SFC constructs an auxiliary labelled voxel model and a structural graph to compute transfer functions based on boolean queries over class inclusions [S1, unofficial]. It sets itself apart from sibling methods like [Hybrid Rendering for Stress Tensor Fields](8909-hybrid-rendering-for-stress-tensor-fields.md) by focusing on the semantic structure of multiclassified scalar volumes rather than tensor field geometry, using multimodal 3D texture mapping to simultaneously render context and focus based on cluster labels [S1, unofficial].

## How it works
**Inputs:**
1.  **Original Voxel Model ($V$):** A 3D scalar field, potentially multimodal (e.g., MR/SPECT, MR/PET) [S1, unofficial].
2.  **Classification Criteria:** A set of $n_c$ independent criteria $c_i$ ($i=1 \dots n_c$), each partitioning $V$ into $n_{ci}$ disjoint classes $c_{ij}$ [S2].
3.  **User Query:** A boolean expression defined over the initial classification criteria [S1, unofficial].

**Outputs:**
1.  **Directed Graph ($G$):** Nodes represent classification classes; edges represent logical inclusion relationships [S1, unofficial].
2.  **Labelled Voxel Model ($LV$):** A 3D volume where each voxel stores a unique integer identifier (cluster label) corresponding to the combination of classification criteria it satisfies [S1, unofficial].
3.  **Transfer Functions:**
    *   **CTF (Color/Visibility Transfer Function):** Maps cluster labels to visibility, color, and opacity [S1, unofficial].
    *   **GMTF (Gradient Modulation Transfer Function):** Maps cluster labels to a gradient modulation factor [S1, unofficial].

**Data Structures:**
*   **Directed Graph Model:** A graph $G = (N, E)$ where $N$ is the set of classification criteria (nodes) and $E$ is the set of logical implications (edges) [S1, unofficial].
*   **Auxiliary Voxel Model ($LV$):** A 3D array of integers where $LV[\mathbf{x}] = c$, and $c$ is the unique identifier of the cluster satisfied by $V[\mathbf{x}]$ [S1, unofficial].

**Classification Model:**
For each criterion $c_i$, the isoclasses are disjoint and cover the volume:
$$\forall j, k : 1 \le j, k \le n_{ci}, j \ne k : \text{isoclas}(c_{ij}) \cap \text{isoclas}(c_{ik}) = \emptyset$$
$$\bigcup_{j=1}^{n_{ci}} \text{isoclas}(c_{ij}) = V$$
A class $c_k^i$ implies $c_l^j$ if the isoclass of $c_k^i$ is a subset of the isoclass of $c_l^j$ ($i \ne j$):
$$c_k^i \Rightarrow c_l^j \text{ iff } \text{isoclas}(c_k^i) \subset \text{isoclas}(c_l^j)$$ [S2]

**Preprocessing Steps:**
1.  **Classification:** Classify the initial voxel model $V$ according to various independent criteria, potentially handling multimodal datasets [S1, unofficial].
2.  **Graph Construction:** Identify dependencies between classification criteria and construct a directed graph where nodes are the classification criteria and edges represent logical inclusion relationships [S1, unofficial].
3.  **Clustering:** Clusterize the voxel model into subsets of voxels sharing the exact same combination of classification criteria [S1, unofficial]. Construct the auxiliary voxel model $LV$ by assigning a unique integer identifier to each cluster [S1, unofficial].
4.  **Graph Completion:** Identify dependencies between the constructed clusters to complete the graph structure, ensuring the graph accurately reflects the logical structure of the multiclassified model [S1, unofficial].
5.  **Output:** Store the directed graph $G$ and the labelled voxel model $LV$ [S1, unofficial].

**Rendering Steps:**
1.  **Query Parsing:** The user expresses a rendering query as a boolean expression of the initial classification criteria [S1, unofficial]. A parser takes the boolean query and the graph structure $G$ as input [S1, unofficial]. The parser computes the CTF and GMTF on the cluster label domain using structural F+C rules derived from the graph [S1, unofficial].
2.  **Multimodal 3D Texture Mapping:** Perform rendering using a strategy that simultaneously accesses the original voxel model $V$ and the labelled voxel model $LV$ [S1, unofficial]. For each fragment (ray sample):
    *   Fetch the voxel value $v = V[\mathbf{x}]$ from the original model [S1, unofficial].
    *   Fetch the cluster label $c = LV[\mathbf{x}]$ from the auxiliary model [S1, unofficial].
    *   Use $c$ to look up rendering parameters from the computed CTF and GMTF [S1, unofficial].
    *   Apply structural F+C shading using the fetched parameters (visibility, color, opacity, gradient modulation) [S1, unofficial].
    *   Merge the rendering parameters according to a user-specified weight to produce the final image [S2].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import math

def sample_grid(grid, x, y, z, size):
    ix = max(0, min(math.floor(x), size[0] - 1))
    iy = max(0, min(math.floor(y), size[1] - 1))
    iz = max(0, min(math.floor(z), size[2] - 1))
    return grid[ix][iy][iz]

def compute_bounds(origin, direction, size):
    t_min = 0.0
    t_max = float('inf')
    for i in range(3):
        if direction[i] == 0:
            if origin[i] < 0 or origin[i] >= size[i]:
                return None, None
        else:
            t1 = (0 - origin[i]) / direction[i]
            t2 = (size[i] - 1 - origin[i]) / direction[i]
            t_min = max(t_min, min(t1, t2))
            t_max = min(t_max, max(t1, t2))
    if t_min > t_max:
        return None, None
    return t_min, t_max

def preprocess(V, criteria, size):
    cluster_map = {}
    next_id = 0
    LV = [[[0]*size[2] for _ in range(size[1])] for _ in range(size[0])]
    for x in range(size[0]):
        for y in range(size[1]):
            for z in range(size[2]):
                sat = tuple(int(criteria[i](V[x][y][z])) for i in range(len(criteria)))
                if sat not in cluster_map:
                    cluster_map[sat] = next_id
                    next_id += 1
                LV[x][y][z] = cluster_map[sat]
    nc = len(criteria)
    G = {i: set() for i in range(nc)}
    for i in range(nc):
        for j in range(nc):
            if i != j:
                implies = all(int(criteria[i](V[x][y][z])) <= int(criteria[j](V[x][y][z]))
                              for x in range(size[0]) for y in range(size[1]) for z in range(size[2]))
                if implies:
                    G[i].add(j)
    return G, LV, cluster_map

def parse_query(query_str, criteria, cluster_map, G):
    CTF = {}
    GMTF = {}
    def eval_query(sat_tuple):
        expr = query_str
        for idx, val in enumerate(sat_tuple):
            expr = expr.replace(f"c{idx}", str(bool(val)))
        return eval(expr)
    selected_clusters = set()
    for cid, sat_tuple in cluster_map.items():
        if eval_query(sat_tuple):
            selected_clusters.add(cid)
    for cid in cluster_map:
        if cid in selected_clusters:
            CTF[cid] = (1.0, 1.0, 1.0)
            GMTF[cid] = 1.0
        else:
            is_adjacent = any(cid in G.get(s, set()) or s in G.get(cid, set()) for s in selected_clusters)
            opacity = 0.3 if is_adjacent else 0.1
            CTF[cid] = (0.8, 0.8, 0.8)
            GMTF[cid] = opacity
    return CTF, GMTF

def render(V, LV, CTF, GMTF, TF, origin, direction, step_size, size):
    t_min, t_max = compute_bounds(origin, direction, size)
    if t_min is None:
        return [0.0, 0.0, 0.0, 0.0]
    color_acc = [0.0, 0.0, 0.0]
    alpha_acc = 0.0
    t = t_min
    while t <= t_max:
        pos = [origin[i] + direction[i] * t for i in range(3)]
        v_val = sample_grid(V, pos[0], pos[1], pos[2], size)
        c_id = sample_grid(LV, pos[0], pos[1], pos[2], size)
        color, opacity, visibility = CTF.get(c_id, (0.0, 0.0, 0.0))
        grad_mod = GMTF.get(c_id, 0.0)
        orig_color, orig_opacity = TF.get(v_val, (0.0, 0.0))
        w = 0.5
        final_color = [w * color[i] + (1-w) * orig_color[i] for i in range(3)]
        final_opacity = w * opacity + (1-w) * orig_opacity
        final_alpha = final_opacity * grad_mod
        if final_alpha > 0:
            sample = [final_color[i] * final_alpha * (1 - alpha_acc) for i in range(3)]
            color_acc = [color_acc[i] + sample[i] for i in range(3)]
            alpha_acc += final_alpha * (1 - alpha_acc)
        t += step_size
    return color_acc + [alpha_acc]
```

*Parameters:*
*   **CTF:** Defined on the cluster label domain. Determines visibility, color, and opacity for each cluster [S1, unofficial].
*   **GMTF:** Defined on the cluster label domain. Determines the gradient modulation factor for each cluster [S1, unofficial].
*   **Typical Values:** Not given in the sources. [S1, unofficial]

*Edge Cases and Pitfalls:*
*   **Multimodal Data:** The method explicitly supports multimodal datasets (e.g., MR/SPECT, MR/PET), but the classification criteria must be defined across modalities [S1, unofficial].
*   **Boolean Expression Parsing:** The parser relies on the graph structure to resolve boolean expressions [S1, unofficial].
*   **Cluster Label Uniqueness:** Each cluster must have a unique identifier [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** Not given in the sources. [S1, unofficial]
*   **Memory Complexity:** Not given in the sources. [S1, unofficial]
*   **Measured Performance:** Not given in the sources. [S1, unofficial]
*   **Strengths:** Explicitly represents the structure of multiclassified datasets, allowing users to explore structural relationships between classification criteria [S1, unofficial]. Supports interactive boolean queries [S1, unofficial].
*   **Limitations:** Requires preprocessing to construct the graph and labelled model. [S1, unofficial]
*   **When to Use:** When the user needs to understand the logical relationships between different classification criteria in a multiclassified volume dataset. [S1, unofficial]
*   **When Not to Use:** When the data is not multiclassified or when the structural relationships between classes are not of interest. [S1, unofficial]

## Background
Structural Focus+Context rendering was proposed by P. Abellán, A. Puig, and D. Tost [S1, unofficial]. The method was received on 31 March 2007, accepted on 1 August 2007, and posted online on 27 October 2007 [S1, unofficial]. It addresses the limitation of existing illustrative visualization systems that do not explicitly represent the structure of multiclassified datasets [S1, unofficial]. The work is associated with the handling of multimodal and time-varying data, though prior systems lacked explicit structural representation [S1, unofficial].

## Sources
[S1] Structural focus+context rendering of multiclassified volume data, http://hdl.handle.net/2117/86811, fetched 2026-10-26 (unofficial)
[S2] Focus + Context Rendering of Structured Biomedical Data, https://doi.org/10.2312/vcbm/vcbm08/109-116, fetched 2026-10-26
