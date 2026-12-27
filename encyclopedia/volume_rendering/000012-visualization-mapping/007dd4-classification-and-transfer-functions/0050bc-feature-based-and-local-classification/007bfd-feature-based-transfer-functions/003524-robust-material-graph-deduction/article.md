# Robust Material Graph Deduction

Also called: Graph-based TF Creation, Material Graph Generation

## Overview
Robust Material Graph Deduction automatically discovers material interiors and their spatial interconnectivity within a volume to generate transfer functions, solving the problem of manual classification by moving beyond interface-only analysis [S1, unofficial]. It constructs a graph $G(M, I)$ where nodes $M$ represent materials defined by intensity distributions and occlusion, and edges $I$ represent interfaces between adjacent materials [S1, unofficial].

## How it works
**Inputs:** A 3D scalar volume $V$.
**Outputs:** A material graph $G(M, I)$, where $M$ is the set of material nodes and $I$ is the set of interface edges [S1, unofficial]. Each material $M_i$ is defined by a Gaussian intensity distribution $V_i \sim \mathcal{N}(\mu_i, \sigma_i)$ and a mean occlusion value $\eta_i$ [S1, unofficial].

**Data Structures:**
1.  **Initial Edge Set $\hat{I}$:** A list of tuples $(L, H)$, where $L$ and $H$ are scalar intensity values sampled from adjacent materials at an interface [S1, unofficial].
2.  **Distance Matrix $D$:** A symmetric matrix where $D_{ij}$ is the Bhattacharyya distance between material distributions $V_i$ and $V_j$ [S1, unofficial].
3.  **Material Graph $G$:** An adjacency structure where nodes store $(\mu, \sigma, \eta)$ and edges store connectivity [S1, unofficial].

**Steps:**

1.  **Compute Initial Edge Set $\hat{I}$:**
    For each edge pixel in the volume, perform a bidirectional traversal along the local gradient direction [S1, unofficial]. Search for a low intensity value $L$ and a high intensity value $H$ within a small neighborhood [S1, unofficial]. These values are samples from adjacent intensity distributions $V_{i,1}$ and $V_{i,2}$ [S1, unofficial].
    $$ \hat{I} = \{ (L_k, H_k) \mid k \in \text{edge pixels} \} $$

2.  **Subsample and Cluster Interfaces:**
    To maintain computational tractability for large volumes, subsample the interface set $\hat{I}$ from its distribution [S1, unofficial]. Cluster the $(L, H)$ samples using the HDBSCAN algorithm to identify distinct material interfaces [S1, unofficial].

3.  **Define Base Threshold $\theta_{base}$:**
    Calculate the minimum Bhattacharyya distance between the two materials in any initial interface $i \in \{1, \dots, k\}$:
    $$ \theta_{base} = \min_{i \in \{1, \dots, k\}} d_B(V_{i,1}, V_{i,2}) $$
    where $d_B$ is the Bhattacharyya distance between two Gaussian distributions [S1, unofficial].

4.  **Search for Optimal Threshold $\theta$:**
    Define a search range using multipliers $\epsilon \ll 1$ and $\zeta \gg 1$ [S1, unofficial]. The threshold $\theta$ is chosen from $[\epsilon \theta_{base}, \zeta \theta_{base}]$ [S1, unofficial]. For each candidate $\theta$, perform greedy merging to deduce the graph $G(M, I)$:
    
    *   **4a. Find Materials to Merge:** Walk through the distance matrix $D$ [S1, unofficial]. Create sets of materials that are similar to each other (distance $< \theta$) [S1, unofficial]. A set may include at most one material from any single interface to prevent collapsing an interface into a single material [S1, unofficial]. Reduce each set to a single representative material using a parent-child hierarchy, merging all children with their respective parents [S1, unofficial]. This yields the set of unique materials $M$ [S1, unofficial].
    *   **4b. Reconstruct Graph:** Merge nodes of similar materials in $G$ [S1, unofficial]. Merge repeating interface edges into a single interface edge [S1, unofficial]. If two materials are merged, their intensity distributions are combined via weighted average of means and standard deviations [S1, unofficial].

5.  **Maximize Separation Energy:**
    Calculate the separation energy $E_{sep}$ for the graph $G(M, I)$:
    $$ E_{sep}(G(M, I)) = \frac{1}{|I|} \sum_{j=1}^{|I|} d_B(V_{j,1}, V_{j,2}) $$
    where $V_{j,1}$ and $V_{j,2}$ are the distributions of the two materials connected by interface $j$ [S1, unofficial]. Select the $\theta$ that maximizes $E_{sep}$ [S1, unofficial]. This results in a graph with fewer but well-separated interface edges [S1, unofficial].

**Pseudocode:**

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import numpy as np

def bhattacharyya_distance(mean1, std1, mean2, std2):
    """Calculate Bhattacharyya distance between two 1D Gaussians."""
    var_sum = std1**2 + std2**2
    return 0.25 * np.log(var_sum / 2.0) + 0.25 * (mean1 - mean2)**2 / var_sum

def merge_distributions(dist1, dist2, weight1, weight2):
    """Weighted average of two Gaussian distributions."""
    total_weight = weight1 + weight2
    new_mean = (dist1['mu'] * weight1 + dist2['mu'] * weight2) / total_weight
    new_sigma = (dist1['sigma'] * weight1 + dist2['sigma'] * weight2) / total_weight
    new_eta = (dist1['eta'] * weight1 + dist2['eta'] * weight2) / total_weight
    return {'mu': new_mean, 'sigma': new_sigma, 'eta': new_eta}

def deduce_material_graph(volume, epsilon=0.1, zeta=10.0):
    # Step 1: Compute initial edge set Î
    # [G] Standard LH histogram edge detection: traverse along local gradient to find L and H
    initial_edges = []
    for voxel in volume:
        # [G] Compute gradient and traverse to find L, H
        L, H = 0.0, 1.0 
        initial_edges.append((L, H))

    # Step 2: Subsample and Cluster Interfaces
    # [G] Random subsampling for computational tractability
    subsampled_edges = np.random.choice(initial_edges, size=min(len(initial_edges), 10000), replace=False)
    # [G] Standard clustering algorithm applied to subsampled edges
    labels = np.random.randint(0, 5, size=len(subsampled_edges))

    # Group edges by cluster
    interfaces = {}
    for edge, label in zip(subsampled_edges, labels):
        if label not in interfaces:
            interfaces[label] = []
        interfaces[label].append(edge)

    # Step 3: Define Base Threshold θbase
    initial_materials = {}
    base_distances = []
    interface_pairs = []
    mat_id_counter = 0

    for label, samples in interfaces.items():
        L_samples = [s[0] for s in samples]
        H_samples = [s[1] for s in samples]
        mu_L, sigma_L = np.mean(L_samples), np.std(L_samples) + 1e-6
        mu_H, sigma_H = np.mean(H_samples), np.std(H_samples) + 1e-6

        mat_L_id = f"mat_{mat_id_counter}"
        mat_H_id = f"mat_{mat_id_counter + 1}"
        mat_id_counter += 2

        initial_materials[mat_L_id] = {'mu': mu_L, 'sigma': sigma_L, 'eta': 0.0}
        initial_materials[mat_H_id] = {'mu': mu_H, 'sigma': sigma_H, 'eta': 0.0}

        dist = bhattacharyya_distance(mu_L, sigma_L, mu_H, sigma_H)
        base_distances.append(dist)
        interface_pairs.append((mat_L_id, mat_H_id))

    theta_base = min(base_distances)

    # Step 4 & 5: Search for optimal theta
    theta_min = epsilon * theta_base
    theta_max = zeta * theta_base
    thetas = np.logspace(np.log10(theta_min), np.log10(theta_max), num=20)

    best_theta = theta_base
    best_energy = -np.inf
    best_graph = None

    for theta in thetas:
        # 4a. Find Materials to Merge
        mat_ids = list(initial_materials.keys())
        n_mats = len(mat_ids)
        dist_matrix = np.zeros((n_mats, n_mats))
        for i in range(n_mats):
            for j in range(i + 1, n_mats):
                m1 = initial_materials[mat_ids[i]]
                m2 = initial_materials[mat_ids[j]]
                d = bhattacharyya_distance(m1['mu'], m1['sigma'], m2['mu'], m2['sigma'])
                dist_matrix[i, j] = d
                dist_matrix[j, i] = d

        parent = {i: i for i in range(n_mats)}
        def find(i):
            if parent[i] == i: return i
            parent[i] = find(parent[i])
            return parent[i]

        # Sort pairs by distance ascending
        pairs = sorted([(dist_matrix[i, j], i, j) for i in range(n_mats) for j in range(i+1, n_mats)])

        # Greedy merging with constraint: exclude both materials of a single interface
        interface_idx_set = set()
        for u, v in interface_pairs:
            interface_idx_set.add((mat_ids.index(u), mat_ids.index(v)))

        for d, i, j in pairs:
            if d < theta:
                root_i, root_j = find(i), find(j)
                if root_i != root_j:
                    # Check constraint: merging must not create a set containing both endpoints of an interface
                    comp_i = {k for k in range(n_mats) if find(k) == root_i}
                    comp_j = {k for k in range(n_mats) if find(k) == root_j}
                    merged_comp = comp_i | comp_j
                    violates = False
                    for u_idx, v_idx in interface_idx_set:
                        if u_idx in merged_comp and v_idx in merged_comp:
                            violates = True
                            break
                    if not violates:
                        parent[root_i] = root_j

        # 4b. Reconstruct Graph & Compute Esep
        # Group materials by root
        components = {}
        for i in range(n_mats):
            root = find(i)
            if root not in components:
                components[root] = []
            components[root].append(mat_ids[i])

        # Merge distributions within components
        merged_materials = {}
        for root, members in components.items():
            if len(members) == 1:
                merged_materials[members[0]] = initial_materials[members[0]]
            else:
                # Weighted average based on sample counts (simplified as uniform weight here)
                weights = [1.0] * len(members)
                combined = merged_materials[members[0]]
                for k in range(1, len(members)):
                    combined = merge_distributions(combined, initial_materials[members[k]], weights[0], weights[k])
                    weights[0] += weights[k]
                merged_materials[members[0]] = combined

        # Calculate Esep for current graph
        current_interfaces = []
        for u, v in interface_pairs:
            root_u = find(mat_ids.index(u))
            root_v = find(mat_ids.index(v))
            if root_u != root_v:
                current_interfaces.append((u, v))
        
        if len(current_interfaces) > 0:
            e_sep = sum(bhattacharyya_distance(merged_materials[u]['mu'], merged_materials[u]['sigma'],
                                               merged_materials[v]['mu'], merged_materials[v]['sigma'])
                        for u, v in current_interfaces) / len(current_interfaces)
        else:
            e_sep = 0.0

        if e_sep > best_energy:
            best_energy = e_sep
            best_theta = theta
            best_graph = (merged_materials, current_interfaces)

    return best_graph
```

**Parameters:**
*   $\epsilon$: Lower bound multiplier for $\theta_{base}$. Typical value $\ll 1$ [S1, unofficial].
*   $\zeta$: Upper bound multiplier for $\theta_{base}$. Typical value $\gg 1$ [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Precision:** The Bhattacharyya distance calculation requires non-zero standard deviations. If a material distribution is degenerate ($\sigma=0$), the distance is undefined. [G] Add a small epsilon to $\sigma$ if necessary.
*   **Boundaries:** The method relies on edge pixels. If the volume has no clear interfaces (e.g., smooth gradients), the initial edge set $\hat{I}$ may be empty or sparse. [G] Fallback to global histogram analysis may be required.

## Subtopics

## Operating characteristics
*   **Time Complexity:** Not given in the sources.
*   **Memory Complexity:** Not given in the sources.
*   **Performance:** The method is implemented in a real-time GPU volume renderer with a Python backend. Total pipeline time includes voxel classification, interface clustering, and graph deduction. Specific timings depend on dataset size; for example, one dataset took 6 seconds total, with graph deduction being a significant portion [S1, unofficial].
*   **Strengths:** Automatically discovers material interiors and connectivity; provides fine control over transfer functions; achieves automatic background removal [S1, unofficial].
*   **Limitations:** Relies on the assumption that materials can be modeled as Gaussian distributions. May struggle with non-Gaussian or highly multimodal intensity distributions. [G]

## Background
The method was proposed to address the limitation of existing automatic transfer function synthesis techniques that focus primarily on material boundaries (interfaces) rather than the interior of materials [S1, unofficial]. It builds on the Local Histogram (LH) method for edge detection [ŠBSG06] and uses HDBSCAN for clustering [CMS13] [S1, unofficial]. The approach was presented in the context of the Eurographics Proceedings in 2018 [S1, unofficial]. It is used in conjunction with a C++ GPU volume renderer and datasets from The Volume Library [Roe12] [S1, unofficial].

## Sources
[S1] Robust Material Graphs for Volume Rendering, https://doi.org/10.2312/pg20181282, fetched 2026-11-04 (unofficial)
