# Simplified Marching Cubes

Also called: SMC discretization, binarized Marching Cubes

## Overview
Simplified Marching Cubes (SMC) is a discretization scheme for extracting surfaces from volumetric data that produces meshes with approximately half the vertices and triangles of standard Marching Cubes (MC) and Cuberille, halving memory requirements [S1]. It eliminates linear interpolation and large lookup tables by using only grid vertices and integer arithmetic, guaranteeing manifold meshes without holes [S1].

## How it works
**Inputs and Outputs:**
- Input: A scalar field $F(x, y, z)$ and a threshold $\lambda$.
- Output: A manifold mesh consisting of triangles formed by grid vertices.

**Data Structures:**
- **Vertex:** 3 short integers (2 bytes each), representing integer coordinates $< 65535$.
- **Triangle:** 3 long integers (4 bytes each), representing vertex indices.
- **Cube Configuration:** For each cube, a case indicator (1 byte) and coefficients for up to two planes ($hx + ky + lz + m = 0$) [S1]. The normal coefficients $(h, k, l) \in \{-1, 0, 1\}^3$ use 2 bytes, and $m \in \mathbb{N}$ uses 4 bytes [S1]. Total per cube: 7 bytes [S1].

**Definitions:**
- **Binarization:** $F_B(x, y, z) = 1$ if $F(x, y, z) \geq \lambda$, else $0$ [S1].
- **Node:** A positive vertex ($F_B=1$) [S1].
- **Interface Node:** A node with at least one negative neighbor in 6-connectivity [S1].
- **Vertex Index:** For vertex $n \in \{0, \dots, 7\}$, coordinates are $c_i^n = n \% 2$, $c_j^n = (n \% 4) / 2$, $c_k^n = n / 4$ [S1].
- **Cumulative Coordinate:** $C_x = \sum_{n \in \text{nodes}} c_x^n$ [S1].
- **Neighbor Count:** $N_i(n) = \overline{c_i^n} + 2 c_j^n + 4 c_k^n$, where $\overline{c}$ is the complement to 1 of $c$ [S1].
- **Triangle Type Criterion:** $C_L(n_1, n_2, n_3) = \sum_{l=1}^3 \sum_{m=l+1}^3 \left( \sum_{x=i,j,k} (c_x^{n_l} - c_x^{n_m})^2 \right)^2$. Values: Type I = 6, Type II = 14, Type III = 12 [S1].

**Algorithm Steps:**
For each cube in the grid:
1. Identify all nodes (positive vertices). Let $N_{nodes}$ be the count.
2. If $N_{nodes} \in \{0, 1, 2, 8\}$, output no triangles [S1].
3. If $N_{nodes} = 3$:
   - If $C_x = 0$ or $3$ for any axis $x \in \{i, j, k\}$, output one Type I triangle (nodes on one face) [S1].
   - Else, output no triangles.
4. If $N_{nodes} = 4$:
   - If $C_x = 0$ or $4$ for any axis $x$, output two Type I triangles on that face [S1].
   - If $C_x = 2$ for all axes $x$, output no triangles [S1].
   - If one node is not an interface node (exhaustive test), output one Type III triangle from the remaining three interface nodes [S1].
   - If one singular node has only negative neighbors, switch its status to positive, then process as 3 nodes (Case 8) to build one Type I triangle [S1].
   - Otherwise (Cases 11/14), output two Type II triangles identified by nested loops over nodes [S1].
5. If $N_{nodes} = 5$:
   - If $C_x = 1$ or $4$ for any axis $x$, output two Type II triangles identified by nested loops [S1].
   - If one singular node has only negative neighbors, switch its status, then process as 3 nodes (Case 9) to build one Type III triangle [S1].
   - Identify Type III triangle via nested loops [S1]. Find the negative vertex with node neighbors, switch its status, then process as 6 nodes (Case 20) to build remaining triangles (two Type II, one Type III) [S1].
6. If $N_{nodes} = 6$:
   - Identify two negative vertices that have only node neighbors (exhaustive test) [S1]. Build two Type III triangles formed by their neighbors [S1].
   - Otherwise (Case 20), output two Type II triangles formed by correctly ordered interface nodes [S1].
7. If $N_{nodes} = 7$:
   - Identify the single negative vertex. Form one Type III triangle using its three neighbors (which are interface nodes) [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def extract_smc_cube(vertices, threshold):
    # vertices: list of 8 scalar values per cube
    # threshold: float
    nodes = [n for n in range(8) if vertices[n] >= threshold]
    num_nodes = len(nodes)
    
    if num_nodes in (0, 1, 2, 8):
        return []
    
    # Compute cumulative coordinates
    C = [0, 0, 0]
    for n in nodes:
        C[0] += n % 2
        C[1] += (n % 4) // 2
        C[2] += n // 4
        
    def get_neighbors(n):
        return [
            ((n % 2) ^ 1) + 2 * ((n % 4) // 2) + 4 * (n // 4),
            (n % 2) + 2 * (((n % 4) // 2) ^ 1) + 4 * (n // 4),
            (n % 2) + 2 * ((n % 4) // 2) + 4 * ((n // 4) ^ 1)
        ]

    def is_interface(n):
        return any(nb not in nodes for nb in get_neighbors(n))
        
    interface_nodes = [n for n in nodes if is_interface(n)]
    triangles = []
    
    if num_nodes == 3:
        if any(c in (0, 3) for c in C):
            triangles.append((nodes[0], nodes[1], nodes[2]))
    elif num_nodes == 4:
        if any(c in (0, 4) for c in C):
            triangles.append((nodes[0], nodes[1], nodes[2]))
            triangles.append((nodes[0], nodes[2], nodes[3]))
        elif all(c == 2 for c in C):
            pass
        else:
            non_interface = [n for n in nodes if not is_interface(n)]
            if len(non_interface) == 1:
                if len(interface_nodes) >= 3:
                    triangles.append((interface_nodes[0], interface_nodes[1], interface_nodes[2]))
            else:
                singular = None
                for n in nodes:
                    if all(nb not in nodes for nb in get_neighbors(n)):
                        singular = n
                        break
                if singular is not None:
                    temp_nodes = [n for n in nodes if n != singular]
                    triangles.append((temp_nodes[0], temp_nodes[1], temp_nodes[2]))
                else:
                    triangles.append((nodes[0], nodes[1], nodes[2]))
                    triangles.append((nodes[0], nodes[2], nodes[3]))
    elif num_nodes == 5:
        if any(c in (1, 4) for c in C):
            triangles.append((nodes[0], nodes[1], nodes[2]))
            triangles.append((nodes[0], nodes[2], nodes[3]))
        else:
            singular = None
            for n in nodes:
                if all(nb not in nodes for nb in get_neighbors(n)):
                    singular = n
                    break
            if singular is not None:
                temp_nodes = [n for n in nodes if n != singular]
                temp_interface = [n for n in temp_nodes if is_interface(n)]
                if len(temp_interface) >= 3:
                    triangles.append((temp_interface[0], temp_interface[1], temp_interface[2]))
            else:
                neg_with_nodes = None
                for n in range(8):
                    if n not in nodes:
                        if any(nb in nodes for nb in get_neighbors(n)):
                            neg_with_nodes = n
                            break
                if neg_with_nodes is not None:
                    nodes.append(neg_with_nodes)
                    interface_nodes_sorted = sorted([n for n in nodes if is_interface(n)])
                    if len(interface_nodes_sorted) >= 4:
                        triangles.append((interface_nodes_sorted[0], interface_nodes_sorted[1], interface_nodes_sorted[2]))
                        triangles.append((interface_nodes_sorted[0], interface_nodes_sorted[2], interface_nodes_sorted[3]))
    elif num_nodes == 6:
        neg_vertices = [n for n in range(8) if n not in nodes]
        type_iii_count = 0
        for n in neg_vertices:
            if all(nb in nodes for nb in get_neighbors(n)):
                tri_nodes = sorted(get_neighbors(n))
                triangles.append((tri_nodes[0], tri_nodes[1], tri_nodes[2]))
                type_iii_count += 1
        if type_iii_count < 2:
            interface_nodes_sorted = sorted(interface_nodes)
            if len(interface_nodes_sorted) >= 4:
                triangles.append((interface_nodes_sorted[0], interface_nodes_sorted[1], interface_nodes_sorted[2]))
                triangles.append((interface_nodes_sorted[0], interface_nodes_sorted[2], interface_nodes_sorted[3]))
    elif num_nodes == 7:
        neg_vertex = [n for n in range(8) if n not in nodes][0]
        tri_nodes = sorted(get_neighbors(neg_vertex))
        triangles.append((tri_nodes[0], tri_nodes[1], tri_nodes[2]))
        
    return triangles
```

**Edge Cases and Pitfalls:**
- **Ambiguity:** SMC avoids MC's face configuration ambiguity by treating configurations 11 and 14 as identical (symmetrical) and using "MC-patch" logic, ensuring manifold meshes [S1].
- **Bias:** SMC systematically produces negative volume biases for convex objects and positive for concave objects. The volume bias is larger than MC or Cuberille [S1].
- **Accuracy:** Surface error for a discretized sphere converges to 7% for SMC, compared to ~0.4% for MC [S1].

## Operating characteristics
- **Time Complexity:** Faster than standard MC, with speedup increasing as internal surface area increases [S1].
- **Memory Complexity:** Half the memory of MC and Cuberille. Vertices use 6 bytes (3 shorts), triangles use 12 bytes (3 longs) [S1].
- **Accuracy:** Lower than MC, higher than Cuberille. Normal RMS error is ~10-12 degrees for binarized images, similar to MC, but higher for smooth images (MC ~4-6 degrees) [S1].
- **Usage:** Efficient for large images, moving boundary problems, and simulations where topological consistency (manifoldness) and speed are prioritized over high geometric fidelity [S1]. Used for computing effective diffusivities in porous media and simulating matrix deposition in Chemical Vapor Infiltration (CVI) and ablation modeling [S1].

## Background
SMC was developed by Vignoles et al. [S1] for materials science simulations, specifically for Chemical Vapor Infiltration (CVI) and ablation modeling. It was designed to provide an efficient, manifold-preserving discretization scheme that avoids the interpolation and lookup table overhead of standard MC [S1].

## Sources

[S1] Simplified Marching Cubes: an efficient discretization scheme for simulations of deposition/ablation in complex media, https://doi.org/10.1016/j.commatsci.2010.10.027, fetched 2026-10-26
