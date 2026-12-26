# Extended Tandem Algorithm

Also called: Parallel Bloc-wise Extension, Parallel Tandem Algorithm, Parallel Tandem Algorithm with Component Dumping, Parallel tandem with dumping

## Overview
The Extended Tandem Algorithm is a parallel, bloc-wise extension of the Tandem Algorithm [3675-tandem-algorithm.md] designed to extract and simplify isosurfaces from very large volumetric datasets while minimizing memory consumption [S1, S2]. It solves the scalability bottleneck of the sequential Tandem Algorithm, where queue updates and simplification steps become too memory-intensive for high-resolution data, such as generating 1,250,000 triangles per layer on a $1626 \times 7028 \times 2000$ dataset [S1, S2]. Unlike the parent method, which processes the entire volume in a single pass, this method splits the dataset into blocks, distributes them across computing nodes, and employs a component dumping mechanism to persist finalized surface components to disk [S1, S2]. This allows the extraction process to continue on sub-parts of the dataset without losing previously computed geometry, making it suitable for geophysical datasets with numerous small, disconnected components [S1, S2].

## How it works
The algorithm operates using a worker-manager architecture [S2]. The dataset is split into blocks and distributed to computing nodes (workers) [S2]. Each worker extracts and semi-simplifies a local isosurface, then merges it with adjacent semi-simplified isosurfaces received from other workers [S2]. The core simplification logic relies on the Tandem Algorithm's edge collapse strategy with a "time lag" mechanism to prevent artifacts near the advancing front [S1, S2].

### Data Structures
*   **Priority Queue Q**: Stores edge candidates for collapse, ordered by their global cost $\varepsilon_\alpha(c)$ [S1].
*   **Priority Queue W**: Stores blocked edges, ordered by their reach value to delay collapses near the advancing front [S1].
*   **Task Structure**: Composed of a task type and a worker ID [S2]. Task types are `EXTRACT` (extract surface from sub-block), `SEND` (send mesh to target worker), `MERGE` (merge received mesh with current surface), and `FINISHED` (stop worker) [S2].

### Simplification Metrics
The edge collapse cost $\varepsilon_\alpha(c)$ balances shape measure and mesh isotropy [S1]:

$$ \varepsilon_\alpha(c) = c^T \left[ (1 - \alpha) \frac{H_c}{W_c} + \alpha \frac{G_c}{W} \right] c $$

Where:
*   $\alpha$ is the isotropy parameter (typically 0.4) [S1, S2].
*   $H_c$ is a positive definite matrix related to the shape measure [S1].
*   $W_c$ is the sum of areas of neighboring triangles $U_c$ [S1].
*   $G_c$ is a matrix related to the mesh isotropy criterion [S1].
*   $W$ is a normalization factor [S1].

The **shape measure** $h_c(x)$ for a point $x$ is:
$$ h_c(x) = \frac{1}{W_c} \sum_{t \in U_c} w_t d^2(x, P_t) = \frac{1}{2} x^T H_c x $$
where $P_t$ is the plane of triangle $t$, $w_t$ is its area, and $U_c$ is the patch of neighboring triangles [S1].

The **mesh isotropy** criterion $g_c(x)$ is:
$$ g_c(x) = \sum_{t \in S_{ab}} w_t (\|x - \hat{t}\|^2 + \text{avg}(t)) = x^T G_c x $$
where $S_{ab}$ is the set of triangles containing vertices $a, b$ or both, $\hat{t}$ is the barycenter of triangle $t$, and $\text{avg}(t) = \frac{1}{2}(\|p\|^2 + \|q\|^2 + \|r\|^2)$ with $p, q, r$ vectors from $\hat{t}$ to vertices [S1].

A candidate edge collapse is rejected if its shape measure $\varepsilon_0(c)$ exceeds the maximum shape error threshold $E_0$ [S1, S2].

### Time Lag and Reach
To prevent artifacts, the algorithm uses a time lag mechanism [S1]. The **reach** of an edge collapse $c$ is defined as:
$$ \text{reach}(c) = \text{height}(c) + \text{rad}(c) $$
where $\text{height}(c) = (\text{height}(a) + \text{height}(b))/2$ and $\text{rad}(c) = (\|a - b\| + \text{rad}(a) + \text{rad}(b))/2$ [S1]. For new vertices, $\text{rad}=1$ [S1]. An edge is prevented from collapsing if $\text{reach}(c) \ge \text{rank}(\text{front})$, where $\text{rank}(\text{front})$ is the maximum rank (coordinate along extraction direction) of the extracted layers [S1]. Blocked edges are stored in queue $W$ and moved to $Q$ via the `activate` function when their reach is less than the current front rank [S1].

### Worker Loop
Workers run an infinite loop requesting tasks from the worker manager until a `FINISHED` task is received [S2].

> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
# IPC and state management helpers representing message passing and manager state checks
def receive_task_from_manager(): pass
def send_task_to_worker(worker_id, task_type, target=None): pass
def check_waiting_surface(worker_id): return False
def find_neighbor_worker(worker_id): return None
def find_next_block(worker_id): return None
def run_tandem_extraction(E0): pass
def send_mesh_to_worker(target_id): pass
def clear_current_surface(): pass
def receive_mesh_from_worker(): return None
def merge_and_simplify(mesh, E0): pass
def get_current_surface(): return None
def request_task_id_from_worker(): return None

def worker(E0: float):
    finished = False
    while not finished:
        task = receive_task_from_manager()
        if task.type == "EXTRACT":
            run_tandem_extraction(E0)
        elif task.type == "SEND":
            send_mesh_to_worker(task.target)
            clear_current_surface()
        elif task.type == "MERGE":
            merge_and_simplify(receive_mesh_from_worker(), E0)
        elif task.type == "FINISHED":
            merge_and_simplify(get_current_surface(), E0)
            finished = True

def worker_manager():
    finished = False
    while not finished:
        id = request_task_id_from_worker()
        if check_waiting_surface(id):
            send_task_to_worker(id, "MERGE")
        elif find_neighbor_worker(id) is not None:
            target_id = find_neighbor_worker(id)
            send_task_to_worker(id, "SEND", target_id)
        elif find_next_block(id) is not None:
            block_id = find_next_block(id)
            send_task_to_worker(id, "EXTRACT", block_id)
        else:
            send_task_to_worker(id, "FINISHED")
```

### Tandem Core Steps
The local extraction on each block follows the Tandem Algorithm structure [S1, S2]:
1.  Iterate $k$ from 1 to number of cross-sections - 1:
    *   `extract(k)`: Adds layer $k$ (vertices, edges, triangles from marching cubes between cross-sections $k-1$ and $k$) to current triangulation [S1].
    *   `delay(k)`: Adds all edges of layer $k$ to blocked queue $W$, ordered by reach value [S1].
    *   `activate(k)`: Moves edges from $W$ to $Q$ if their reach value is less than rank of advancing front $k$ [S1].
    *   `simplify(E0)`: Empties queue $Q$ by applying consecutive edge collapses [S1].
2.  After loop:
    *   `activate(∞)`: Processes remaining delayed edges [S1].
    *   `simplify(E0)`: Final simplification [S1].

### Merging and Dumping
When merging two semi-simplified isosurfaces, a simplification stage with relaxed edge constraints is applied at the common interface to remove seams [S1, S2]. The algorithm detects the termination of a surface component and dumps the finalized surface to disk along with a meta-data index (oriented bounding box, volume, etc.) [S1, S2]. This frees memory for further processing [S1].

### Parameters
*   $E_0$: Maximum shape error threshold (positive constant) [S1, S2].
*   $\alpha$: Isotropy parameter. Recommended value is 0.4 [S1, S2].

### Edge Cases and Pitfalls
*   **High Isotropy Parameter**: If $\alpha > 0.9$, the shape criterion is ignored, leading to collapsed points far from the original surface [S1, S2]. These are rejected by $E_0$, increasing anisotropy [S1, S2].
*   **Blocked Edges**: Edges near the advancing front can introduce artifacts if collapsed immediately [S1]. The time lag mechanism prevents this [S1].
*   **Memory Bottlenecks**: On noisy datasets, each extraction on advancing fronts generates 1,250,000 triangles, making queue updates and simplification too memory consuming for the sequential Tandem Algorithm [S2]. The Extended version mitigates this via dumping [S1, S2].

## Subtopics

### [Extended Tandem Algorithm with Dumping](4618-extended-tandem-algorithm-with-dumping.md)
The Extended Tandem Algorithm with Dumping is a parallel, bloc-wise extension of the Tandem algorithm designed to increase scalability for very large datasets by dumping extracted surface components to disk. It prevents memory exhaustion during queue updates and simplification steps, which are the primary bottlenecks in the standard Tandem algorithm for high-resolution data. Unlike its parent, it introduces a mechanism to persist finalized components to storage, allowing the extraction process to continue on sub-parts of the dataset without losing previously computed geometry. Choose it when processing geophysical datasets with numerous small, disconnected components that would otherwise exhaust memory.

### [Hierarchical Binary Partitioning](8559-hierarchical-binary-partitioning.md)
Hierarchical Binary Partitioning is a parallel isosurface extraction method that recursively subdivides a volumetric dataset into sub-blocks to enable independent surface extraction and simplified merging. It distinguishes itself from sibling methods by using a recursive binary tree structure based on the dataset's longest dimension, rather than a fixed regular grid, to balance workload and facilitate the aggregation of semi-simplified surfaces. Choose it when dynamic workload balancing across varying dataset densities is required.

## Operating characteristics
*   **Time Complexity**: The parallel algorithm significantly reduces extraction time compared to the sequential Tandem Algorithm [S2]. On a seismic dataset ($1626 \times 7028 \times 2000$, 40 GB), extraction takes 5 minutes with 56 processors, compared to more than three hours for the sequential algorithm [S2].
*   **Memory Complexity**: The method minimizes memory consumption by processing blocks independently and dumping completed components [S1, S2]. It avoids storing the full mesh before simplification, unlike brute-force approaches [S1, S2].
*   **Mesh Quality**: Parallel extraction generates a mesh with equivalent quality to the sequential approach [S2].
*   **Strengths**: Suitable for very large geophysics datasets with numerous small, disconnected components. Reduces memory footprint drastically [S1, S2].
*   **Limitations**: Requires a worker-manager architecture and network communication for merging [S2].

## Background
The Tandem Algorithm was introduced by Attali et al. in 2005 to reduce memory requirements by combining isosurface extraction and simplification in one pass [S1, S2]. The Extended Tandem Algorithm was developed to address the limited scalability of the original algorithm for very large datasets, particularly in geophysics [S1, S2]. It was supported by Total company and applied to datasets of size $7000 \times 1600 \times 2000$ [S1, S2].

## Sources
[S1] Isosurface extraction and interpretation on very large datasets in geophysics, https://inria.hal.science/inria-00277070v1, fetched 2026-10-26
[S2] Parallel extraction and simplification of large isosurfaces using an extended tandem algorithm, https://doi.org/10.1016/j.cad.2009.04.016, fetched 2026-10-26
