# Kernighan-Lin Heuristic

Also called: KL algorithm, KL heuristic

## Overview
The Kernighan-Lin (KL) heuristic is an iterative improvement bisection method for hypergraphs that minimizes cut cost by greedily swapping vertices between two partitions [S1, unofficial]. It distinguishes itself from simpler greedy approaches by allowing negative-gain swaps within a pass to escape local optima, a feature later refined in the Fiduccia-Mattheyses (FM) heuristic [S1, unofficial].

## How it works
**Inputs and Outputs:**
*   **Input:** A hypergraph $H=(V, E)$ with unweighted vertices, initially partitioned into two sets $P_1$ and $P_2$ [S1, unofficial].
*   **Output:** A refined bisection of $V$ into $P_1'$ and $P_2'$ with minimized cut cost [S1, unofficial].

**Data Structures:**
*   **Vertex State:** Each vertex $v \in V$ maintains a `locked` boolean flag, initialized to `false` [S1, unofficial].
*   **Gain Calculation:** The gain of swapping vertex $u \in P_1$ and $v \in P_2$ is the decrease in the total cut size resulting from the swap [S1, unofficial].

**Algorithm Steps:**
1.  **Initialization:** Set all vertices in $V$ as unlocked (`locked[v] = false`) [S1, unofficial].
2.  **Pass Loop:** Repeat the following until a pass fails to improve the solution [S1, unofficial]:
    a.  **Pass Initialization:** Record the initial bisection cost as `initial_cost` [S1, unofficial].
    b.  **Swap Selection:** Iterate until all vertices are locked [S1, unofficial]:
        i.  Identify all pairs $(u, v)$ such that $u \in P_1$, $v \in P_2$, and both are unlocked [S1, unofficial].
        ii. Calculate the gain $g(u, v)$ for each pair [S1, unofficial].
        iii. Select the pair $(u^*, v^*)$ with the maximum gain [S1, unofficial].
        iv. Perform the swap: move $u^*$ to $P_2$ and $v^*$ to $P_1$ [S1, unofficial].
        v.  Lock both vertices: `locked[u*] = true`, `locked[v*] = true` [S1, unofficial].
        vi. Update the cumulative gain and record the current bisection cost [S1, unofficial].
    c.  **Pass Termination:** When all vertices are locked, end the pass and return the bisection with the lowest recorded cost as the solution for that pass [S1, unofficial].
3.  **Global Update:** Use the returned bisection as the initial solution for the next pass [S1, unofficial].
4.  **Termination:** Terminate the whole algorithm when a pass fails to find a better solution than its initial solution [S1, unofficial].

**Parameters:**
*   **Tie-breaking:** Not specified in the primary source [S1, unofficial]. Implementation detail [G].
*   **Termination:** When a pass yields no improvement over its starting state [S1, unofficial].

**Edge Cases and Pitfalls:**
*   **Vertex Weights:** The standard KL heuristic assumes vertices have no weights [S1, unofficial]. If weights are present, the bisection balance constraint is difficult to maintain strictly [S1, unofficial].
*   **Local Optima:** While negative gains help, the algorithm can still converge to suboptimal solutions if the landscape is complex [S1, unofficial].
*   **Complexity:** The naive implementation is $O(n^2 \log n)$ or $O(n^2)$ depending on data structure efficiency, where $n$ is the number of vertices [S1, unofficial].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def kernighan_lin(vertices, partitions, get_cut_cost, get_swap_gain):
    # vertices: list of vertex IDs
    # partitions: dict mapping vertex ID to 'P1' or 'P2'
    # get_cut_cost(partitions): returns integer cut size
    # get_swap_gain(u, v, partitions): returns integer gain (decrease in cut cost)
    while True:
        initial_cost = get_cut_cost(partitions)
        locked = {v: False for v in vertices}
        unlocked_p1 = [v for v in vertices if partitions[v] == 'P1']
        unlocked_p2 = [v for v in vertices if partitions[v] == 'P2']
        min_cost = initial_cost
        best_partitions = partitions.copy()
        current_partitions = partitions.copy()
        cumulative_gain = 0
        for _ in range(len(vertices)):
            best_gain = -float('inf')
            best_u, best_v = None, None
            for u in unlocked_p1:
                for v in unlocked_p2:
                    g = get_swap_gain(u, v, current_partitions)
                    if g > best_gain:
                        best_gain = g
                        best_u, best_v = u, v
            if best_u is None:
                break
            current_partitions[best_u] = 'P2'
            current_partitions[best_v] = 'P1'
            locked[best_u] = True
            locked[best_v] = True
            unlocked_p1.remove(best_u)
            unlocked_p2.remove(best_v)
            cumulative_gain += best_gain
            current_cost = initial_cost - cumulative_gain
            if current_cost < min_cost:
                min_cost = current_cost
                best_partitions = current_partitions.copy()
        if min_cost >= initial_cost:
            break
        partitions = best_partitions
    return partitions
```

## Subtopics

### Fiduccia-Mattheyses (FM) Heuristic
An iterative improvement bisection heuristic for weighted hypergraphs that moves vertices directly to the other part instead of swapping, achieving linear complexity relative to the number of pins [S1, unofficial]. It differs from KL by allowing vertex weights and using a move-based (rather than swap-based) neighbor search, which permits deviation from exact bisection by the weight of the heaviest vertex as a precaution [S1, unofficial]. The gain of moving vertex $v$ from part $P_i$ is defined as $\gamma(v) = |Nets(P_i)| - |Nets(P_i - \{v\})|$ [S1, unofficial]. Complexity is $O(p)$, where $p$ is the number of pins [S1, unofficial].

## Operating characteristics
*   **Time Complexity:** $O(n^2 \log n)$, where $n$ is the number of vertices [S1, unofficial].
*   **Memory Complexity:** Not given in the sources.
*   **Strengths:** Effective at escaping local optima through negative-gain swaps; simple to implement for unweighted hypergraphs [S1, unofficial].
*   **Limitations:** Limited to unweighted vertices; quadratic complexity can be prohibitive for large graphs compared to FM's linear complexity; may get stuck in local optima if the landscape is rugged [S1, unofficial].
*   **When to use:** Small to medium-sized unweighted hypergraphs where high-quality bisections are needed and $O(n^2)$ is acceptable [S1, unofficial].
*   **When not to use:** Large-scale weighted hypergraphs (use FM or Multilevel methods); real-time applications requiring linear time [S1, unofficial].

## Background
The KL heuristic was originally proposed by Kernighan and Lin for graphs [S1, unofficial]. It was later extended to hypergraphs by Schweikert and Kernigman [S1, unofficial]. It is one of the earliest bisection heuristics and serves as a foundational method for more advanced techniques like the FM heuristic and multilevel partitioning [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
