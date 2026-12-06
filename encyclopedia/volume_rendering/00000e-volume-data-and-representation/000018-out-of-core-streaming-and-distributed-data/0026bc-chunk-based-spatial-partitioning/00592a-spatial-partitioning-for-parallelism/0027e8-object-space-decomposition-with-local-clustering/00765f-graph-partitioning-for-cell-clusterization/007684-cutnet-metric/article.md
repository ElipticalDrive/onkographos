# Cutnet Metric
Also called: Cutnet

## Overview
The Cutnet metric is a partitioning objective function [S1, unofficial]. It defines the cost of a partition as the sum of the weights of all external nets [S1, unofficial]. It is contrasted with the Connectivity Metric, which accounts for the number of partitions a net spans [S1, unofficial].

## How it works
**Inputs and Outputs**
*   **Input**: A hypergraph $H=(V, E)$ with vertices $V$ (cells/tasks) and nets $E$ [G]. Each net $n_i$ has an associated weight $c_i$ [S1, unofficial]. A partitioning assignment maps vertices to partitions [G].
*   **Output**: A scalar cost value $X(N)$ [S1, unofficial].

**Data Structures**
*   **Net List**: A collection of nets $N_C(V)$, where each net $n_i$ contains:
    *   $c_i$: The weight of the net [S1, unofficial].
    *   Connectivity: The set of vertices connected by the net [G].

**Numbered Steps**
1.  Identify all nets $n_i$ in the hypergraph [G].
2.  For each net, determine if it is an external net (i.e., its connected vertices are distributed across multiple partitions) [S1, unofficial].
3.  If a net is external, add its weight $c_i$ to the total cost [S1, unofficial].
4.  Sum these weights to produce the final cost $X(N)$ [S1, unofficial].

**Formulas**
The cost $X(N)$ is calculated as:
$$ X(N) = \sum_{n_i \in N_C(V)} c_i $$
Where:
*   $N_C(V)$ is the set of external nets (nets that connect vertices in more than one partition) [S1, unofficial].
*   $c_i$ is the weight of net $n_i$ [S1, unofficial].

**Parameters**
*   $c_i$: Net weights. Not given in the sources. [S1, unofficial]

**Edge Cases and Pitfalls**
*   **Empty Nets**: Nets with no vertices or zero weight contribute 0 to the cost [S1, unofficial].
*   **Internal Nets**: Nets entirely contained within a single partition have a cost contribution of 0 [S1, unofficial].

**Pseudocode**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_cutnet_cost(partition_assignment, nets):
    """
    Calculate the Cutnet metric cost for a given partitioning.
    
    Args:
        partition_assignment: A dictionary mapping vertex_id -> partition_id.
        nets: A list of net objects. Each net object has:
              - weight: float (c_i)
              - vertices: list of vertex_ids connected by this net
    
    Returns:
        float: The total cutnet cost.
    """
    total_cost = 0.0
    
    for net in nets:
        partitions_involved = {partition_assignment[v] for v in net.vertices}
        
        if len(partitions_involved) > 1:
            total_cost += net.weight
            
    return total_cost
```

## Subtopics

### Connectivity Metric
A partitioning objective function where each net contributes $c_i \cdot (A_i - 1)$ to the cost, with $A_i$ being the connectivity of the net (the number of partitions the net spans) [S1, unofficial]. It penalizes nets that span many partitions more heavily than the Cutnet metric, which treats all external nets equally regardless of how many partitions they span [S1, unofficial].

## Operating characteristics
*   **Complexity**: Linear with respect to the number of external nets [G].
*   **Strengths**: Not given in the sources.
*   **Limitations**: Not given in the sources.
*   **When to use**: Not given in the sources.

## Background
The metric is discussed in the context of hypergraph partitioning for parallel volume rendering [S1, unofficial]. Partitioning methods are classified into move-based approaches, geometric representations, combinatorial formulations, and clustering approaches, with move-based approaches noted for speed and solution quality [S1, unofficial].

## Sources
[S1] A hypergraph-partitioning based remapping model for image-space parallel volume rendering, http://hdl.handle.net/11693/18191, fetched 2026-10-26 (unofficial)
