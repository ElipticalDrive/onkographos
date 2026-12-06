# Load Imbalance Metric
Also called: Load Imbalance Proportion, Rendering Time Imbalance Ratio

## Overview
The Load Imbalance Metric quantifies the performance degradation caused by uneven workload distribution across processors in parallel volume ray-casting. It calculates the proportion of total rendering time lost due to synchronization waits, where faster processors idle while waiting for the slowest processor to complete its assigned subvolume. Unlike [Refined Load Metric](18009-refined-load-metric.md), which may account for specific computational weights or communication costs, this metric focuses strictly on the temporal impact of execution time disparities among processing nodes.

## How it works
The method computes a scalar value representing the fraction of time wasted due to load imbalance.

**Inputs and Outputs:**
- **Input:** $T = \{t_1, t_2, \dots, t_p\}$, the set of rendering times for each of the $p$ processors.
- **Output:** $l$, a dimensionless scalar in the range $[0, 1)$, where 0 indicates perfect balance and values closer to 1 indicate severe imbalance.

**Data Structures:**
No complex data structures are required. The input is a simple list or array of floating-point numbers representing execution times.

**Steps:**
1. Determine the maximum rendering time among all processors:
   $$t_{max} = \max(T)$$
2. Calculate the average rendering time across all processors:
   $$t_{avg} = \frac{1}{p} \sum_{i=1}^{p} t_i$$
3. Compute the load imbalance metric $l$ using the formula:
   $$l = \frac{t_{max} - t_{avg}}{t_{max}} = 1 - \frac{t_{avg}}{t_{max}}$$

**Parameters:**
- $p$: The number of processors in the distributed system.
- $t_i$: The total time taken by processor $i$ to render its assigned portion of the volume data, including ray casting and any necessary synchronization overhead.

**Pitfalls and Edge Cases:**
- **Zero Division:** If $t_{max} = 0$ (all processors finish instantly or no work is done), the metric is undefined. In practice, this implies no rendering occurred.
- **Aggregate Nature:** As noted in the sources, this formulation does not reveal the actual distribution of the imbalanced load. It only provides the aggregate degradation. For example, a scenario where one processor is significantly slower than the rest yields the same metric as a scenario where many processors are slightly slower, provided the $t_{max}$ and $t_{avg}$ remain constant.
- **Synchronization Overhead:** The metric assumes that the total wall-clock time is determined by $t_{max}$. If communication or synchronization overhead dominates the rendering time, the metric may underestimate the true efficiency loss caused by computational imbalance.

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def calculate_load_imbalance(rendering_times):
    """
    Calculate the load imbalance metric for parallel volume rendering.
    
    Args:
        rendering_times (list of float): Execution times for each processor.
        
    Returns:
        float: The load imbalance metric l.
    """
    if not rendering_times:
        return 0.0
        
    t_max = max(rendering_times)
    
    # Avoid division by zero if no work was done
    if t_max == 0:
        return 0.0
        
    t_avg = sum(rendering_times) / len(rendering_times)
    
    l = 1.0 - (t_avg / t_max)
    
    return l
```

## Subtopics

### [Distributed Partitioning Metrics](19586-distributed-partitioning-metrics.md)
Distributed Partitioning Metrics quantify the efficiency of a spatial decomposition in parallel volume rendering by evaluating communication overhead and workload balance.

## Operating characteristics
- **Time Complexity:** $O(p)$, where $p$ is the number of processors, to find the maximum and sum the times.
- **Memory Complexity:** $O(p)$ to store the rendering times.
- **Measured Performance:** In tests with 32 processors rendering flow data at 480x480 resolution, load imbalance degraded overall performance by at least 20% [S1, unofficial]. When focusing on specific views, the difference between maximum and minimum time increased from 40% to 66%, resulting in approximately 33% of time devoted to ray casting being lost to imbalance [S1, unofficial].
- **Strengths:** Simple to compute; provides a single number for overall efficiency loss.
- **Limitations:** Does not identify which processors are slow or why; insensitive to the distribution shape of the times.

## Background
The metric was introduced in the context of parallel volume ray-casting for unstructured-grid data on distributed-memory architectures. It was used to analyze timing results and quantify the impact of factors such as subvolume size, data distribution, and view-dependent complexity on performance [S1, unofficial][S2, unofficial].

## Sources
[S1] DTIC ADA301855: Parallel Volume Ray-Casting for Unstructured-Grid Data on Distributed-Memory Architectures., https://archive.org/details/DTIC_ADA301855, fetched 2026-10-26 (unofficial)
[S2] NASA Technical Reports Server (NTRS) 19960003512: Parallel volume ray-casting for unstructured-grid data on distributed-memory architectures, https://archive.org/details/NASA_NTRS_Archive_19960003512, fetched 2026-10-26 (unofficial)
