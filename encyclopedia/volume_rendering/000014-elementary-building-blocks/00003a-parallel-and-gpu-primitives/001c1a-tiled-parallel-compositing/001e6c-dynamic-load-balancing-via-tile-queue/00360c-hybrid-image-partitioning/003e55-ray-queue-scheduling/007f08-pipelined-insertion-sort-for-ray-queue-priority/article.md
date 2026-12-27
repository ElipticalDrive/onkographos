# Pipelined Insertion Sort for Ray Queue Priority

Also called: Hardware Pipelined Insertion Sort, GI-Cube Ray Queue Sort

## Overview
This method is a hardware sorting mechanism used to determine the active ray queue among multiple queues based on scalar importance values [S1]. It allows simultaneous writes to separate eDRAM queues while supplying one ray per cycle to the pipeline [S1]. It sets itself apart from software-based priority heaps by utilizing a novel pipelined insertion sort architecture that is less complex to design for hardware implementation [S1].

## How it works
**Inputs and Outputs:**
*   **Input:** A set of $N$ ray queues, each associated with a scalar importance value [S1]. The importance value is updated incrementally by adding incoming ray importance and subtracting outgoing ray importance [S1].
*   **Output:** The index of the active ray queue (the one with the highest importance) [S1].

**Data Structures:**
The hardware consists of a rank list of depth $N$ [S1]. Each rank $i$ (where $0$ is the top rank) contains two buffers:
1.  `selected`: Holds the candidate for the current rank.
2.  `comparison`: Holds the value being compared against the `selected` buffer of the same rank.

**Algorithm Steps:**
1.  **Initialization:** The importance of the currently active queue is set to infinity ($\infty$) to ensure it remains at the top rank until emptied [S1]. All other queues have finite importance values [S1].
2.  **Update:** When a ray enters or leaves a queue, the importance value of that specific queue is updated [S1].
3.  **Insertion:** The modified importance value is inserted at the top of the rank list (Rank 0) [S1].
4.  **Deduplication:** When a modified queue appears at the top rank, it immediately wipes out its old location in the ranks to ensure only one copy appears in the list [S1].
5.  **Filtering (Per Cycle):** Items from above are always first placed in the `comparison` buffer [S1]. At each cycle, the `selected` and `comparison` buffers within each rank are compared [S1]. The larger value remains in the `selected` buffer of the current rank [S1]. The smaller value moves to the `comparison` buffer of the next lower rank [S1].
6.  **Active Queue Handling:** The active queue is always processed until it is emptied [S1]. Its importance is fixed at infinity to maintain top rank position [S1].
7.  **Queue Emptying:** When the active queue empties (importance becomes 0), all lower ranks are simultaneously moved up one rank [S1]. The queue number of the active queue controls a multiplexer which selects the active queue output [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
def pipelined_insertion_sort_cycle(ranks, new_importance, new_queue_id):
    """
    Simulates one hardware cycle of the pipelined insertion sort.
    ranks: list of N dicts, each {'sel': float, 'sel_qid': int, 'comp': float, 'comp_qid': int}
    new_importance: scalar importance of the incoming ray queue
    new_queue_id: identifier of the incoming ray queue
    Returns: list of updated ranks
    """
    n = len(ranks)

    # Step 1: Deduplication [G]
    # Wipe old location of the modified queue to ensure only one copy exists [S1]
    for i in range(n):
        if ranks[i]['sel_qid'] == new_queue_id or ranks[i]['comp_qid'] == new_queue_id:
            ranks[i]['sel'] = -float('inf')
            ranks[i]['sel_qid'] = -1
            ranks[i]['comp'] = -float('inf')
            ranks[i]['comp_qid'] = -1

    # Step 2: Insert modified importance at top [S1]
    # Items from above are always first placed in the comparison buffer [S1]
    ranks[0]['comp'] = new_importance
    ranks[0]['comp_qid'] = new_queue_id

    # Step 3: Filtering per cycle [S1]
    # Hardware performs this comparison simultaneously across all ranks per cycle
    for i in range(n - 1):
        sel_val = ranks[i]['sel']
        comp_val = ranks[i]['comp']

        if sel_val > comp_val:
            # Larger stays in selected, smaller moves to next comparison buffer
            ranks[i+1]['comp'] = comp_val
            ranks[i+1]['comp_qid'] = ranks[i]['comp_qid']
        else:
            # Larger moves to selected, smaller moves to next comparison buffer
            ranks[i+1]['comp'] = sel_val
            ranks[i+1]['comp_qid'] = ranks[i]['sel_qid']
            ranks[i]['sel'] = comp_val
            ranks[i]['sel_qid'] = ranks[i]['comp_qid']

    return ranks
```

**Parameters:**
*   **Number of Queues ($N$):** Not given in the sources.
*   **Importance Criteria:** Based on criteria from Section 2.1 of the source [S1]. Specific criteria are not detailed in the provided text.

**Edge Cases and Pitfalls:**
*   **Overflow:** General throughput can be hampered by overflow when there is too much work in the ray queue [S1].
*   **Deduplication:** It is critical to wipe out the old location of a modified queue when it appears at the top to ensure only one copy exists in the list [S1].
*   **Active Queue Persistence:** The active queue must remain at the top rank until it becomes zero. This is enforced by setting its importance to infinity [S1].

## Operating characteristics
*   **Time Complexity:** The sort operates in a pipelined manner, supplying one ray per cycle [S1].
*   **Memory Complexity:** Each rank requires two buffers (selected and comparison) [S1].
*   **Performance:** The design relies on parallel, distributed memory and high bandwidth memories (eDRAM) to handle the bottleneck of volume rendering data [S1].
*   **Strengths:** Less complex to design than a priority heap in hardware [S1]. Allows simultaneous writes to separate queues [S1].
*   **Limitations:** Resource consumption on the DSP (Digital Signal Processor) [S1]. Difficulty of sharing data for dynamic load balancing in distributed memory architectures [S1].

## Background
This method was introduced in the GI-Cube architecture for volumetric global illumination and rendering [S1]. It was designed to handle the dynamic load balancing of ray queues in a distributed volume rendering system [S1]. The authors chose this pipelined insertion sort over a priority heap due to hardware design complexity considerations [S1].

## Sources
[S1] PDF GI-Cube: An Architecture for Volumetric Global Illumination and Rendering, https://www3.cs.stonybrook.edu/~mueller/teaching/cse564/finalProjects/p119-dachille.pdf, fetched 2026-11-05
