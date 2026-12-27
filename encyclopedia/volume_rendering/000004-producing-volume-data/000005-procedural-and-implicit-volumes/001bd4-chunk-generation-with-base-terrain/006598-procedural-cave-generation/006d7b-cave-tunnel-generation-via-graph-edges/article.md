# Cave Tunnel Generation via Graph Edges

Also called: Graph-based Cave Tunnel Generation

## Overview
This method generates cave tunnel networks by instantiating pre-defined tunnel prefabs along the edges of a graph structure [S1, unofficial]. It differs from the parent [Procedural Cave Generation](2579-procedural-cave-generation.md) by using a constructive, graph-driven approach rather than a subtractive, particle-tracing method [G].

## How it works
**Inputs:** `cavePrefabManager` (manages prefabs), `worldSize` (world dimensions), `heightMap` (surface elevation data), `seed` (random seed), `caveGraph` (graph of cave locations and connections) [S1, unofficial].
**Outputs:** `cavemap` (global block storage), `localMinimas` (set of terrain coordinates) [S1, unofficial].
**Data Structures:** `CaveTunnel` instance containing `edge` and `localMinimas` [S1, unofficial]. `Graph` containing an `Edges` list [S1, unofficial].
**Parameters:** `parallelism_degree` is fixed at 6 [S1, unofficial]. `seed` is derived as `worldBuilder.Seed + worldSize` [S1, unofficial].
**Steps:**
1. Construct `caveGraph` from `cavePrefabManager.Prefabs` and `worldSize` [S1, unofficial].
2. Split `caveGraph.Edges` into 6 sub-lists using `CaveUtils.SplitList` [S1, unofficial].
3. Iterate over each sub-list using parallel tasks or `Parallel.ForEach` [S1, unofficial].
4. For each `edge`, create a `CaveTunnel` instance: `CaveTunnel(edge, cavePrefabManager, heightMap, worldSize, seed)` [S1, unofficial].
5. Add the generated tunnel to the global `cavemap` via `cavemap.AddTunnel(tunnel)` [S1, unofficial].
6. Within a lock block, update the global set of local minima by unioning with the tunnel's minima: `lock (lockObject) { localMinimas.UnionWith(tunnel.LocalMinimas); }` [S1, unofficial].
**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading
from concurrent.futures import ThreadPoolExecutor

def split_list(lst, n):
    """Split list into n sub-lists sequentially."""
    k, m = divmod(len(lst), n)
    return [lst[i*k+min(i,m):(i+1)*k+min(i+1,m)] for i in range(n)]

def generate_cave_tunnels(cave_prefab_manager, world_size, height_map, seed):
    # Step 1: Construct graph
    cave_graph = Graph(cave_prefab_manager.prefabs, world_size)

    # Step 2: Split edges for parallelism
    parallelism_degree = 6
    sub_lists = split_list(cave_graph.edges, parallelism_degree)

    # Global state
    cavemap = CaveMap()
    local_minimas = set()
    lock_object = threading.Lock()

    # Step 3-6: Parallel processing
    def process_sub_list(edges):
        for edge in edges:
            # Step 4: Instantiate tunnel
            tunnel = CaveTunnel(
                edge=edge,
                prefab_manager=cave_prefab_manager,
                height_map=height_map,
                world_size=world_size,
                seed=seed
            )

            # Step 5: Add to global map
            cavemap.add_tunnel(tunnel)

            # Step 6: Update local minima with synchronization
            with lock_object:
                local_minimas.update(tunnel.local_minimas)

    # Execute parallel tasks
    with ThreadPoolExecutor(max_workers=parallelism_degree) as executor:
        executor.map(process_sub_list, sub_lists)

    return cavemap, local_minimas
```
**Edge Cases and Pitfalls:**
- **Concurrency**: Access to `localMinimas` requires synchronization via a lock block around the union operation [S1, unofficial].
- **Height Map Access**: Tunnel generation depends on `heightMap` [S1, unofficial].

## Subtopics

### Natural Entrance Generation
A method to generate natural cave entrances connecting the cave network to the surface, based on specific prefabs marked as natural entrances [S1, unofficial]. It iterates over prefabs where `prefab.isNaturalEntrance` is true [S1, unofficial]. For each such prefab, it calculates the center position as `prefab.position + Vector3i.one` [S1, unofficial]. It then creates entrance tunnel blocks using the height map via `CaveTunnel.CreateNaturalEntrance(center, heightMap)` [S1, unofficial]. These blocks are added to the cave map, and a rope is set at the center position using `cavemap.SetRope(center)` [S1, unofficial].

### Cave Room Generation
A method to generate static cave rooms defined by prefabs, executed in a separate task before or during tunnel generation [S1, unofficial]. It iterates over `cavePrefabManager.CaveRooms` [S1, unofficial]. For each room, it retrieves its blocks and adds them to the cave map with a flag indicating it is a room (`roomBlock.isRoom = true`) [S1, unofficial]. The number of cave rooms spawned is fixed at 1000, controlled by `cavePrefabManager.SpawnCaveRooms(1000, random, heightMap)` [S1, unofficial].

## Operating characteristics
- **Time Complexity**: Not given in the sources [S1, unofficial].
- **Memory Complexity**: Not given in the sources [S1, unofficial].
- **Performance Scaling**: Not given in the sources [S1, unofficial].
- **Strengths and Limitations**: Not given in the sources [S1, unofficial].
- **When to use**: Not given in the sources [S1, unofficial].

## Background
This method originates from the `7D2D-Procedural-Caves` repository [S1, unofficial]. It implements a graph-driven approach to procedural cave generation [G].

## Sources
[S1] tmenant/7D2D-Procedural-Caves, https://github.com/tmenant/7D2D-Procedural-Caves, fetched 2026-10-27 (unofficial)
