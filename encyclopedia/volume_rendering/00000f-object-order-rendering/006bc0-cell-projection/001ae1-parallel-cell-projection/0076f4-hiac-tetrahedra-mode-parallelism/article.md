# HIAC Tetrahedra Mode Parallelism

Also called: tetrahedra mode, tetrahedron only mode

## Overview
HIAC Tetrahedra Mode Parallelism is a parallel volume rendering method for meshes composed of tetrahedra, using Pthreads for shared-memory processing on SGI systems [S1]. It sorts cells by visibility, projects them onto the view plane, decomposes the projections into triangles, and renders via OpenGL [S1].

## How it works
**Inputs and Outputs:**
*   Input: A global array of tetrahedral cells, each with vertex positions, colors, and texture coordinates [S1].
*   Output: A rendered image via OpenGL calls [S1].

**Data Structures:**
1.  **sort_projection buffers:** Two integer arrays used to transfer cell indices from the sort thread to projection threads [S1]. Access is restricted by semaphores [S1].
2.  **projection_render arrays:** Two arrays storing projection and rendering data [S1]. Access is restricted by semaphores [S1]. Each entry contains the Shirley-Tuchman case identifier, vertex positions, color information, texture information, and triangle decomposition data [S1].

**Steps:**
1.  **Sort:** A single sort thread sorts the global array of cells in visibility order [S1]. It stores the sorted indices into one of the `sort_projection` buffers [S1].
2.  **Buffer Swap & Wake:** Once the `sort_projection` buffer is full, the buffers are swapped [S1]. One of the projection threads, designated as the **Communicator**, wakes up the projection threads [S1].
3.  **Project:** Each projection thread pulls work from a non-overlapping section of the `sort_projection` buffer to gain locality of memory references [S1]. The thread projects the tetrahedra onto the view plane [S1]. The thread decomposes the projections into triangles [S1]. For each tetrahedron, the thread records the Shirley-Tuchman case and all vertex, color, and texture information needed for rendering [S1]. This information is stored in one of the two `projection_render` arrays [S1].
4.  **Render:** While projection threads fill one `projection_render` array, a render thread uses the information stored in the other array to issue OpenGL calls [S1].

**Parameters:**
*   Optimal number of projection threads: 5 or 6 [S1].

**Pitfalls:**
*   Performance is limited by NUMA memory bandwidth when sending color and vertex information from projection threads to the rendering thread [S1]. This causes speedup curves to flatten out for fewer processors compared to zoo mode [S1].

**Pseudocode:**
> **Unverified code.** The code below did not pass a test run against a reference implementation, or no test fits it, so it may contain errors.

```python
import threading

# Global buffers and synchronization primitives
sort_buffers = [[], []]          # Two integer arrays for cell indices
render_buffers = [[], []]        # Two arrays for projection data
sort_lock = threading.Lock()
render_lock = threading.Lock()
sort_cond = threading.Condition(sort_lock)
render_cond = threading.Condition(render_lock)
current_sort_idx = 0
current_render_idx = 0
sort_full = False
render_ready = False
MAX_BUFFER_SIZE = 10000          # [G] Implementation-dependent threshold
WORK_CHUNK = 100                 # [G] Non-overlapping section size for locality

def sort_thread():
    global current_sort_idx, sort_full
    # [G] Standard visibility sort of the global cell array
    sorted_cells = sort_cells_by_visibility()
    buf = current_sort_idx
    for cell in sorted_cells:
        sort_buffers[buf].append(cell.index)
        if len(sort_buffers[buf]) >= MAX_BUFFER_SIZE:
            break
    if len(sort_buffers[buf]) >= MAX_BUFFER_SIZE:
        with sort_cond:
            sort_full = True
            sort_cond.notify_all()

def communicator_thread():
    while True:
        with sort_cond:
            sort_cond.wait_for(lambda: sort_full)
            sort_full = False
            current_sort_idx = 1 - current_sort_idx
        # Wake projection threads
        with sort_cond:
            sort_cond.notify_all()

def projection_thread(thread_id):
    while True:
        with sort_cond:
            sort_cond.wait_for(lambda: not sort_full)
            # Non-overlapping section for locality [G]
            start = thread_id * WORK_CHUNK
            end = start + WORK_CHUNK
        active_buf = 1 - current_sort_idx
        for i in range(start, min(end, len(sort_buffers[active_buf]))):
            cell_idx = sort_buffers[active_buf][i]
            tet = get_tetrahedron(cell_idx) # [G]
            case = compute_shirley_tuchman_case(tet) # [G]
            triangles = decompose_to_triangles(tet) # [G]
            data = {'case': case, 'verts': tet.vertices, 'colors': tet.colors, 'textures': tet.textures, 'tris': triangles}
            with render_lock:
                render_buffers[current_render_idx].append(data)

def render_thread():
    global current_render_idx, render_ready
    while True:
        with render_cond:
            render_cond.wait_for(lambda: render_ready)
            render_ready = False
            render_buf = 1 - current_render_idx
        for data in render_buffers[render_buf]:
            issue_opengl_calls(data) # [G]
        with render_lock:
            current_render_idx = 1 - current_render_idx
            render_ready = True
            render_cond.notify_all()
```

## Subtopics

### [HIAC Zoo-Mesh Mode Parallelism](23615-hiac-zoo-mesh-mode-parallelism.md)
HIAC Zoo-Mesh Mode Parallelism is a parallel volume rendering method for meshes composed of arbitrary polyhedra ("zoo elements") that uses work quanta for load balancing between sort, projection, and render threads. It differs from its parent, [HIAC Tetrahedra Mode Parallelism](23614-hiac-tetrahedra-mode-parallelism.md), by supporting general cell geometry rather than requiring tetrahedral decomposition, thereby reducing the total triangle count at the cost of increased per-cell projection complexity.

## Operating characteristics
*   **Time Complexity:** Not given in the sources [S1].
*   **Memory Complexity:** Not given in the sources [S1].
*   **Measured Performance:** On a dataset with 299,000 hexahedral cells (308,190 after subdivision), using method M0 and classification, 1 projection thread took 81.6 seconds, while 18 threads took 7.6 seconds [S1].
*   **Scaling:** Optimal number of projection threads is 5 or 6, resulting in run-time roughly half that of a single thread [S1].
*   **Strengths:** Locality of memory references is gained by assigning non-overlapping sections of the sort buffer to each projection thread [S1].
*   **Limitations:** Performance is limited by NUMA memory bandwidth when sending color and vertex information from projection threads to the rendering thread, causing speedup curves to flatten out for fewer processors compared to zoo mode [S1].

## Background
The method was developed for use on SGI systems using Pthreads for shared-memory processing [S1]. It is part of the HIAC (High Accuracy Hardware-Assisted) volume renderer family [S1]. The method relies on the Shirley-Tuchman case classification for tetrahedra projection [S1].

## Sources
[S1] Parallelizing a High Accuracy Hardware-Assisted Volume Renderer for Meshes with Arbitrary Polyhedra, https://digital.library.unt.edu/ark:/67531/metadc1406332/?q=texture slicing volume rendering, fetched 2026-10-28
