# Fast mesh hand-off: numpy arrays into a Blender mesh in bulk.
#
# `Mesh.from_pydata` wants Python lists of tuples, and building those
# from a large surface costs far more than computing the surface: a
# 4.8-million-face TPMS block extracted in 0.6 s and then spent about
# 20 s being converted face by face.  The same data goes in through
# `foreach_set` as flat arrays in well under a second.
#
# A bmesh `recalc_face_normals` pass is NOT made redundant by coherent
# input: it also turns each connected piece to face its own "outside",
# which for 13 of the 23 TPMS presets reverses the generated winding.
# Callers that relied on it keep it.
#
# The array half is plain numpy and self-tests headlessly; the Blender
# half is one function.

import numpy as np

try:
    import bpy  # noqa: F401
    _IN_BLENDER = True
except ImportError:
    _IN_BLENDER = False


def face_arrays(faces):
    """(loops, loop_start) as int32 arrays for any face list.

    `faces` may be an (n, k) integer array (all faces the same width,
    the fast path) or a sequence of index sequences of mixed width.
    """
    if isinstance(faces, np.ndarray) and faces.ndim == 2:
        n, k = faces.shape
        loops = np.ascontiguousarray(faces, dtype=np.int32).ravel()
        start = np.arange(0, n * k, k, dtype=np.int32)
        return loops, start
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64,
                        count=len(faces))
    if len(sizes) and (sizes == sizes[0]).all():
        return face_arrays(np.asarray(faces, dtype=np.int64)
                           .reshape(len(sizes), int(sizes[0])))
    loops = np.fromiter((int(i) for f in faces for i in f), dtype=np.int32,
                        count=int(sizes.sum()))
    start = np.zeros(len(sizes), dtype=np.int32)
    if len(sizes) > 1:
        start[1:] = np.cumsum(sizes[:-1])
    return loops, start


if _IN_BLENDER:

    def new_mesh(name, verts, faces, loops=None, start=None):
        """A Blender mesh from vertex and face arrays, filled in bulk.

        Equivalent to `from_pydata(verts, [], faces)` followed by an
        edge rebuild, without the per-element Python objects.  Pass
        precomputed `loops` / `start` (from face_arrays) to skip that
        step when the caller already has them.
        """
        V = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1, 3)
        if loops is None:
            loops, start = face_arrays(faces)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set('co', V.ravel())
        me.loops.add(len(loops))
        me.loops.foreach_set('vertex_index',
                             np.asarray(loops, dtype=np.int32))
        me.polygons.add(len(start))
        me.polygons.foreach_set('loop_start',
                                np.asarray(start, dtype=np.int32))
        me.update(calc_edges=True)
        return me

    def mesh_arrays(me):
        """(verts (n, 3) float, faces) read back off a mesh in bulk.
        Faces come back as an (n, k) array when every face has k
        corners, else as a list of arrays."""
        V = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get('co', V)
        loops = np.empty(len(me.loops), dtype=np.int32)
        me.loops.foreach_get('vertex_index', loops)
        tot = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get('loop_total', tot)
        V = V.reshape(-1, 3).astype(float)
        if len(tot) and (tot == tot[0]).all():
            return V, loops.reshape(-1, int(tot[0])).astype(np.int64)
        st = np.empty(len(me.polygons), dtype=np.int32)
        me.polygons.foreach_get('loop_start', st)
        return V, np.split(loops.astype(np.int64), st[1:])


def _selftest():
    # uniform: a quad strip of two faces
    Q = np.array([[0, 1, 4, 3], [1, 2, 5, 4]])
    loops, start = face_arrays(Q)
    assert loops.tolist() == [0, 1, 4, 3, 1, 2, 5, 4], loops
    assert start.tolist() == [0, 4], start
    assert face_arrays([list(f) for f in Q])[0].tolist() == loops.tolist()
    # mixed widths
    mixed = [[0, 1, 2], [0, 2, 3, 4], [4, 3, 5]]
    loops, start = face_arrays(mixed)
    assert loops.tolist() == [0, 1, 2, 0, 2, 3, 4, 4, 3, 5], loops
    assert start.tolist() == [0, 3, 7], start
    print("fast_mesh: face arrays, uniform and mixed widths OK")
    print("RESULT: OK")
