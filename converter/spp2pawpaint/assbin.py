"""Reader for the Assimp binary dump Substance stores as paint/scene.assbin.

Substance writes a variant of Assimp's .assbin: a 512 byte header, then
chunks that start with a u64 size (counting the size field itself) instead
of a magic + u32 size, and every vertex array carries its own u32 count.
Faces are written as (u32 polygon-start flag, u32 index count, indices),
so the flag lets us rebuild the original quads/ngons from triangles.
"""

import struct
import numpy as np

HAS_POSITIONS = 0x1
HAS_NORMALS = 0x2
HAS_TANGENTS = 0x4
UV_BASE = 0x100
COLOR_BASE = 0x10000


class MeshPart:
    """One Assimp mesh (Substance keeps one per node / material pair)."""

    def __init__(self, name, material, positions, normals, uvs, tris, poly_start):
        self.name = name
        self.material = material      # index into Scene.material_names
        self.positions = positions    # (N, 3) float32
        self.normals = normals        # (N, 3) float32 or None
        self.uvs = uvs                # list of (N, 2) float32
        self.tris = tris              # (F, 3) uint32
        self.poly_start = poly_start  # (F,) bool: True where a new polygon begins


class Scene:
    def __init__(self):
        self.parts = []
        self.material_names = []      # what the converter calls them: the texture sets' names where known
        self.material_uids = []       # each material's texture set id ($mat.uid), or None
        self.mesh_material_names = [] # the names in the mesh itself
        self.renamed = []             # [(index, mesh name, texture set name)], see adopt_texture_set_names
        # Uniform scale Substance applied to normalise the mesh (stored vertex =
        # original * normalize_scale), from ALG_PTV_TOTAL_TRANSFORM. None if absent.
        self.normalize_scale = None


def _read_ptv_scale(b, start, end):
    """Find node metadata 'ALG_PTV_TOTAL_TRANSFORM' and return its uniform scale.

    Metadata layout (Substance assbin): u32 nKeys, nKeys x aiString, u32 nValues,
    then per value u32 type + payload (type 6 = 4x4 float matrix, row-major).
    """
    key = b"ALG_PTV_TOTAL_TRANSFORM"
    k = b.find(key, start, end)
    if k < 0:
        return None
    # walk back to the start of the key list: try a few preceding keys
    for probe in range(k - 4, max(start, k - 400), -1):
        try:
            nkeys = struct.unpack_from("<I", b, probe)[0]
            if not 1 <= nkeys <= 16:
                continue
            o = probe + 4
            keys = []
            for _ in range(nkeys):
                n = struct.unpack_from("<I", b, o)[0]
                if not 1 <= n <= 128:
                    raise ValueError
                keys.append(b[o + 4:o + 4 + n])
                o += 4 + n
            if key not in keys:
                continue
            nvals = struct.unpack_from("<I", b, o)[0]
            o += 4
            if nvals != nkeys:
                continue
            for kk in keys:
                t = struct.unpack_from("<I", b, o)[0]
                o += 4
                if t == 6:
                    m = np.frombuffer(b, np.float32, 16, o).reshape(4, 4)
                    o += 64
                    if kk == key:
                        s = float(np.linalg.norm(m[0, :3]))
                        return s if s > 0 else None
                else:
                    raise ValueError  # unknown payload size: give up
        except (ValueError, struct.error):
            continue
    return None


def _arr(b, o, comp):
    n = struct.unpack_from("<I", b, o)[0]
    o += 4
    a = np.frombuffer(b, np.float32, n * comp, o).reshape(-1, comp)
    return a, o + n * comp * 4


def _skip_node(b, o):
    size = struct.unpack_from("<Q", b, o)[0]
    return o + size


def _read_materials(b, o, end):
    """Material chunks hold aiMaterial properties; we want ?mat.name and $mat.uid.
    -> (names, uids), one entry per material; a uid is None when there is none.

    `$mat.uid` (8 bytes) is the id of the material's texture set
    (DataMaterial.sceneMaterialUID in the document). It comes after the name,
    among that material's other properties. The name is the mesh's own and stays
    what it was when a texture set is renamed in Substance; the uid still fits."""
    key, ukey = b"?mat.name", b"$mat.uid"
    found, pos = [], o
    while True:
        k = b.find(key, pos, end)
        if k < 0:
            break
        p = k + len(key)
        # after the key: u32 semantic, u32 index, u32 type, u32 data length, data
        try:
            sem, idx, ptype, dlen = struct.unpack_from("<4I", b, p)
            data = b[p + 16:p + 16 + dlen]
            sl = struct.unpack_from("<I", data, 0)[0]
            found.append((k, data[4:4 + sl].decode("utf-8", "replace")))
        except struct.error:
            found.append((k, ""))
        pos = p
    names, uids = [], []
    for n, (k, name) in enumerate(found):
        stop = found[n + 1][0] if n + 1 < len(found) else end
        uid = None
        u = b.find(ukey, k, stop)
        if u >= 0:
            p = u + len(ukey)
            try:
                sem, idx, ptype, dlen = struct.unpack_from("<4I", b, p)
                if dlen == 8:
                    uid = struct.unpack_from("<Q", b, p + 16)[0]
            except struct.error:
                pass
        names.append(name)
        uids.append(uid)
    return names, uids


def adopt_texture_set_names(scene, sets):
    """Give each of the model's materials the name of its texture set.

    `sets`: [(sceneMaterialUID, sceneMaterialName)] from the document. Substance
    ties a texture set to a material by id; the mesh keeps the material's first
    name, so after a texture set is renamed in Substance the two names differ.
    (Matched by name alone, such a set looked like it had no part of the model:
    its masks came out empty and it was skipped at import.)
    -> [(index, the mesh's own name, the texture set's name)] for the renamed ones.
    The mesh's own names stay in scene.mesh_material_names."""
    scene.mesh_material_names = list(scene.material_names)
    by_uid = {}
    for uid, name in sets:
        if uid is not None and name:
            by_uid.setdefault(uid, name)
    wanted = {}
    for i, uid in enumerate(scene.material_uids[:len(scene.material_names)]):
        new = by_uid.get(uid) if uid is not None else None
        if new and new != scene.material_names[i]:
            wanted[i] = new
    renamed = []
    for i, new in sorted(wanted.items()):
        # the names the other materials end up with: never the same name twice
        others = [wanted.get(j, n) for j, n in enumerate(scene.material_names) if j != i]
        if new in others:
            continue
        renamed.append((i, scene.material_names[i], new))
    for i, _, new in renamed:
        scene.material_names[i] = new
    return renamed


def parse(b):
    if not b.startswith(b"ASSIMP.binary-dump"):
        raise ValueError("not an Assimp binary dump")
    sc = Scene()
    o = 512
    scene_size = struct.unpack_from("<Q", b, o)[0]
    scene_end = o + scene_size
    o += 8
    o += 4  # scene flags
    node_end = _skip_node(b, o)  # node hierarchy
    sc.normalize_scale = _read_ptv_scale(b, o, node_end)
    o = node_end
    nmeshes = struct.unpack_from("<I", b, o)[0]
    o += 4
    for _ in range(nmeshes):
        size = struct.unpack_from("<Q", b, o)[0]
        end = o + size
        o += 8
        n = struct.unpack_from("<I", b, o)[0]
        name = b[o + 4:o + 4 + n].decode("utf-8", "replace")
        o += 4 + n
        prim, mat, flags = struct.unpack_from("<3I", b, o)
        o += 12
        pos, o = _arr(b, o, 3)
        nrm = None
        if flags & HAS_NORMALS:
            nrm, o = _arr(b, o, 3)
        if flags & HAS_TANGENTS:
            _, o = _arr(b, o, 3)
            _, o = _arr(b, o, 3)
        for k in range(8):
            if flags & (COLOR_BASE << k):
                _, o = _arr(b, o, 4)
        uvs = []
        for k in range(8):
            if flags & (UV_BASE << k):
                o += 4  # number of UV components
                uv, o = _arr(b, o, 3)
                uvs.append(np.ascontiguousarray(uv[:, :2]))
        nf = struct.unpack_from("<I", b, o)[0]
        o += 4
        faces = np.frombuffer(b, np.uint32, nf * 5, o).reshape(-1, 5)
        if nf and not np.all(faces[:, 1] == 3):
            raise ValueError("mesh %r has non-triangle faces" % name)
        sc.parts.append(MeshPart(name, mat, np.array(pos), None if nrm is None else np.array(nrm),
                                 uvs, np.ascontiguousarray(faces[:, 2:5]),
                                 faces[:, 0].astype(bool)))
        o = end
    sc.material_names, sc.material_uids = _read_materials(b, o, scene_end)
    sc.mesh_material_names = list(sc.material_names)
    return sc
