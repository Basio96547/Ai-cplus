#!/opt/aic_ref/bin/python
"""Fixtures for tests/test_pointcloud.cpp: files written by NumPy itself (so our .npy reader is checked against the real
writer, all the dtypes / orders / format versions a user is likely to have) and hand-written OFF / PLY files that follow the
layouts of ModelNet40 and of the PLY exporters (MeshLab / Open3D / trimesh) byte for byte.

Writes into tests/data/pointcloud/ (a few KB). The expected values are multiples of 1/8, so they are exact in float16 too and the
C++ test compares them for equality.
Usage: /opt/aic_ref/bin/python scripts/make_pointcloud_fixture.py
"""
import os
import struct

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "data", "pointcloud")


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(5)

    def grid(n, c):
        return (rng.integers(-40, 41, size=(n, c)) / 8.0)

    expect = {}  # name -> array [n, cols] as float64

    def save_npy(name, arr, version=(1, 0), fortran=False, dtype=np.float32):
        a = np.asfortranarray(arr.astype(dtype)) if fortran else np.ascontiguousarray(arr.astype(dtype))
        with open(os.path.join(OUT, name), "wb") as f:
            np.lib.format.write_array(f, a, version=version, allow_pickle=False)
        expect[name] = arr

    save_npy("f4_c.npy", grid(10, 3))
    save_npy("f8_v2_normals.npy", grid(6, 6), version=(2, 0), dtype=np.float64)
    save_npy("f4_fortran.npy", grid(9, 3), fortran=True)
    # integer coordinates + integer labels (int32) and float32 with a label column
    ints = rng.integers(-5, 6, size=(8, 4))
    ints[:, 3] = rng.integers(0, 5, size=8)
    save_npy("i4_label.npy", ints, dtype=np.int32)
    lab32 = np.concatenate([grid(7, 6), rng.integers(0, 4, size=(7, 1))], axis=1)
    save_npy("f4_label7.npy", lab32)
    save_npy("f2.npy", grid(5, 3), dtype=np.float16)
    save_npy("u1.npy", rng.integers(0, 200, size=(4, 3)), dtype=np.uint8)
    save_npy("f4_bigendian.npy", grid(3, 3), dtype=">f4")  # must be refused with a readable message
    save_npy("one_d.npy", grid(6, 1)[:, 0])  # 1-D: refused
    # the expected rows, as text with 17 digits (exact for these dyadic values)
    with open(os.path.join(OUT, "npy_expected.txt"), "w") as f:
        for name, arr in sorted(expect.items()):
            if arr.ndim != 2 or "bigendian" in name:
                continue
            f.write(f"# {name}\n")
            for row in arr:
                f.write(" ".join(repr(float(v)) for v in row) + "\n")

    # ---- OFF: the ModelNet40 flavour ("OFF" glued to the counts), then a quad mesh with face colours and comments --------
    cube = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    tris = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    with open(os.path.join(OUT, "cube_glued.off"), "w", newline="\n") as f:
        f.write(f"OFF{len(cube)} {len(tris)} 0\n")
        for v in cube:
            f.write("%g %g %g\n" % v)
        for t in tris:
            f.write("3 %d %d %d\n" % t)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    with open(os.path.join(OUT, "cube_quads.off"), "w", newline="\r\n") as f:  # CRLF line ends
        f.write("# a cube made of quads\nOFF\n# counts\n8 6 12\n")
        for v in cube:
            f.write("%g %g %g\n" % v)
        for q in quads:
            f.write("4 %d %d %d %d 200 100 50\n" % q)  # trailing face colour
    with open(os.path.join(OUT, "cube_vertices_only.off"), "w") as f:
        f.write(f"OFF\n{len(cube)} 0 0\n")
        for v in cube:
            f.write("%g %g %g\n" % v)

    # ---- PLY: binary little endian with normals + a colour + an extra element, and an ASCII twin ----------------------------
    verts = np.array(cube, dtype=np.float32)
    nrm = (verts - 0.5)
    nrm = (nrm / np.linalg.norm(nrm, axis=1, keepdims=True)).astype(np.float32)
    labels = np.array([0, 0, 1, 1, 2, 2, 3, 3], dtype=np.int32)
    header = ("ply\nformat binary_little_endian 1.0\ncomment written by make_pointcloud_fixture.py\nelement vertex 8\n"
              "property float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nproperty int label\n"
              "element face 12\nproperty list uchar int vertex_indices\nproperty uchar flag\n"
              "element edge 2\nproperty int vertex1\nproperty int vertex2\nend_header\n")
    with open(os.path.join(OUT, "cube_bin.ply"), "wb") as f:
        f.write(header.encode())
        for i in range(8):
            f.write(struct.pack("<ffffff", *verts[i], *nrm[i]))
            f.write(struct.pack("<BBB", 10 * i, 20 * i, 30 * i))
            f.write(struct.pack("<i", int(labels[i])))
        for t in tris:
            f.write(struct.pack("<B3iB", 3, *t, 1))
        f.write(struct.pack("<4i", 0, 1, 2, 3))
    with open(os.path.join(OUT, "cube_ascii.ply"), "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex 8\nproperty double x\nproperty double y\nproperty double z\nproperty int label\n"
                "element face 6\nproperty list uchar uint vertex_index\nend_header\n")
        for i in range(8):
            f.write("%g %g %g %d\n" % (*cube[i], labels[i]))
        for q in quads:
            f.write("4 %d %d %d %d\n" % q)
    # big-endian: refused
    with open(os.path.join(OUT, "cube_be.ply"), "wb") as f:
        f.write(b"ply\nformat binary_big_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nend_header\n")
        f.write(struct.pack(">3f", 0, 0, 0))
    # ---- text -----------------------------------------------------------------------------------------------------------
    with open(os.path.join(OUT, "modelnet_normal.txt"), "w") as f:  # modelnet40_normal_resampled: comma separated x,y,z,nx,ny,nz
        for i in range(6):
            f.write("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n" % (i * 0.1, -i * 0.2, i * 0.05, 0.0, 0.0, 1.0))
    with open(os.path.join(OUT, "shapenet_part.txt"), "w") as f:  # x y z nx ny nz label
        for i in range(6):
            f.write("%.4f %.4f %.4f %.4f %.4f %.4f %d\n" % (i * 0.1, i * 0.2, -i * 0.05, 1.0, 0.0, 0.0, 1 + i % 3))
    with open(os.path.join(OUT, "header.csv"), "w") as f:
        f.write("x,y,z\n1,2,3\n4,5,6\n")
    print("wrote", OUT, sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
