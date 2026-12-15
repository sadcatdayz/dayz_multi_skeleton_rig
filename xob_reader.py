"""Standalone parser for Enfusion .xob skeletons (FORM XOB6 and FORM XOB8)."""
from dataclasses import dataclass
import struct
import sys


@dataclass
class Joint:
    name: str
    translation: tuple
    rotation: tuple
    parent: int = -1


def read_xob_skeleton(path):
    """Return ordered Joint entries (with parent indices) from a DayZ .xob file."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:4] != b"FORM" or data[8:12] not in (b"XOB6", b"XOB8"):
        raise ValueError(f"{path}: expected FORM XOB6 or XOB8")

    kind = data[8:12]
    head_size = struct.unpack_from(">I", data, 16)[0]
    head = data[20:20 + head_size]

    n_mats, n_bones, _n_lods = struct.unpack_from("<HHH", head, 44)
    str_size = struct.unpack_from("<I", head, 56)[0]
    strs = [s.decode("latin-1") for s in head[60:60 + str_size].split(b"\x00")[:-1]]

    sr = strs.index("Scene_Root") if "Scene_Root" in strs else n_mats
    names = strs[sr:sr + n_bones]
    table_off = 60 + str_size + 4 + (4 if kind == b"XOB8" else 2) * n_mats

    joints = []
    links = []
    for i, name in enumerate(names):
        o = table_off + 36 * i
        t = struct.unpack_from("<3f", head, o)
        q = struct.unpack_from("<4f", head, o + 12)
        sib, ch = struct.unpack_from("<2H", head, o + 28) if o + 32 <= len(head) else (0xFFFF, 0xFFFF)
        joints.append(Joint(name, t, q))
        links.append((sib, ch))

    visited = {0}

    def adopt(parent, first):
        c = first
        while c != 0xFFFF and c < len(joints) and c not in visited:
            visited.add(c)
            joints[c].parent = parent
            adopt(c, links[c][1])
            c = links[c][0]

    if joints:
        adopt(0, links[0][1])
    return joints


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python xob_reader.py <skeleton.xob>")
    for idx, j in enumerate(read_xob_skeleton(sys.argv[1])):
        t = tuple(round(v, 4) for v in j.translation)
        print(f"[{idx:3d}] {j.name:28s} parent={j.parent:3d} t={t}")
