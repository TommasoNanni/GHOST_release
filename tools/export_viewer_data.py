"""Export a GHOST Rerun recording (.rrd) into compact files for the web viewer.

Usage:
    python tools/export_viewer_data.py <recording.rrd> <out_dir> [--voxel 0.012] [--min-count 3]

Per-frame point clouds are fused into one static cloud (see merge_cloud); a static cloud is used as is.

Writes to <out_dir>:
    meta.json        scene metadata (frames, cameras, quantization ranges)
    cloud.bin        static point cloud: uint16 xyz (quantized) + uint8 rgb
    body_faces.bin   uint16 triangle indices of the body mesh
    body_verts.bin   int16 per-frame vertex positions (quantized), frame-major
    inputs.mp4       2x2 grid of the input views, one video frame per recording frame

Needs rerun-sdk 0.35 (rerun.experimental.RrdReader), numpy, pillow, and ffmpeg on PATH.
"""

import argparse
import collections
import io
import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import rerun.experimental as rre

# Frustum colours used in the paper figures / flyover render.
PERSON_COLORS = [[229, 91, 79], [81, 147, 226], [107, 198, 114], [242, 160, 30], [155, 81, 224]]
CAM_COLORS = ["#E5413B", "#2F80ED", "#F2A01E", "#7A1F3D", "#3BA776", "#9B51E0", "#6B7280"]


def first(v):
    """Rerun stores every component as a list per row; most rows hold one item."""
    return v[0] if isinstance(v, list) and len(v) == 1 else v


CLOUD = "/world/cloud"


def read_rrd(path):
    """Collect static components and per-frame components for every entity except the point cloud."""
    static = collections.defaultdict(dict)
    temporal = collections.defaultdict(lambda: collections.defaultdict(dict))
    for chunk in rre.RrdReader(path).stream().to_chunks():
        rb = chunk.to_record_batch()
        names = [n for n in rb.schema.names if ":" in n]
        ent = chunk.entity_path
        if not names or ent == CLOUD:
            continue
        if chunk.is_static or "frame" not in rb.schema.names:
            for n in names:
                static[ent][n] = rb.column(n)[0].as_py()
        else:
            fr = rb.column("frame").to_pylist()
            for n in names:
                col = rb.column(n)
                for i, f in enumerate(fr):
                    v = col[i].as_py()
                    if v is not None:
                        temporal[ent][f][n] = v
    return static, temporal


def iter_cloud(path):
    """Yield (frame or None, xyz float32 (N,3), rgb uint8 (N,3), radius) for every cloud row."""
    for chunk in rre.RrdReader(path).stream().to_chunks():
        if chunk.entity_path != CLOUD:
            continue
        rb = chunk.to_record_batch()
        if "Points3D:positions" not in rb.schema.names:
            continue
        pos = rb.column("Points3D:positions")
        col = rb.column("Points3D:colors") if "Points3D:colors" in rb.schema.names else None
        rad = rb.column("Points3D:radii") if "Points3D:radii" in rb.schema.names else None
        frames = rb.column("frame").to_pylist() if "frame" in rb.schema.names else [None] * len(rb)
        xyz_all = pos.values.flatten().to_numpy(zero_copy_only=False).reshape(-1, 3)
        rgb_all = unpack_rgba(col.values.to_numpy(zero_copy_only=False)) if col is not None else None
        off = pos.offsets.to_numpy()
        coff = col.offsets.to_numpy() if col is not None else None
        nulls = pos.is_null().to_pylist()
        for i, f in enumerate(frames):
            if nulls[i]:
                continue
            xyz = xyz_all[off[i]:off[i + 1]]
            rgb = rgb_all[coff[i]:coff[i + 1]] if rgb_all is not None else np.full((len(xyz), 3), 128, np.uint8)
            r = rad[i].as_py() if rad is not None else None
            yield f, xyz.astype(np.float32), rgb, (float(np.median(r)) if r else 0.01)


def voxel_keys(xyz, size):
    ijk = np.floor(xyz / size).astype(np.int64) + (1 << 20)
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def merge_cloud(path, body_by_frame, voxel, min_count, margin, max_points):
    """Fuse per-frame clouds into one static cloud.

    Points within `margin` of that frame's body are dropped (the person would leave a trail),
    the rest is averaged per voxel, and voxels seen in fewer than `min_count` frames are discarded.
    A cloud that is already static is passed through unchanged.
    """
    acc_k, acc_xyz, acc_rgb, acc_n = [], [], [], []
    keys = xyz_s = rgb_s = cnt = None
    radius = 0.01
    n_frames = 0

    def reduce(keys, xyz_s, rgb_s, cnt, parts):
        ks = np.concatenate(([keys] if keys is not None else []) + parts[0])
        xs = np.concatenate(([xyz_s] if xyz_s is not None else []) + parts[1])
        rs = np.concatenate(([rgb_s] if rgb_s is not None else []) + parts[2])
        ns = np.concatenate(([cnt] if cnt is not None else []) + parts[3])
        u, inv = np.unique(ks, return_inverse=True)
        xo = np.stack([np.bincount(inv, xs[:, a], len(u)) for a in range(3)], -1)
        ro = np.stack([np.bincount(inv, rs[:, a], len(u)) for a in range(3)], -1)
        no = np.bincount(inv, ns, len(u))
        return u, xo, ro, no

    for f, xyz, rgb, r in iter_cloud(path):
        radius = r
        if f is None:  # already static: nothing to fuse, only cap the size
            if max_points and len(xyz) > max_points:
                idx = np.random.default_rng(0).choice(len(xyz), max_points, replace=False)
                xyz, rgb = xyz[idx], rgb[idx]
            print(f"static cloud: {len(xyz)} points")
            return xyz, rgb, radius
        n_frames += 1
        body = body_by_frame.get(f)
        if body is not None and margin > 0:
            near = voxel_keys(body, margin)
            ijk = np.floor(body / margin).astype(np.int64)
            nb = [voxel_keys((ijk + np.array(d)) * margin + margin / 2, margin)
                  for d in np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1]), -1).reshape(-1, 3)]
            near = np.unique(np.concatenate([near] + nb))
            keep = ~np.isin(voxel_keys(xyz, margin), near)
            xyz, rgb = xyz[keep], rgb[keep]
        k = voxel_keys(xyz, voxel)
        u, inv = np.unique(k, return_inverse=True)  # one vote per voxel per frame
        c = np.bincount(inv, minlength=len(u)).astype(np.float64)
        acc_k.append(u)
        acc_xyz.append(np.stack([np.bincount(inv, xyz[:, a].astype(np.float64), len(u)) for a in range(3)], -1) / c[:, None])
        acc_rgb.append(np.stack([np.bincount(inv, rgb[:, a].astype(np.float64), len(u)) for a in range(3)], -1) / c[:, None])
        acc_n.append(np.ones(len(u)))
        if len(acc_k) == 20:
            keys, xyz_s, rgb_s, cnt = reduce(keys, xyz_s, rgb_s, cnt, (acc_k, acc_xyz, acc_rgb, acc_n))
            acc_k, acc_xyz, acc_rgb, acc_n = [], [], [], []
    if acc_k:
        keys, xyz_s, rgb_s, cnt = reduce(keys, xyz_s, rgb_s, cnt, (acc_k, acc_xyz, acc_rgb, acc_n))

    keep = cnt >= min_count
    xyz = (xyz_s[keep] / cnt[keep, None]).astype(np.float32)
    rgb = np.clip(rgb_s[keep] / cnt[keep, None], 0, 255).astype(np.uint8)
    if max_points and len(xyz) > max_points:
        # Keep the most consistently observed voxels.
        idx = np.argsort(-cnt[keep], kind="stable")[:max_points]
        xyz, rgb = xyz[idx], rgb[idx]
    print(f"fused {n_frames} frames -> {len(xyz)} points (voxel {voxel} m, min_count {min_count})")
    return xyz, rgb, max(radius, voxel / 2)


def unpack_rgba(u32):
    u = np.asarray(u32, dtype=np.uint32)
    return np.stack([(u >> 24) & 255, (u >> 16) & 255, (u >> 8) & 255], -1).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rrd")
    ap.add_argument("out")
    ap.add_argument("--fps", type=float, default=None,
                    help="playback rate; default: --source-fps / spacing of the recorded frame indices")
    ap.add_argument("--source-fps", type=float, default=30.0, help="frame rate of the original videos")
    ap.add_argument("--voxel", type=float, default=0.012, help="voxel size (m) when fusing per-frame clouds")
    ap.add_argument("--min-count", type=int, default=3, help="frames a voxel must be seen in to be kept")
    ap.add_argument("--body-margin", type=float, default=0.12, help="drop cloud points this close (m) to the body")
    ap.add_argument("--max-points", type=int, default=1_000_000)
    ap.add_argument("--tile-width", type=int, default=480, help="width of each input view in the grid video")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    static, temporal = read_rrd(args.rrd)

    # ---- people ------------------------------------------------------------
    person_ents = sorted((k for k in temporal if "/person" in k), key=lambda k: (len(k), k))
    faces = np.asarray(static[person_ents[0]]["Mesh3D:triangle_indices"], dtype=np.uint32)
    for ent in person_ents[1:]:
        assert np.array_equal(np.asarray(static[ent]["Mesh3D:triangle_indices"]), faces), "people must share topology"
    assert faces.max() < 65536
    faces.astype(np.uint16).tofile(os.path.join(args.out, "body_faces.bin"))

    frames = sorted(set().union(*(temporal[e].keys() for e in person_ents)))
    V = len(next(iter(temporal[person_ents[0]].values()))["Mesh3D:vertex_positions"])
    verts = np.zeros((len(person_ents), len(frames), V, 3), np.float32)
    present = np.zeros((len(person_ents), len(frames)), bool)
    people = []
    for pi, ent in enumerate(person_ents):
        for fi, f in enumerate(frames):
            d = temporal[ent].get(f)
            if d and "Mesh3D:vertex_positions" in d:
                verts[pi, fi] = np.asarray(d["Mesh3D:vertex_positions"], np.float32)
                present[pi, fi] = True
        vcol = static[ent].get("Mesh3D:vertex_colors")
        people.append({
            "name": ent.split("/")[-1],
            "color": unpack_rgba(vcol)[0].tolist() if vcol else PERSON_COLORS[pi % len(PERSON_COLORS)],
            "present": present[pi].astype(int).tolist(),
        })
    vis = verts[present]
    bmin, bmax = vis.reshape(-1, 3).min(0), vis.reshape(-1, 3).max(0)
    vq = np.round((verts - bmin) / (bmax - bmin) * 65535 - 32768).astype(np.int16)
    vq.tofile(os.path.join(args.out, "body_verts.bin"))  # [person][frame][vertex][xyz]
    if args.fps is None:
        step = np.median(np.diff(frames)) if len(frames) > 1 else 1
        args.fps = args.source_fps / float(step)
    body_by_frame = {f: verts[present[:, fi], fi].reshape(-1, 3) for fi, f in enumerate(frames)}

    # ---- point cloud -------------------------------------------------------
    pts, rgb, radius = merge_cloud(args.rrd, body_by_frame, args.voxel, args.min_count,
                                   args.body_margin, args.max_points)
    cmin, cmax = pts.min(0), pts.max(0)
    q = np.round((pts - cmin) / (cmax - cmin) * 65535).astype(np.uint16)
    with open(os.path.join(args.out, "cloud.bin"), "wb") as f:
        f.write(q.tobytes())
        f.write(rgb.tobytes())

    # ---- cameras -----------------------------------------------------------
    cam_ents = sorted(k for k in temporal if k.startswith("/world/cam") and not k.endswith("/image"))
    cams = []
    for ci, ent in enumerate(cam_ents):
        poses = []
        K = res = None
        last = None
        for f in frames:
            d = temporal[ent].get(f, {})
            if "Transform3D:mat3x3" in d:
                last = (first(d["Transform3D:mat3x3"]), first(d["Transform3D:translation"]))
            if K is None and "Pinhole:image_from_camera" in d:
                K = first(d["Pinhole:image_from_camera"])
                res = first(d["Pinhole:resolution"])
            poses.append({"R": [round(x, 6) for x in last[0]], "t": [round(x, 5) for x in last[1]]} if last else None)
        cams.append({
            "name": ent.split("/")[-1],
            "color": CAM_COLORS[ci % len(CAM_COLORS)],
            # Rerun Mat3x3 and image_from_camera are column-major.
            "K": K,
            "resolution": res,
            "poses": poses,
        })

    # ---- input grid video --------------------------------------------------
    img_ents = [e + "/image" for e in cam_ents]
    tw = args.tile_width
    th = None
    with tempfile.TemporaryDirectory() as tmp:
        last_imgs = [None] * len(img_ents)
        for fi, f in enumerate(frames):
            tiles = []
            for i, ent in enumerate(img_ents):
                blob = temporal[ent].get(f, {}).get("EncodedImage:blob")
                if blob is not None:
                    im = Image.open(io.BytesIO(bytes(first(blob)))).convert("RGB")
                    if th is None:
                        th = int(round(im.height * tw / im.width / 2) * 2)
                    last_imgs[i] = im.resize((tw, th), Image.LANCZOS)
                tiles.append(last_imgs[i])
            grid = Image.new("RGB", (tw * 2, th * 2), (240, 238, 233))
            draw = ImageDraw.Draw(grid)
            for i, t in enumerate(tiles[:4]):
                x, y = (i % 2) * tw, (i // 2) * th
                if t is not None:
                    grid.paste(t, (x, y))
                # Border in the camera's frustum colour, to match views with cameras in 3D.
                draw.rectangle([x + 2, y + 2, x + tw - 3, y + th - 3], outline=CAM_COLORS[i % len(CAM_COLORS)], width=5)
            grid.save(os.path.join(tmp, f"{fi:05d}.jpg"), quality=92)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", os.path.join(tmp, "%05d.jpg"),
            "-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p",
            "-g", "1",  # every frame a keyframe: exact, fast seeking when scrubbing
            "-movflags", "+faststart", os.path.join(args.out, "inputs.mp4"),
        ], check=True)

    meta = {
        "fps": args.fps,
        "frames": frames,
        "view_coordinates": static["/world"].get("ViewCoordinates:xyz"),
        "cloud": {"count": int(len(pts)), "min": cmin.tolist(), "max": cmax.tolist(), "radius": radius},
        "body": {
            "vertex_count": int(V),
            "face_count": int(len(faces)),
            "min": bmin.tolist(),
            "max": bmax.tolist(),
        },
        "people": people,
        "cameras": cams,
        "inputs": {"tile": [tw, th], "grid": [2, 2], "order": [c["name"] for c in cams]},
    }
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f)

    for n in sorted(os.listdir(args.out)):
        print(f"{n:16s} {os.path.getsize(os.path.join(args.out, n)) / 1e6:7.2f} MB")
    print(f"points={len(pts)} people={len(people)} verts={V} faces={len(faces)} frames={len(frames)} fps={args.fps}")


if __name__ == "__main__":
    main()
