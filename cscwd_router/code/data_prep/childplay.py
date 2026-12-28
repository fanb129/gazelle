"""ChildPlay test annotations and clip-relative frames for GF-only inference."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile
import zipfile

PROTOCOL = "childplay_test_gf_zero_shot_v1"
EXCLUDED = {"gaze_shift", "inside_occluded", "inside_uncertain", "eyes_closed"}
CLASSES = EXCLUDED | {"inside_visible", "outside_frame"}
FIELDS = {"clip", "frame", "person_id", "bbox_x", "bbox_y", "bbox_width",
          "bbox_height", "gaze_class", "gaze_x", "gaze_y", "is_child"}
KNOWN_MISSING = ("4yWavYq9_Ks_405-451", 48)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference(path):
    return {"path": str(Path(path).resolve()), "sha256": sha256(path)}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def integer(value):
    number = float(value)
    if not math.isfinite(number) or number != int(number):
        raise ValueError(f"expected integer annotation: {value}")
    return int(number)


def read_test_annotations(data_root):
    files = sorted((Path(data_root) / "annotations/test").glob("*.csv"))
    if not files:
        raise FileNotFoundError("no annotations/test/*.csv")
    counts, classes, seen, rows = Counter(), Counter(), set(), []
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not FIELDS.issubset(reader.fieldnames or []):
                raise ValueError(f"annotation columns differ: {path}: {reader.fieldnames}")
            for line, raw in enumerate(reader, 2):
                clip = raw["clip"].strip()
                frame, pid = integer(raw["frame"]), integer(raw["person_id"])
                key = (clip, frame, pid)
                if clip != path.stem or frame < 1 or key in seen:
                    raise ValueError(f"clip/frame/person alignment differs: {path}:{line}: {key}")
                seen.add(key)
                cls = raw["gaze_class"].strip()
                if cls not in CLASSES:
                    raise ValueError(f"unknown gaze_class: {cls}")
                counts["raw_person_queries"] += 1
                classes[cls] += 1
                if cls in EXCLUDED:
                    counts["excluded_state"] += 1
                    continue
                if (clip, frame) == KNOWN_MISSING:
                    counts["known_missing_frame"] += 1
                    continue
                if cls == "outside_frame":
                    counts["valid_outside_queries"] += 1
                    continue
                gaze = [float(raw[k]) for k in ("gaze_x", "gaze_y")]
                if any(not math.isfinite(v) or v < 0 for v in gaze):
                    counts["invalid_inside_coordinates"] += 1
                    continue
                bbox = [float(raw[k]) for k in ("bbox_x", "bbox_y", "bbox_width", "bbox_height")]
                child = integer(raw["is_child"])
                if not all(math.isfinite(v) for v in bbox) or min(bbox[2:]) <= 0 or child not in (0, 1):
                    raise ValueError(f"invalid box or is_child: {path}:{line}")
                rows.append({"clip": clip, "frame": frame, "person_id": pid,
                             "is_child": child, "bbox_xywh": bbox, "gaze_xy": gaze,
                             "annotation": {"file": path.name, "line": line}})
                counts["valid_inside_queries"] += 1
    if not rows:
        raise ValueError("no valid in-frame test queries")
    rows.sort(key=lambda r: (r["clip"], r["frame"], r["person_id"]))
    audit = {"counts": dict(counts), "raw_gaze_classes": dict(classes),
             "test_csv_files": len(files), "annotations": [reference(p) for p in files],
             "localization_population": "all valid GT-inside test queries; no predicted-inout filtering",
             "outside_inference": False, "ap": None, "p_head": None,
             "frame_mapping": "one-based frame within supplied MP4; no offset or repeated downsampling"}
    return rows, audit


def square_bbox(box, width, height):
    """Shift the square inside the image, as in the benchmark's ordinary boxes."""
    x, y, bw, bh = box
    side = min(max(bw, bh), width, height)
    left = min(max(x + bw / 2 - side / 2, 0), width - side)
    top = min(max(y + bh / 2 - side / 2, 0), height - side)
    return [left / width, top / height, (left + side) / width, (top + side) / height]


def clip_members(archive, clips):
    by_name = defaultdict(list)
    for item in archive.infolist():
        if not item.is_dir() and item.filename.lower().endswith(".mp4"):
            by_name[Path(item.filename).stem].append(item)
    result = {}
    for clip in sorted(clips):
        if len(by_name[clip]) != 1:
            raise ValueError(f"expected one MP4 in clips.zip for {clip}, got {len(by_name[clip])}")
        result[clip] = by_name[clip][0]
    return result


def prepare(data_root, cache_root, *, resume=False, audit_only=False):
    """Decode only test clips; save lossless PNGs for needed in-frame queries."""
    data_root, cache_root = Path(data_root), Path(cache_root)
    rows, audit = read_test_annotations(data_root)
    audit["preparation_source_sha256"] = sha256(__file__)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["clip"]].append(row)
    with zipfile.ZipFile(data_root / "clips.zip") as archive:
        members = clip_members(archive, grouped)
        audit["videos"] = [{"clip": c, "member": m.filename, "crc32": m.CRC,
                            "uncompressed_bytes": m.file_size} for c, m in members.items()]
        if audit_only:
            return audit
        output = cache_root / "test_preprocessed.json"
        if output.exists():
            saved = load_prepared(output)
            if (not resume or saved["audit"]["annotations"] != audit["annotations"]
                    or saved["audit"]["videos"] != audit["videos"]
                    or saved["audit"]["preparation_source_sha256"] != audit["preparation_source_sha256"]):
                raise FileExistsError("prepared output exists with no matching --resume; choose a new cache directory")
            return {"prepared": str(output.resolve()), "resumed": True, "audit": saved["audit"]}
        import cv2
        cv2.setNumThreads(0)
        cache_root.mkdir(parents=True, exist_ok=True)
        frames, clamped, capped = [], 0, 0
        for clip, queries in grouped.items():
            needed = {r["frame"] for r in queries}
            saved_frames = {}
            with tempfile.TemporaryDirectory(prefix="childplay-", dir=cache_root) as temporary:
                video = Path(temporary) / "clip.mp4"
                with archive.open(members[clip]) as source, video.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                capture = cv2.VideoCapture(str(video))
                if not capture.isOpened():
                    raise RuntimeError(f"cannot decode {clip}")
                index = 0
                try:
                    while True:
                        ok, image = capture.read()
                        if not ok:
                            break
                        index += 1
                        if index not in needed:
                            continue
                        height, width = image.shape[:2]
                        relative = Path("frames") / clip / f"{index:06d}.png"
                        target = cache_root / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if not cv2.imwrite(str(target), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                            raise OSError(f"failed to write {target}")
                        saved_frames[index] = {"path": relative.as_posix(), "width": width,
                                               "height": height, "sha256": sha256(target)}
                finally:
                    capture.release()
            if needed != set(saved_frames):
                raise ValueError(f"annotated frames absent from decoded {clip}: {sorted(needed-set(saved_frames))}")
            frames.extend(saved_frames.values())
            for row in queries:
                info = saved_frames[row["frame"]]
                w, h = info["width"], info["height"]
                x0, y0, bw, bh = row["bbox_xywh"]
                if x0 >= w or y0 >= h or x0+bw <= 0 or y0+bh <= 0:
                    raise ValueError(f"annotated head has no intersection with frame: {row}")
                row["path"] = info["path"]
                row["width"], row["height"] = w, h
                row["bbox_norm"] = square_bbox(row["bbox_xywh"], w, h)
                capped += int(max(row["bbox_xywh"][2:]) > min(w, h))
                fixed = [min(max(v, 1), limit-1) for v, limit in zip(row["gaze_xy"], (w, h))]
                clamped += int(fixed != row["gaze_xy"])
                row["gaze_norm"] = [fixed[0]/w, fixed[1]/h]
            print(json.dumps({"clip": clip, "decoded_frames": index, "saved_frames": len(needed),
                              "queries": len(queries)}), flush=True)
        audit.update(saved_image_frames=len(frames), clipped_inside_gaze=clamped, capped_square_boxes=capped,
                     decode_opencv=cv2.__version__, image_encoding="lossless PNG of OpenCV-decoded BGR frame",
                     box_policy="head-annotation centered square shifted inside canvas; oversize side capped to image")
        for i, row in enumerate(rows):
            row["index"] = i
            row["query_id"] = f'{row["clip"]}/{row["frame"]}/{row["person_id"]}'
        atomic_json(output, {"protocol": PROTOCOL, "split": "test", "subset": "full",
                             "audit": audit, "frames": frames, "records": rows})
        return {"prepared": str(output.resolve()), "audit": audit}


def load_prepared(path):
    path = Path(path)
    payload = json.loads(path.read_text())
    if payload["protocol"] != PROTOCOL or payload["split"] != "test" or payload["subset"] != "full":
        raise ValueError("requires the full ChildPlay zero-shot test preparation")
    records = payload["records"]
    if len(records) != payload["audit"]["counts"]["valid_inside_queries"]:
        raise ValueError("prepared localization denominator differs")
    if len({r["query_id"] for r in records}) != len(records):
        raise ValueError("duplicate prepared query identity")
    for frame in payload["frames"]:
        target = path.parent / frame["path"]
        if sha256(target) != frame["sha256"]:
            raise ValueError(f"prepared frame differs: {target}")
    return payload
