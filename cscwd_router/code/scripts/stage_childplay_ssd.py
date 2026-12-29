"""Stage the frozen PNG cache onto SSD, validating each file during its copy."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import tempfile
import zipfile


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def decode_frames(payload, clips_zip, destination):
    """Reproduce the existing PNG bytes from the small test MP4 members."""
    import cv2
    cv2.setNumThreads(0)
    if cv2.__version__ != payload["audit"]["decode_opencv"]:
        raise ValueError("OpenCV version differs from original preparation")
    by_clip = {}
    for frame in payload["frames"]:
        relative = Path(frame["path"])
        by_clip.setdefault(relative.parent.name, {})[int(relative.stem)] = frame
    with zipfile.ZipFile(clips_zip) as archive:
        for video in payload["audit"]["videos"]:
            clip = video["clip"]
            member = archive.getinfo(video["member"])
            if member.CRC != video["crc32"] or member.file_size != video["uncompressed_bytes"]:
                raise ValueError(f"video member differs: {clip}")
            with tempfile.TemporaryDirectory(prefix="decode-", dir=destination) as tmp:
                path = Path(tmp)/"clip.mp4"
                path.write_bytes(archive.read(member))
                capture = cv2.VideoCapture(str(path))
                if not capture.isOpened():
                    raise ValueError(f"cannot decode {clip}")
                wanted, index = dict(by_clip[clip]), 0
                try:
                    while wanted:
                        ok, image = capture.read()
                        if not ok:
                            raise ValueError(f"missing frames in {clip}")
                        index += 1
                        if index not in wanted:
                            continue
                        frame = wanted.pop(index)
                        if list(image.shape[:2]) != [frame["height"], frame["width"]]:
                            raise ValueError(f"decoded shape differs: {frame['path']}")
                        ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                        raw = encoded.tobytes()
                        if not ok or hashlib.sha256(raw).hexdigest() != frame["sha256"]:
                            raise ValueError(f"decoded PNG SHA differs: {frame['path']}")
                        dst = destination/frame["path"]
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        temporary = dst.with_name(dst.name+".tmp")
                        temporary.write_bytes(raw)
                        temporary.replace(dst)
                        yield frame
                finally:
                    capture.release()


def stage(prepared, destination, clips_zip=None):
    prepared, destination = Path(prepared), Path(destination)
    raw = prepared.read_bytes()
    payload = json.loads(raw)
    if payload["protocol"] != "childplay_test_gf_zero_shot_v1":
        raise ValueError("unexpected source protocol")
    destination.mkdir(parents=True, exist_ok=True)
    files, started = [], time.monotonic()
    frames = decode_frames(payload, clips_zip, destination) if clips_zip else payload["frames"]
    checked = {}
    for i, frame in enumerate(frames):
        src, dst = prepared.parent/frame["path"], destination/frame["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if clips_zip or (dst.exists() and digest(dst) == frame["sha256"]):
            pass
        else:
            temporary = dst.with_name(dst.name+".tmp")
            h = hashlib.sha256()
            with src.open("rb") as source, temporary.open("wb") as target:
                for block in iter(lambda: source.read(1024*1024), b""):
                    target.write(block)
                    h.update(block)
            if h.hexdigest() != frame["sha256"]:
                raise ValueError(f"source PNG differs: {src}")
            temporary.replace(dst)
        st = dst.stat()
        checked[frame["path"]] = {"path": frame["path"], "sha256": frame["sha256"],
                                  "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}
        if i % 100 == 0:
            print(json.dumps({"copied_frames": i+1, "total": len(payload["frames"]),
                              "elapsed_s": round(time.monotonic()-started, 2)}), flush=True)
    files = [checked[frame["path"]] for frame in payload["frames"]]
    dst = destination/"test_preprocessed.json"
    if dst.exists() and dst.read_bytes() != raw:
        raise ValueError("destination prepared metadata differs")
    dst.write_bytes(raw)
    receipt = {"format": "childplay_ssd_cache_v1", "source": str(prepared.resolve()),
               "prepared_sha256": hashlib.sha256(raw).hexdigest(), "frames": files,
               "verified_frames": len(files), "copy_seconds": time.monotonic()-started,
               "method": "decode_and_match_original_png_sha256" if clips_zip else "copy_and_match_sha256",
               "script_sha256": digest(__file__)}
    temp = destination/"ssd_cache.json.tmp"
    temp.write_text(json.dumps(receipt, indent=2)+"\n")
    temp.replace(destination/"ssd_cache.json")
    print(json.dumps({"completed": True, "destination": str(destination),
                      "frames": len(files), "seconds": receipt["copy_seconds"]}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--destination", type=Path, required=True)
    p.add_argument("--clips-zip", type=Path, help="rebuild identical PNGs from test MP4s instead of reading source PNGs")
    a = p.parse_args()
    stage(a.prepared, a.destination, a.clips_zip)
