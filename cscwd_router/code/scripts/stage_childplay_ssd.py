"""Stage the frozen PNG cache onto SSD, validating each file during its copy."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def stage(prepared, destination):
    prepared, destination = Path(prepared), Path(destination)
    raw = prepared.read_bytes()
    payload = json.loads(raw)
    if payload["protocol"] != "childplay_test_gf_zero_shot_v1":
        raise ValueError("unexpected source protocol")
    destination.mkdir(parents=True, exist_ok=True)
    files, started = [], time.monotonic()
    for i, frame in enumerate(payload["frames"]):
        src, dst = prepared.parent/frame["path"], destination/frame["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and digest(dst) == frame["sha256"]:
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
        files.append({"path": frame["path"], "sha256": frame["sha256"],
                      "bytes": st.st_size, "mtime_ns": st.st_mtime_ns})
        if i % 100 == 0:
            print(json.dumps({"copied_frames": i+1, "total": len(payload["frames"]),
                              "elapsed_s": round(time.monotonic()-started, 2)}), flush=True)
    dst = destination/"test_preprocessed.json"
    if dst.exists() and dst.read_bytes() != raw:
        raise ValueError("destination prepared metadata differs")
    dst.write_bytes(raw)
    receipt = {"format": "childplay_ssd_cache_v1", "source": str(prepared.resolve()),
               "prepared_sha256": hashlib.sha256(raw).hexdigest(), "frames": files,
               "verified_frames": len(files), "copy_seconds": time.monotonic()-started,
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
    a = p.parse_args()
    stage(a.prepared, a.destination)
