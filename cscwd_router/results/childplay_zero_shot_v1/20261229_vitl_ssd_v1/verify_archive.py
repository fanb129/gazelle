"""Verify this portable result archive using Python's standard library only."""
import argparse
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
import zlib

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[3]
VARIANTS = ("official", "gs_dense", "gr_k100", "gr_k50")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify():
    index_path = RUN/"archive_manifest.json"
    index = json.loads(index_path.read_text())
    assert index["format"] == "childplay_result_archive_v1"
    original = {}
    stored_bytes = 0
    for entry in index["files"]:
        path = ROOT/entry["local"]
        stored = path.read_bytes()
        assert len(stored) == entry["bytes"] and digest(stored) == entry["sha256"], str(path)
        raw = gzip.decompress(stored) if entry["encoding"] == "gzip" else stored
        assert len(raw) == entry["source_bytes"] and digest(raw) == entry["source_sha256"], str(path)
        for source in [entry["source"], *entry["aliases"]]:
            assert source not in original
            original[source] = raw
        stored_bytes += len(stored)

    def referenced(ref):
        raw = original[ref["path"]]
        assert digest(raw) == ref["sha256"], ref["path"]
        return raw

    manifest = json.loads((RUN/"manifest.json").read_text())
    final = json.loads((RUN/"summary.json").read_text())
    assert final["completed"] and final["request"] == manifest
    assert digest((RUN/"summary.json").read_bytes()) == index["source_final_sha256"]
    assert manifest["training_dataset"] == "gazefollow"
    assert not manifest["target_training"] and not manifest["target_checkpoint_selection"]
    assert manifest["precision"] == "fp32" and manifest["batch_size"] == 4
    assert manifest["people_per_image"] == 1 and manifest["seed"] == 0
    assert manifest["metric"]["ap"] is None and manifest["metric"]["p_head"] is None
    parent = json.loads(referenced(manifest["delivery"]["parent_manifest"]))
    prepared_raw = referenced(manifest["prepared"])
    assert referenced(parent["prepared"]) == prepared_raw
    payload = json.loads(prepared_raw)
    records = payload["records"]
    assert payload["split"] == "test" and payload["subset"] == "full"
    assert len(records) == payload["audit"]["counts"]["valid_inside_queries"] == 21390
    assert len({r["query_id"] for r in records}) == len(records)
    identities = digest(b"".join(json.dumps(r, sort_keys=True).encode()+b"\n" for r in records))
    receipt = json.loads(referenced(manifest["delivery"]["ssd_receipt"]))
    assert receipt["prepared_sha256"] == digest(prepared_raw)
    assert len(receipt["frames"]) == receipt["verified_frames"] == len(payload["frames"]) == 9883
    for frame, copied in zip(payload["frames"], receipt["frames"]):
        assert all(frame[k] == copied[k] for k in ("path", "sha256"))

    server_path = RUN/"provenance/server_readonly_verification.json"
    server = json.loads(server_path.read_text())
    assert digest((RUN/server["executed_script"]).read_bytes()) == server["executed_script_sha256"]
    assert server["all_fixed_weight_and_core_source_hashes_match"]
    assert server["original_test_csv_hashes_and_raw_records_match"]
    assert server["original_and_ssd_prepared_match"]
    assert server["selection_epoch_1based"] == 3 and server["annotation_files_checked"] == 45
    assert server["query_count"] == len(records) and server["prepared_sha256"] == digest(prepared_raw)
    assert server["weights"] == manifest["weights"]["artifacts"]
    assert all(not p["matches_original_childplay_task"] for p in server["process_checks"])
    assert digest((RUN/"manifest.json").read_bytes()) == server["manifest"]["sha256"]
    assert digest((RUN/"summary.json").read_bytes()) == server["summary"]["sha256"]

    cells = {}
    for variant in VARIANTS:
        cell = json.loads(referenced(final["reports"][variant]))
        assert cell["completed"] and cell["request"] == {**manifest, "variant": variant}
        assert cell["metrics"] == final["metrics"][variant] and cell["query_gt_sha256"] == identities
        rows = [json.loads(line) for line in gzip.decompress(referenced(cell["predictions"])).splitlines()]
        assert len(rows) == len(records) and len({r["query_id"] for r in rows}) == len(records)
        max_error = 0.
        for i, (row, record) in enumerate(zip(rows, records)):
            assert row["index"] == i and all(row[k] == v for k, v in record.items())
            assert math.isfinite(row["auc"]) and 0 <= row["auc"] <= 1
            assert math.isfinite(row["l2"]) and 0 <= row["l2"] <= math.sqrt(2)
            assert len(row["prediction"]) == 2
            assert all(0 <= p < 1 and int(p*64) == p*64 for p in row["prediction"])
            error = abs(math.hypot(*(p-g for p, g in zip(row["prediction"], row["gaze_norm"])))-row["l2"])
            assert error < 1e-14
            max_error = max(error, max_error)
            if variant.startswith("gr"):
                assert type(row["gt_point_kept"]) is bool
            else:
                assert row["gt_point_kept"] is None
            if variant == "gr_k100":
                assert row["gt_point_kept"] is True
        recomputed = {}
        max_aggregate_error = 0.
        for group in ("full", "child", "adult"):
            selected = [r for r in rows if group == "full" or r["is_child"] == int(group == "child")]
            n = len(selected)
            covered = [r["gt_point_kept"] for r in selected if r["gt_point_kept"] is not None]
            values = {"persons": n, "frames": len({(r["clip"], r["frame"]) for r in selected}),
                      "auc": math.fsum(r["auc"] for r in selected)/n,
                      "l2": math.fsum(r["l2"] for r in selected)/n,
                      "routing_gt_point_coverage": sum(covered)/len(covered) if covered else None}
            for key, value in values.items():
                saved = cell["metrics"][group][key]
                if value is None or isinstance(value, int):
                    assert saved == value
                else:
                    error = abs(saved-value)
                    assert error < 1e-14
                    max_aggregate_error = max(error, max_aggregate_error)
            recomputed[group] = {**values, "route_kept_queries": sum(covered) if covered else None,
                                 "route_missed_queries": sum(not x for x in covered) if covered else None}
        trace = cell["trace"]
        size = 448 if variant == "official" else 512
        special = 1 if variant == "official" else 5
        assert trace["input_shape"] == [3, size, size] and trace["heatmap_shape"] == [64, 64]
        assert trace["people_per_image"] == 1
        assert trace["kept_spatial_tokens"] == (512 if variant == "gr_k50" else 1024)
        assert trace["block_inputs"] == [{"block": i, "tokens": (512 if variant == "gr_k50" and i > 11 else 1024)+special} for i in range(24)]
        lineage = {}
        if "reused_completed_report" in cell:
            prior = json.loads(referenced(cell["reused_completed_report"]))
            assert prior["request"] == cell["original_request"] == {**parent, "variant": variant}
            assert all(prior[k] == cell[k] for k in prior if k != "request")
            lineage = {"completed_parent_report_reused_exactly": True}
        if cell.get("prefix"):
            prefix = cell["prefix"]
            decoder = zlib.decompressobj(31)
            oldrows = [json.loads(line) for line in decoder.decompress(referenced(prefix)).split(b"\n")[:-1]]
            count = prefix["reused_rows"]
            assert count == trace["reused_prefix_queries"] == 10300 and count % 4 == 0
            assert len(oldrows) == prefix["complete_json_rows"] == 10303
            assert rows[:count] == oldrows[:count] and trace["new_queries"] == len(records)-count
            assert oldrows[count:] == rows[count:len(oldrows)]
            lineage = {"preserved_prefix_queries": count, "complete_parent_rows": len(oldrows),
                       "recomputed_overlap_queries": len(oldrows)-count,
                       "all_overlap_rows_exactly_equal": True, "parent_gzip_eof": decoder.eof}
        cells[variant] = {"metrics": recomputed, "prediction_sha256": cell["predictions"]["sha256"],
                          "query_gt_sha256": identities, "gzip_crc_and_length_valid": True,
                          "max_l2_recompute_error": max_error, "max_aggregate_error": max_aggregate_error,
                          "token_trace_matches": True, "lineage": lineage}

    log = (RUN/"provenance/evaluation.txt").read_text()
    final_relative = (RUN/"summary.json").relative_to(ROOT).as_posix()
    assert "Traceback" not in log and f"COMPLETE {server['repository']}/{final_relative}" in log
    final_entry = next(e for e in index["files"] if e["local"].endswith(f"{index['run_id']}/summary.json"))
    completed = datetime.fromtimestamp(final_entry["source_mtime_ns"]/1e9, timezone(timedelta(hours=8)))
    return {"format": "childplay_local_verification_v1", "passed": True,
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": manifest["run_id"], "completion_time_utc8": completed.isoformat(),
            "archive_manifest_sha256": digest(index_path.read_bytes()),
            "verifier_sha256": digest(Path(__file__).read_bytes()),
            "server_verification_sha256": digest(server_path.read_bytes()),
            "archived_files_checked": len(index["files"]), "archived_bytes": stored_bytes,
            "all_original_reference_hashes_match": True, "archived_frame_receipt_entries_match": len(payload["frames"]),
            "queries_per_variant": len(records), "total_predictions_checked": len(records)*len(VARIANTS),
            "query_gt_sha256": identities, "annotation_counts": payload["audit"]["counts"],
            "cells": cells,
            "scope": {"auc": "reaggregate saved per-query AUC; full heatmaps are not archived",
                      "l2": "independently recompute each L2 from native-grid prediction and GT, then reaggregate",
                      "weights_and_csv": "readonly server verification; no weights, images or videos downloaded",
                      "budget": "saved first-batch trace and original runtime per-batch budget assertions"}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify()
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"passed": result["passed"], "archived_files": result["archived_files_checked"],
                      "total_predictions": result["total_predictions_checked"],
                      "query_gt_sha256": result["query_gt_sha256"]}, indent=2))
