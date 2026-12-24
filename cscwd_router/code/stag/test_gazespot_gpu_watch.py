"""CPU-only guardian failure/lifecycle checks; never uses CUDA, sudo or nvidia-smi."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/gazespot_gpu_watch.py"
SPEC = importlib.util.spec_from_file_location("tested_gpu_watch", SCRIPT)
watch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watch)
GPU = "GPU-685a94d3-6485-ef42-c5a5-63d112b04098"


class Backend:
    def __init__(self, mode=0, busy=0, failure=None):
        self.mode, self.busy, self.failure = mode, busy, failure
        self.set_calls, self.probes = [], 0
        self.running, self.foreign, self.changed = False, False, False
        self.process, self.changed_after_exit = None, False

    def snapshot(self):
        self.probes += 1
        busy = self.busy > 0
        self.busy = max(0, self.busy - 1)
        mode = 0 if self.running and self.changed else self.mode
        if self.changed_after_exit and self.process is not None and self.process.poll() is not None:
            mode = 0
        pids = [os.getpid()] if busy or self.running and self.foreign else []
        return {"index": 2, "uuid": GPU, "mode": mode, "pids": pids,
                "memory_mib": 4096 if busy else 2, "utilization": 99 if busy else 0}

    def set_mode(self, value):
        self.set_calls.append(value)
        if value == 3 and self.failure == "unsupported":
            raise RuntimeError("not supported")
        if value == 3 and self.failure == "silent":
            return
        self.mode = value


class GuardianTests(unittest.TestCase):
    def setUp(self):
        watch.STOP = False
        self.children = []
        self.addCleanup(lambda: setattr(watch, "STOP", False))
        self.addCleanup(self.cleanup)

    def cleanup(self):
        for child in self.children:
            if child.poll() is None:
                watch.stop_child(child)

    def runner(self, backend=None, jobs=1, duration=.03, after=None):
        backend = backend or Backend()
        events, checks = [], []
        plan = {"jobs": [{"name": str(i), "argv": [sys.executable, "-c", "pass"],
                          "timeout_seconds": 2} for i in range(jobs)]}

        def spawn(_job):
            # Real CPU child/session to verify owned-group cleanup behavior.
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%r)" % duration],
                                     start_new_session=True)
            self.children.append(child)
            backend.process = child
            backend.running = True
            return child

        def finished(index):
            backend.running = False
            checks.append(("after", index))
            if after:
                after(index)
            return [{"path": "cpu-test-only", "sha256": "test"}]

        value = watch.Runner(plan, backend, lambda i: checks.append(("before", i)),
                             finished, spawn, lambda p, **v: events.append((p, v)),
                             poll=.001, stable=3, guard=.003, max_wait=2)
        return value, backend, events, checks

    def test_busy_gpu_waits_then_runs_separate_jobs_and_restores(self):
        value, backend, events, checks = self.runner(Backend(busy=4), jobs=2)
        result = value.run()
        self.assertEqual(len(result), 2)
        self.assertEqual(backend.set_calls, [3, 0])
        self.assertEqual(checks, [("before", 0), ("after", 0), ("before", 1), ("after", 1)])
        self.assertEqual(len({p.pid for p in self.children}), 2)
        self.assertTrue(any(p == "waiting" and v["snapshot"]["pids"] for p, v in events))

    def test_existing_exclusive_mode_is_preserved(self):
        value, backend, _, _ = self.runner(Backend(mode=3))
        value.run()
        self.assertEqual(backend.set_calls, [])
        self.assertEqual(backend.mode, 3)

    def test_unsupported_exclusive_never_launches(self):
        value, backend, _, _ = self.runner(Backend(failure="unsupported"))
        with self.assertRaisesRegex(RuntimeError, "not supported"):
            value.run()
        self.assertEqual(self.children, [])
        self.assertEqual(backend.mode, 0)

    def test_silent_mode_failure_never_launches(self):
        value, backend, _, _ = self.runner(Backend(failure="silent"))
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            value.run()
        self.assertEqual(self.children, [])

    def test_foreign_process_aborts_only_owned_child_and_restores(self):
        backend = Backend(); backend.foreign = True
        value, _, _, _ = self.runner(backend, duration=10)
        with self.assertRaisesRegex(RuntimeError, "conflict"):
            value.run()
        self.assertIsNotNone(self.children[0].poll())
        os.kill(os.getpid(), 0)  # Foreign PID was our test process and remains alive.
        self.assertEqual(backend.mode, 0)

    def test_admin_mode_change_is_not_overwritten(self):
        backend = Backend(); backend.changed = True
        value, _, _, _ = self.runner(backend, duration=10)
        with self.assertRaisesRegex(RuntimeError, "conflict"):
            value.run()
        self.assertEqual(backend.set_calls, [3])
        self.assertIsNotNone(self.children[0].poll())

    def test_output_validation_failure_restores_mode(self):
        def fail(_index):
            raise ValueError("bad output")
        value, backend, _, _ = self.runner(after=fail)
        with self.assertRaisesRegex(ValueError, "bad output"):
            value.run()
        self.assertEqual(backend.mode, 0)

    def test_mode_change_at_child_exit_is_not_accepted_as_success(self):
        backend = Backend(); backend.changed_after_exit = True
        value, _, _, checks = self.runner(backend)
        with self.assertRaisesRegex(RuntimeError, "at experiment completion"):
            value.run()
        self.assertEqual(checks, [("before", 0)])
        self.assertEqual(backend.set_calls, [3])

    def test_stop_before_launch_does_not_change_mode(self):
        value, backend, _, _ = self.runner()
        watch.STOP = True
        with self.assertRaises(InterruptedError):
            value.run()
        self.assertEqual(self.children, [])
        self.assertEqual(backend.set_calls, [])

    def test_root_child_demotion_order(self):
        account = pwd.getpwuid(os.getuid())
        with patch.object(watch.os, "geteuid", return_value=0), \
             patch.object(watch.os, "initgroups") as groups, \
             patch.object(watch.os, "setgid") as gid, patch.object(watch.os, "setuid") as uid:
            calls = []
            groups.side_effect = lambda *_: calls.append("groups")
            gid.side_effect = lambda *_: calls.append("gid")
            uid.side_effect = lambda *_: calls.append("uid")
            watch.demote(account)()
            self.assertEqual(calls, ["groups", "gid", "uid"])

    def test_gpu_query_rejects_wrong_uuid_and_unknown_metrics(self):
        backend = watch.Nvidia(GPU)
        with patch.object(backend, "call", side_effect=["2,GPU-wrong,Default,2,0\n"]):
            with self.assertRaisesRegex(ValueError, "UUID mismatch"):
                backend.snapshot()
        with patch.object(backend, "call", side_effect=["2,%s,Default,N/A,0\n" % GPU, ""]):
            with self.assertRaises(ValueError):
                backend.snapshot()

    def test_gpu_query_rejects_unknown_process_result(self):
        backend = watch.Nvidia(GPU)
        with patch.object(backend, "call", side_effect=["2,%s,Default,2,0\n" % GPU, "Not Supported\n"]):
            with self.assertRaisesRegex(ValueError, "process query"):
                backend.snapshot()

    def test_graphics_baseline_is_recorded_separately_from_compute(self):
        backend = watch.Nvidia(GPU)
        xml = ("<nvidia_smi_log><gpu><uuid>%s</uuid><processes>"
               "<process_info><pid>123</pid><type>G</type><process_name>Xorg</process_name>"
               "<used_memory>4 MiB</used_memory></process_info>"
               "<process_info><pid>456</pid><type>C</type></process_info>"
               "</processes></gpu></nvidia_smi_log>") % GPU
        with patch.object(backend, "call", return_value=xml):
            self.assertEqual(backend.graphics(), [{"pid": 123, "type": "G", "name": "Xorg", "used_memory": "4 MiB"}])

    def test_missing_graphics_process_query_is_not_silently_ignored(self):
        backend = watch.Nvidia(GPU)
        with patch.object(backend, "call", return_value="<nvidia_smi_log/>"):
            with self.assertRaisesRegex(ValueError, "graphics baseline"):
                backend.graphics()

    def test_plan_symlink_and_changed_bytes_rejected(self):
        account = pwd.getpwuid(os.getuid())
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "plan.json"; p.write_text("{}")
            link = Path(folder) / "link.json"; link.symlink_to(p)
            with self.assertRaises(OSError):
                watch.load_plan(link, account)
            with self.assertRaisesRegex(ValueError, "Plan changed"):
                watch.load_plan(p, account, "0" * 64)

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "out.json"; p.write_text("original")
            plan = {"cwd": folder, "expected_git_head": "a" * 40, "references": [],
                    "native_tree": {"path": folder, "sha256": hashlib.sha256(b"").hexdigest()},
                    "jobs": [{"outputs": [str(p)]}]}
            with patch.object(watch.subprocess, "check_output", side_effect=["a" * 40 + "\n", ""]):
                with self.assertRaises(FileExistsError):
                    watch.verify_files(plan)
            self.assertEqual(p.read_text(), "original")


if __name__ == "__main__":
    unittest.main()
