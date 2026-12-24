#!/usr/bin/env python3
"""Root GPU guardian; benchmarks run as the named unprivileged account.

Standalone stdlib-only launcher, compatible with system Python 3.8. Install it
outside the frozen experiment checkout. No sudo/password handling in this file.
"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import re
import signal
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


SMI = "/usr/bin/nvidia-smi"
SAFE_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"}
STATE_ROOT = Path("/run/gazespot-gpu-watch")
STOP = False


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def identity(name):
    account = pwd.getpwnam(name)
    if account.pw_uid == 0:
        raise ValueError("The experiment account must not be root")
    return account


def demote(account):
    def apply():
        os.initgroups(account.pw_name, account.pw_gid)
        os.setgid(account.pw_gid)
        os.setuid(account.pw_uid)
    return apply if os.geteuid() == 0 else None


def user_env(account, gpu, additions):
    env = dict(SAFE_ENV, HOME=account.pw_dir, USER=account.pw_name,
               LOGNAME=account.pw_name, CUDA_VISIBLE_DEVICES=gpu)
    env.update(additions)
    return env


def load_plan(path, account, expected_sha=None):
    # Root reads only a bounded, regular plan owned by the experiment account.
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != account.pw_uid:
            raise ValueError("Plan must be a regular file owned by --run-as")
        raw = stream.read(256 * 1024 + 1)
    if len(raw) > 256 * 1024:
        raise ValueError("Plan exceeds 256 KiB")
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha and sha != expected_sha:
        raise ValueError("Plan changed after the guardian started")
    plan = json.loads(raw)
    if plan.get("format") != "gazespot_gpu_watch_v1":
        raise ValueError("Unsupported plan format")
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", plan.get("gpu_uuid", "")):
        raise ValueError("A complete physical GPU UUID is required")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", plan.get("measurement_id", "")):
        raise ValueError("Invalid measurement_id")
    if not Path(plan["cwd"]).is_absolute():
        raise ValueError("cwd must be absolute")
    if not re.fullmatch(r"[0-9a-f]{40}", plan["expected_git_head"]):
        raise ValueError("expected_git_head must be a full commit SHA")
    if set(plan.get("env", {})) - {"OMP_NUM_THREADS", "PYTHONUNBUFFERED"}:
        raise ValueError("Only explicit experiment thread/logging variables are allowed")
    jobs = plan.get("jobs", [])
    if not 1 <= len(jobs) <= 32:
        raise ValueError("Plan must contain 1..32 jobs")
    outputs = []
    for job in jobs:
        argv = job.get("argv", [])
        if not argv or not all(isinstance(x, str) and x and "\0" not in x for x in argv):
            raise ValueError("Each command must be a nonempty argv list, never a shell string")
        if not Path(argv[0]).is_absolute() or not job.get("outputs"):
            raise ValueError("Use an absolute executable and declared outputs")
        if not 1 <= job.get("timeout_seconds", 1800) <= 86400:
            raise ValueError("Invalid job timeout")
        for output in job["outputs"]:
            if not Path(output).is_absolute():
                raise ValueError("Output paths must be absolute")
            outputs.append(output)
    if len(outputs) != len(set(outputs)):
        raise ValueError("Duplicate output paths")
    return plan, sha


def verify_files(plan, start=0):
    # Executed as the experiment user, never as root (including git/config).
    head = subprocess.check_output(["/usr/bin/git", "rev-parse", "HEAD"],
                                   cwd=plan["cwd"], text=True).strip()
    status = subprocess.check_output(
        ["/usr/bin/git", "status", "--porcelain", "--untracked-files=no"],
        cwd=plan["cwd"], text=True).strip()
    if head != plan["expected_git_head"] or status:
        raise ValueError("Frozen execution checkout HEAD/tracked files changed")
    for item in plan["references"]:
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Reference SHA differs: " + item["path"])
    native = hashlib.sha256()
    for path in sorted(Path(plan["native_tree"]["path"]).rglob("*.py")):
        native.update(str(path.relative_to(plan["cwd"])).encode() + b"\0" + path.read_bytes())
    if native.hexdigest() != plan["native_tree"]["sha256"]:
        raise ValueError("Native DINOv3 source tree changed")
    for job in plan["jobs"][start:]:
        for output in job["outputs"]:
            if Path(output).exists() or Path(output).is_symlink():
                raise FileExistsError("Refusing to overwrite output: " + output)


def validate_output(plan, index):
    job = plan["jobs"][index]
    refs = []
    for output in job["outputs"]:
        value = json.loads(Path(output).read_text())
        if value["request"] != job["expected_request"]:
            raise ValueError("Completed timing request differs from the frozen plan")
        if value["environment"]["gpu_uuid"] != plan["gpu_uuid"]:
            raise ValueError("Timing used a different physical GPU")
        if list(value["results"]) != job["variant_order"]:
            raise ValueError("Variant order differs")
        for cell in value["results"].values():
            repeats = cell["timing"]["repeats"]
            if len(repeats) != 5 or any(len(r["latency_samples_ms"]) != 200 for r in repeats):
                raise ValueError("Incomplete raw timing samples")
        refs.append({"path": output, "sha256": digest(output)})
    return refs


def mode_number(value):
    normalized = re.sub(r"[^a-z0-9]", "", value.lower())
    modes = {"default": 0, "0": 0, "exclusiveprocess": 3, "3": 3,
             "prohibited": 2, "2": 2, "exclusivethread": 1, "1": 1}
    if normalized not in modes:
        raise ValueError("Unknown compute mode: " + value)
    return modes[normalized]


class Nvidia:
    def __init__(self, gpu):
        self.gpu = gpu

    def call(self, args):
        result = subprocess.run([SMI, "-i", self.gpu] + args, env=SAFE_ENV,
                                text=True, capture_output=True, timeout=20)
        if result.returncode:
            raise RuntimeError("nvidia-smi failed: " + (result.stderr + result.stdout).strip())
        return result.stdout

    def snapshot(self):
        rows = list(csv.reader(self.call([
            "--query-gpu=index,uuid,compute_mode,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits"]).splitlines()))
        if len(rows) != 1 or len(rows[0]) != 5:
            raise ValueError("Expected exactly one physical GPU")
        index, uuid, mode, memory, utilization = [x.strip() for x in rows[0]]
        if uuid != self.gpu:
            raise ValueError("GPU UUID mismatch")
        pids = []
        for line in self.call(["--query-compute-apps=pid", "--format=csv,noheader,nounits"]).splitlines():
            if line.strip():
                if not line.strip().isdigit():
                    raise ValueError("Unknown GPU process query result")
                pids.append(int(line.strip()))
        return {"index": int(index), "uuid": uuid, "mode": mode_number(mode),
                "memory_mib": int(memory), "utilization": int(utilization), "pids": pids}

    def set_mode(self, value):
        self.call(["-c", str(value)])

    def graphics(self):
        root = ET.fromstring(self.call(["-q", "-x"]))
        gpu = root.find("gpu")
        if gpu is None or gpu.findtext("uuid") != self.gpu or gpu.find("processes") is None:
            raise ValueError("Cannot verify graphics baseline for selected GPU")
        return [{"pid": int(p.findtext("pid")), "type": p.findtext("type"),
                 "name": p.findtext("process_name"), "used_memory": p.findtext("used_memory")}
                for p in gpu.findall("processes/process_info") if "G" in p.findtext("type", "")]


def is_idle(snapshot):
    return not snapshot["pids"] and snapshot["memory_mib"] <= 64 and snapshot["utilization"] <= 5


def same_group(pid, group):
    try:
        return os.getpgid(pid) == group
    except ProcessLookupError:
        return False


def stop_child(process):
    # Only our new process group; never signal foreign GPU processes.
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


class Runner:
    def __init__(self, plan, backend, precheck, aftercheck, spawn, emit,
                 poll=10, stable=3, guard=5, max_wait=86400, sleeper=time.sleep):
        self.plan, self.backend = plan, backend
        self.precheck, self.aftercheck, self.spawn, self.emit = precheck, aftercheck, spawn, emit
        self.poll, self.stable, self.guard, self.max_wait = poll, stable, guard, max_wait
        self.sleep = sleeper
        self.child = None
        self.old_mode = None
        self.mode_attempted = False

    def wait_idle(self, deadline):
        count, logged = 0, 0
        while True:
            if STOP:
                raise InterruptedError("Guardian received a stop signal")
            if time.monotonic() > deadline:
                raise TimeoutError("GPU idle wait expired")
            snapshot = self.backend.snapshot()
            if snapshot["mode"] not in (0, 3):
                raise RuntimeError("Unsupported/admin-controlled compute mode; refusing to change it")
            if self.mode_attempted and snapshot["mode"] != 3:
                raise RuntimeError("Compute mode changed while the guardian owned the setting")
            count = count + 1 if is_idle(snapshot) else 0
            if count >= self.stable:
                return snapshot
            if time.monotonic() - logged >= 60 or not logged:
                self.emit("waiting", snapshot=snapshot, idle_samples=count)
                logged = time.monotonic()
            self.sleep(self.poll)

    def run(self):
        deadline = time.monotonic() + self.max_wait
        completed = []
        try:
            for index, job in enumerate(self.plan["jobs"]):
                self.precheck(index)
                snapshot = self.wait_idle(deadline)
                if self.old_mode is None:
                    self.old_mode = snapshot["mode"]
                    self.emit("mode_before", original_mode=self.old_mode, snapshot=snapshot)
                    self.mode_attempted = True
                    if self.old_mode != 3:
                        self.backend.set_mode(3)
                    confirmed = self.backend.snapshot()
                    if confirmed["mode"] != 3:
                        raise RuntimeError("EXCLUSIVE_PROCESS was not enabled; experiment not launched")
                    self.emit("exclusive_enabled", snapshot=confirmed)
                # Recheck after the mode change. A competitor winning a gap is
                # allowed to finish; it is never killed or measured alongside us.
                self.wait_idle(deadline)
                if STOP:
                    raise InterruptedError("Guardian received a stop signal")
                self.emit("launching", job_index=index, argv=job["argv"])
                self.child = self.spawn(job)
                self.emit("running", job_index=index, child_pid=self.child.pid)
                started = time.monotonic()
                while self.child.poll() is None:
                    if STOP:
                        raise InterruptedError("Guardian received a stop signal")
                    if time.monotonic() - started > job.get("timeout_seconds", 1800):
                        raise TimeoutError("Experiment process timeout")
                    state = self.backend.snapshot()
                    if state["mode"] != 3 or any(not same_group(p, self.child.pid) for p in state["pids"]):
                        raise RuntimeError("GPU mode/process conflict; aborting only our experiment")
                    self.sleep(self.guard)
                code = self.child.wait()
                if code:
                    raise RuntimeError("Experiment exited with status " + str(code))
                remaining = self.backend.snapshot()
                if remaining["mode"] != 3:
                    raise RuntimeError("GPU compute mode changed at experiment completion; output needs review")
                if any(same_group(p, self.child.pid) for p in remaining["pids"]):
                    raise RuntimeError("Experiment left a CUDA child running after its main process exited")
                self.child = None
                artifacts = self.aftercheck(index)
                completed.append({"job": job["name"], "artifacts": artifacts})
                self.emit("job_complete", job_index=index, artifacts=artifacts)
            return completed
        finally:
            stop_child(self.child)
            self.child = None
            if self.mode_attempted and self.old_mode != 3:
                current = self.backend.snapshot()
                if current["mode"] == 3:
                    self.backend.set_mode(self.old_mode)
                    if self.backend.snapshot()["mode"] != self.old_mode:
                        raise RuntimeError("Could not restore original compute mode; admin recovery required")
                    self.emit("mode_restored", restored_mode=self.old_mode)
                elif current["mode"] != self.old_mode:
                    raise RuntimeError("Compute mode changed externally; refusing to overwrite admin state")


def trusted(path):
    path = Path(path).resolve()
    for item in [path] + list(path.parents):
        st = item.stat()
        if st.st_uid != 0 or st.st_mode & 0o022:
            raise PermissionError("Privileged executable/path must be root-owned and not group/world writable: " + str(item))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Unprivileged read-only plan/source/GPU check")
    action.add_argument("--watch", action="store_true", help="Root monitor; experiment is demoted to --run-as")
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--run-as", required=True)
    parser.add_argument("--expected-plan-sha")
    parser.add_argument("--job-index", type=int, default=0)
    parser.add_argument("--after-job", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--guard-seconds", type=float, default=5)
    parser.add_argument("--stable-samples", type=int, default=3)
    parser.add_argument("--max-wait-seconds", type=float, default=86400)
    args = parser.parse_args(argv)
    counts = (args.poll_seconds, args.guard_seconds, args.max_wait_seconds)
    if not all(math.isfinite(x) and x > 0 for x in counts) or args.stable_samples < 1:
        parser.error("Poll/guard/wait limits and stable sample count must be positive")
    account = identity(args.run_as)
    plan, plan_sha = load_plan(args.plan, account, args.expected_plan_sha)
    if not 0 <= args.job_index < len(plan["jobs"]):
        raise ValueError("Invalid job index")
    backend = Nvidia(plan["gpu_uuid"])
    if args.check:
        if os.geteuid() != account.pw_uid:
            raise PermissionError("Run --check directly as the experiment account, not root")
        if args.after_job:
            result = {"valid": True, "artifacts": validate_output(plan, args.job_index)}
        else:
            verify_files(plan, args.job_index)
            result = {"valid": True, "plan_sha256": plan_sha, "gpu": backend.snapshot(),
                      "graphics_baseline": backend.graphics(),
                      "exclusive_support_verified": False, "note": "No mode change or experiment launch in --check"}
        print(json.dumps(result), flush=True)
        return 0
    if os.geteuid() != 0:
        raise PermissionError("--watch needs sudo; enter the password only in your own terminal")
    trusted(__file__)
    trusted(SMI)
    STATE_ROOT.mkdir(mode=0o755, exist_ok=True)
    trusted(STATE_ROOT)
    lockpath = STATE_ROOT / (plan["gpu_uuid"] + ".lock")
    lockfd = os.open(str(lockpath), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(lockfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        directory = STATE_ROOT / plan["measurement_id"]
        directory.mkdir(mode=0o750)  # Refuse an existing measurement/state directory.
        os.chown(str(directory), 0, account.pw_gid)
        report = {"format": "gazespot_gpu_watch_state_v1", "started_at_utc": utc(),
                  "plan_sha256": plan_sha, "guardian_pid": os.getpid(), "gpu_uuid": plan["gpu_uuid"],
                  "run_as": account.pw_name, "measurement_id": plan["measurement_id"], "completed": False,
                  "guardian_sha256": digest(__file__), "completed_jobs": []}

        def emit(phase, **values):
            event = dict(timestamp_utc=utc(), phase=phase, **values)
            print(json.dumps(event), flush=True)
            report.update(last_event=event)
            if phase == "mode_before":
                report["original_compute_mode"] = values["original_mode"]
            elif phase == "exclusive_enabled":
                report["exclusive_enabled"] = True
            elif phase == "mode_restored":
                report["restored_compute_mode"] = values["restored_mode"]
            elif phase == "job_complete":
                report["completed_jobs"].append(event)
            elif phase == "plan_verified":
                report["graphics_baseline"] = values["graphics_baseline"]
            temporary = directory / "state.tmp"
            fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o640)
            with os.fdopen(fd, "w") as stream:
                os.fchown(stream.fileno(), 0, account.pw_gid)
                json.dump(report, stream, indent=2); stream.write("\n")
            os.replace(str(temporary), str(directory / "state.json"))

        env = user_env(account, plan["gpu_uuid"], plan.get("env", {}))

        def checked(index, after=False):
            if digest(__file__) != report["guardian_sha256"]:
                raise ValueError("Installed guardian source changed after startup")
            command = ["/usr/bin/python3", "-I", str(Path(__file__).resolve()), "--check",
                       "--plan", str(args.plan.resolve()), "--run-as", account.pw_name,
                       "--expected-plan-sha", plan_sha, "--job-index", str(index)]
            if after:
                command.append("--after-job")
            result = subprocess.run(command, env=env, preexec_fn=demote(account),
                                    text=True, capture_output=True, timeout=180)
            if result.returncode:
                raise RuntimeError("Unprivileged plan/output check failed: " + result.stderr[-2000:])
            return json.loads(result.stdout)

        def spawn(job):
            return subprocess.Popen(job["argv"], cwd=plan["cwd"], env=env,
                                    preexec_fn=demote(account), start_new_session=True)

        def precheck(index):
            result = checked(index)
            emit("plan_verified", job_index=index, snapshot=result["gpu"],
                 graphics_baseline=result["graphics_baseline"])

        def stop_signal(signum, _frame):
            global STOP
            STOP = True

        signal.signal(signal.SIGTERM, stop_signal)
        signal.signal(signal.SIGINT, stop_signal)
        try:
            emit("started", state_path=str(directory / "state.json"))
            runner = Runner(plan, backend, precheck,
                            lambda i: checked(i, True)["artifacts"], spawn, emit,
                            args.poll_seconds, args.stable_samples, args.guard_seconds, args.max_wait_seconds)
            report["jobs"] = runner.run()
            report["completed"] = True
            emit("complete")
            return 0
        except Exception as exc:
            report["error"] = str(exc)
            emit("failed", error=str(exc))
            return 1
    finally:
        os.close(lockfd)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print("GPU guardian error: " + str(error), file=sys.stderr, flush=True)
        sys.exit(1)
