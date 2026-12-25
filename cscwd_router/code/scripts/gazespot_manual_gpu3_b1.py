#!/usr/bin/env python3
"""One-shot manual GF B1 launch after cancelling the old root GPU2 guardian."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


INSTALLED = Path('/usr/local/bin/gazespot_gpu_watch_v1.py')
STATE = Path('/run/gazespot-gpu-watch/20261224_vitb_gf_b1_gpu2_recheck1/state.json')
OLD_PLAN = '/home/fb/src/paper/gazelle_gpu_watch/20261224_v1/plan.json'
OLD_GPU = 'GPU-685a94d3-6485-ef42-c5a5-63d112b04098'
GPU3 = 'GPU-87edac17-70b3-879d-62d4-826791c67e44'


def emit(event, **values):
    print(json.dumps(dict(event=event, **values)), flush=True)


def process_running(pid):
    path = Path('/proc/%d/stat' % pid)
    if not path.exists():
        return False
    try:
        return path.read_text().rsplit(') ', 1)[1].split()[0] != 'Z'
    except FileNotFoundError:
        return False


def stop_old_guardian(guard):
    state = json.loads(STATE.read_text())
    if state['measurement_id'] != '20261224_vitb_gf_b1_gpu2_recheck1' or state['gpu_uuid'] != OLD_GPU:
        raise ValueError('Unexpected root guardian identity')
    pid = int(state['guardian_pid'])
    if process_running(pid):
        argv = [x.decode() for x in Path('/proc/%d/cmdline' % pid).read_bytes().split(b'\0') if x]
        if str(INSTALLED) not in argv or OLD_PLAN not in argv or '--watch' not in argv:
            raise ValueError('PID no longer belongs to the cancelled guardian; refusing to signal it')
        emit('stopping_old_guardian', pid=pid)
        subprocess.run(['sudo', '-n', '/bin/kill', '-TERM', str(pid)], check=True)
        deadline = time.monotonic() + 90
        while process_running(pid):
            if time.monotonic() > deadline:
                raise TimeoutError('Guardian did not stop; GPU3 will not start')
            time.sleep(.5)
    if guard.Nvidia(OLD_GPU).snapshot()['mode'] != 0:
        raise RuntimeError('GPU2 is not in Default mode after cancellation; inspect before continuing')
    if INSTALLED.exists():
        actual = hashlib.sha256(INSTALLED.read_bytes()).hexdigest()
        if actual != state['guardian_sha256']:
            raise ValueError('Installed guardian changed; refusing to remove an unknown file')
        processes = subprocess.check_output(['ps', '-eo', 'pid,args'], text=True).splitlines()
        if any(str(INSTALLED) in line and '--watch' in line and OLD_PLAN not in line for line in processes):
            raise RuntimeError('Another queue uses the installed guardian; preserve it for review')
        subprocess.run(['sudo', '-n', '/bin/rm', '--', str(INSTALLED)], check=True)
    old = json.loads(Path(OLD_PLAN).with_name('plan.cancelled_20261225.json').read_text())
    for job in old['jobs']:
        for name in job['outputs']:
            path = Path(name)
            if path.is_dir() and not path.is_symlink():
                path.rmdir()  # Only remove empty cancellation fences, never real data.
    emit('old_guardian_cleared', pid=pid, installed_program_removed=not INSTALLED.exists(),
         original_measurements_preserved=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--check', action='store_true')
    action.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path, default=Path(__file__).with_name('plan.json'))
    args = parser.parse_args()
    if os.geteuid() == 0:
        raise PermissionError('Run this one-shot launcher as fb; only fixed cleanup commands use sudo')
    plan = json.loads(args.plan.read_text())
    library = Path(plan['guardian_library']['path'])
    if hashlib.sha256(library.read_bytes()).hexdigest() != plan['guardian_library']['sha256']:
        raise ValueError('Read-only verification library changed')
    spec = importlib.util.spec_from_file_location('readonly_gpu_helpers', str(library))
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    if plan['gpu_uuid'] != GPU3 or not plan['manual_launch_only']:
        raise ValueError('This launcher only runs the explicit GPU3 manual plan')
    if args.run:
        stop_old_guardian(guard)
    guard.verify_files(plan)
    snapshot = guard.Nvidia(GPU3).snapshot()
    if snapshot['index'] != 3 or not guard.is_idle(snapshot):
        raise RuntimeError('GPU3 is occupied; one-shot launch stops instead of waiting or sharing it')
    emit('manual_plan_verified', gpu=snapshot, check_only=args.check)
    if args.check:
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='3', OMP_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    for index, job in enumerate(plan['jobs']):
        guard.verify_files(plan, index)
        if not guard.is_idle(guard.Nvidia(GPU3).snapshot()):
            raise RuntimeError('GPU3 is no longer idle; remaining cell not launched')
        emit('launching', job=job['name'], argv=job['argv'])
        subprocess.run(job['argv'], cwd=plan['cwd'], env=env, check=True,
                       timeout=job.get('timeout_seconds', 1800))
        emit('job_complete', job=job['name'], artifacts=guard.validate_output(plan, index))
    emit('complete', note='One-shot queue finished; no monitor remains')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('Manual GPU3 launch stopped: ' + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)
