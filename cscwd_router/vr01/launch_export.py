"""Launch one authorized frozen export, retaining its PID, exact command and log."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main(args):
    root=Path('/home/fb/src/paper/gazelleV1_gazespot_vitl')
    artifacts=Path('/home/fb/src/paper/gazelleV1/experiments/vr01')
    output=artifacts/args.run_id
    log_path=artifacts/(args.run_id+'.log')
    launch_path=artifacts/(args.run_id+'_launch.json')
    if output.exists() or log_path.exists() or launch_path.exists():
        raise FileExistsError('use a new run_id')
    artifacts.mkdir(parents=True,exist_ok=True)
    tool=Path(args.tool).resolve()
    command=['/home/fb/anaconda3/envs/py310/bin/python','-B','-u',str(tool),
        '--source-root',str(root),'--preflight',str(root/'cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight.json'),
        '--source-summary',str(root/'cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/summary.json'),
        '--data-path','/newhome/fb/dataset/videoattentiontarget','--output-dir',str(output),
        '--batch-size','4','--workers','8','--allow-shared-gpu']
    env={**os.environ,'CUDA_VISIBLE_DEVICES':args.gpu,'OMP_NUM_THREADS':'4',
         'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'}
    with log_path.open('x') as log:
        process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,
                                 stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=process.pid,launched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                command=command,gpu=args.gpu,log=str(log_path),output=str(output),
                tool_sha256=hashlib.sha256(tool.read_bytes()).hexdigest(),
                launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    launch_path.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True);p.add_argument('--tool',required=True)
    p.add_argument('--gpu',default='GPU-9abd86a3-e5fb-bca1-4843-b29aefbfbd46')
    args=p.parse_args()
    if not args.run_id or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.run_id):
        p.error('run-id must contain only letters, digits, underscores or hyphens')
    main(args)
