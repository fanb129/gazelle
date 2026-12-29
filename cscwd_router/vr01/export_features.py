"""Run only after authorization: frozen GR-02 C feature export on original 8560767."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from features import summaries, predict_fit


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def main(args):
    root=Path(args.source_root).resolve()
    os.chdir(root);sys.path.insert(0,str(root))
    import torch
    from gazelle.dataloader import GazeDataset
    from scripts.train_coverage_router import stack_predictions, unpack_batch
    from cscwd_router.code.data_prep.train_test import make_loader, query_identifier
    from cscwd_router.code.scripts.benchmark_router_dinov2 import gpu_snapshot
    from cscwd_router.code.stag.gazespot_evaluation import prepare, variant_model
    from cscwd_router.code.stag.gazespot_engine import evaluate
    from cscwd_router.code.stag.engine import seed_everything
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if head != '856076701ead8a744614418229f770dea80525fb':
        raise ValueError('use the retained original GR-L execution checkout 8560767')
    request,summary,payload=prepare(args)
    if request['router_checkpoint']['sha256'] != '6dd1befcf1b63cfd7fd3ffa6928ec8e11f32efa268cac8e941859310618bc739':
        raise ValueError('requires GR-02 C selected VAT checkpoint')
    output=Path(args.output_dir).resolve();output.mkdir(parents=True,exist_ok=False)
    seed_everything(0)
    # Original accuracy() inherits PyTorch backend defaults. Do not copy the
    # stricter TF32 flags from the separate efficiency benchmark into accuracy.
    model,transform=variant_model('vat',payload,request['dense_checkpoint']['path'],'c_k50')
    gpu_before=None
    if args.device=='cuda':
        if args.allow_shared_gpu:
            fields=('uuid','name','driver_version','pstate','temperature.gpu','memory.used','utilization.gpu')
            text=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
                '--query-gpu='+','.join(fields),'--format=csv,noheader,nounits'],text=True)
            gpu_before=dict(zip(fields,[v.strip() for v in next(csv.reader(text.splitlines()))]))
            gpu_before['compute_apps']=subprocess.check_output(['nvidia-smi','-i',os.environ['CUDA_VISIBLE_DEVICES'],
                '--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).strip().splitlines()
        else:gpu_before=gpu_snapshot()
    model.to(args.device)

    def extra(output):
        heatmaps,scores=stack_predictions(output)
        routing=output['routing']
        maps=heatmaps.float().cpu().numpy()
        support=routing.support_probs.float().cpu().numpy()
        masks=routing.image_hard_masks.cpu().numpy()
        mapping=routing.person_to_image.cpu().tolist()
        score_values=scores.float().cpu().tolist()
        return [dict(inout_score=score_values[i],**summaries(h,s,masks[mapping[i]]))
                for i,(h,s) in enumerate(zip(maps,support))]

    class Capture(torch.nn.Module):
        def __init__(self,base,split,total):
            super().__init__();self.base=base;self.rows=[]
            self.split=split;self.total=total;self.started=time.monotonic()
        @property
        def router(self):return self.base.router
        def forward(self,inputs):
            result=self.base(inputs)
            self.rows.extend(extra(result))
            if len(self.rows)%200==0:
                print(f'FEATURES split={self.split} queries={len(self.rows)}/{self.total} '
                      f'elapsed_s={time.monotonic()-self.started:.1f}',flush=True)
            return result

    report=dict(request=request,base_git_head=head,exporter_sha256=digest(__file__),
                feature_code_sha256=digest(Path(__file__).with_name('features.py')),
                precision='fp32',augment=False,train_rate=args.train_rate,test_rate=1,
                batch_size=args.batch_size,workers=args.workers,
                backend=dict(cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                    cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                    cudnn_benchmark=torch.backends.cudnn.benchmark,
                    cudnn_deterministic=torch.backends.cudnn.deterministic,
                    float32_matmul_precision=torch.get_float32_matmul_precision()),
                partial=args.max_queries>0,environment=dict(torch=str(torch.__version__),
                cuda=torch.version.cuda,device=args.device,cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                gpu_before=gpu_before,shared_gpu_allowed=args.allow_shared_gpu),
                splits={})
    first_inputs=None;first_input_keys=None
    splits=[] if args.timing_only else [('train',args.train_rate),('test',1)]
    for split,rate in splits:
        dataset=GazeDataset('videoattentiontarget',args.data_path,split,transform,in_frame_only=False,
                            sample_rate=rate,augment=False,return_heatmap=False)
        if args.max_queries:dataset.data_idxs=dataset.data_idxs[:args.max_queries]
        loader=make_loader(dataset,args.batch_size,args.workers,training=False)
        if first_inputs is None:
            first_inputs=unpack_batch(next(iter(loader)),args.device,training=False)[0]
            first_input_keys=[dict(split=split,**query_identifier(dataset,i)) for i in range(min(args.batch_size,len(dataset)))]
        captured=Capture(model,split,len(dataset)).eval()
        base_path=output/f'{split}_base.jsonl.gz'
        started=time.perf_counter()
        metrics=evaluate(captured,loader,args.device,dataset='vat',keep_ratio=.5,rows_path=base_path)
        final_path=output/f'{split}_features.jsonl.gz'
        with gzip.open(base_path,'rt') as source,gzip.open(final_path,'wt') as target:
            n=0
            for n,line in enumerate(source,1):
                row=json.loads(line);row.update(captured.rows[n-1]);target.write(json.dumps(row,allow_nan=False)+'\n')
        if n != len(captured.rows):raise ValueError('feature/query alignment differs')
        report['splits'][split]=dict(rows=n,metrics=metrics,seconds=time.perf_counter()-started,
                                   path=str(final_path),sha256=digest(final_path),base_sha256=digest(base_path))
        print(json.dumps(report['splits'][split]),flush=True)
    if args.timing_iters:
        if first_inputs is None:
            dataset=GazeDataset('videoattentiontarget',args.data_path,'test',transform,
                in_frame_only=False,sample_rate=1,augment=False,return_heatmap=False)
            loader=make_loader(dataset,args.batch_size,args.workers,training=False)
            first_inputs=unpack_batch(next(iter(loader)),args.device,training=False)[0]
            first_input_keys=[dict(split='test',**query_identifier(dataset,i)) for i in range(args.batch_size)]
        fitted=json.loads(Path(args.fit_report).read_text())['fits'][args.method] if args.fit_report else None
        def synchronize():
            if args.device=='cuda':torch.cuda.synchronize()
        def full_extra(out):
            rows=extra(out)
            return predict_fit(rows,fitted) if fitted is not None else rows
        measurements={};before=gpu_snapshot() if args.device=='cuda' else None
        order=('base','features') if args.timing_order=='base-first' else ('features','base')
        with torch.inference_mode():
            for mode in order:
                measurements[mode]=[]
                for _ in range(args.repeats):
                    if args.device=='cuda':gpu_snapshot()
                    for _ in range(args.warmup):
                        out=model(first_inputs)
                        if mode=='features':full_extra(out)
                    samples=[]
                    for _ in range(args.timing_iters):
                        synchronize();t=time.perf_counter();out=model(first_inputs)
                        if mode=='features':full_extra(out)
                        synchronize();samples.append((time.perf_counter()-t)*1000)
                    measurements[mode].append(samples)
        # This includes device-to-host feature copies and numpy extraction, excludes file I/O.
        report['timing']=dict(batch_size=args.batch_size,people_per_image=1,
            input_queries=first_input_keys,gpu_before=before,gpu_after=gpu_snapshot() if args.device=='cuda' else None,
            samples_ms=measurements,precision='fp32',order=args.timing_order,
            method=args.method if fitted else None,fit_report_sha256=digest(args.fit_report) if fitted else None,
            scope='forward plus CPU feature extraction including D2H and optional fitted reliability decision; no file I/O, preprocessing or H2D',
            limitation='repeat both orders; estimator included only when fit_report is supplied; forward timing is not end-to-end latency')
    (output/'export_manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',required=True);p.add_argument('--preflight',required=True)
    p.add_argument('--source-summary',required=True);p.add_argument('--data-path',required=True)
    p.add_argument('--output-dir',required=True);p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--train-rate',type=int,choices=(1,6),default=6)
    p.add_argument('--allow-shared-gpu',action='store_true')
    p.add_argument('--max-queries',type=int,default=0)
    p.add_argument('--timing-iters',type=int,default=0);p.add_argument('--warmup',type=int,default=50)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--timing-only',action='store_true');p.add_argument('--fit-report')
    p.add_argument('--method',choices=('B3','B4','B5'),default='B4')
    p.add_argument('--timing-order',choices=('base-first','features-first'),default='base-first')
    args=p.parse_args()
    if args.timing_only and (not args.fit_report or args.timing_iters<1):
        p.error('timing-only requires --fit-report and --timing-iters')
    main(args)
