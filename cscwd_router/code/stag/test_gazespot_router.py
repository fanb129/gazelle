"""Required integration checks; miniature native DINOv3 and generated inputs only."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from gazelle.routing.backbone import RoutedDinoV3Backbone
from cscwd_router.code.stag import gazespot_run as runner
from cscwd_router.code.stag import gazespot_model as models
from cscwd_router.code.stag.gazespot_preflight import compare_dense, token_trace
from cscwd_router.code.stag.gazespot_engine import configure_stage, support_forward, evaluate
from cscwd_router.code.stag.gazespot_audit import audit_rows, summarize_timings
from cscwd_router.code.scripts.train_gazespot_router import parse_args
from cscwd_router.code.stag.test_dinov3_train_test import TinyData
from cscwd_router.code.data_prep.train_test import make_loader

NATIVE = Path(__file__).resolve().parents[2] / 'results/local_artifacts_20261125/native_source/dinov3'
if not NATIVE.exists(): NATIVE = runner.ROOT / 'dinov3'
sys.path.insert(0, str(NATIVE))
from dinov3.models.vision_transformer import DinoVisionTransformer


class MiniBackbone(RoutedDinoV3Backbone):
    def __init__(self, _name=None):
        nn.Module.__init__(self)
        with torch.random.fork_rng():
            torch.manual_seed(817)
            self.model = DinoVisionTransformer(img_size=64, patch_size=16, embed_dim=32,
                depth=12, num_heads=4, ffn_ratio=2, n_storage_tokens=4, pos_embed_rope_dtype='fp32')
            self.model.init_weights()
        self.out_indices = [2, 5, 8, 11]
    def get_out_size(self, shape): return (4, 4)
    def get_transform(self, shape): return None


class MiniData(TinyData):
    def __init__(self, dataset, **kwargs):
        super().__init__(dataset, **kwargs)
        for i, row in enumerate(self.data):
            value=super().__getitem__(i)
            row['heads']=[{'inout':int(value[4]), 'gazex_norm':value[2], 'gazey_norm':value[3]}]
    def __getitem__(self, index):
        value = super().__getitem__(index)
        return (F.interpolate(value[0][None], (64,64), mode='bilinear')[0], *value[1:])


@pytest.fixture(autouse=True)
def miniature(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(models, 'GazeSpotBackbone', MiniBackbone)


def inputs():
    return {'images': torch.randn(2,3,64,64), 'bboxes': [[[.1,.1,.3,.3]], [[.5,.2,.7,.4]]]}


@pytest.mark.parametrize('dataset', ['gazefollow', 'vat'])
def test_strict_dense_task_load_and_k100_forward(tmp_path, dataset, record_property):
    torch.manual_seed(0)
    dense, _ = models.build_model(dataset, dense=True)
    routed, _ = models.build_model(dataset)
    routed.backbone.load_state_dict(dense.backbone.state_dict())
    path = tmp_path/'dense.pt'
    torch.save(runner.task_state(dense), path)
    report = models.load_dense(routed, path)
    assert report['router_reinitialized']
    consistency = compare_dense(dense, routed, inputs())
    record_property('consistency', json.dumps(consistency))
    assert max(consistency['max_absolute_errors'].values()) < 2e-5
    assert routed.use_ggsf and routed.use_sasa
    assert not any(p.requires_grad for p in routed.backbone.parameters())


def test_reject_raw_concat_missing_unexpected_and_shape(tmp_path):
    dense, _ = models.build_model('gazefollow', dense=True)
    state = runner.task_state(dense)
    for kind in ('raw', 'extra', 'shape'):
        bad = deepcopy(state)
        if kind == 'raw': bad = {k:v for k,v in bad.items() if not k.startswith(('ggsf.', 'sasa.'))}
        if kind == 'extra': bad['bogus'] = torch.zeros(1)
        if kind == 'shape': bad['linear.weight'] = bad['linear.weight'][:1]
        torch.save(bad, tmp_path/f'{kind}.pt')
        with pytest.raises(ValueError): models.load_dense(dense, tmp_path/f'{kind}.pt')


def test_k50_real_suffix_rope_and_grid_refill():
    model, _ = models.build_model('gazefollow')
    x = inputs()
    result = token_trace(model, x, .5)
    assert [v['tokens'] for v in result['block_inputs']] == [21]*6 + [13]*6
    with torch.no_grad():
        state = model.backbone.forward_prefix(x['images'], 5)
        route = model.router(state.dense_features[5], x['bboxes'])
        features = model.backbone.forward_suffix(state, route.image_keep_indices)
        assert len(features) == 4 and all(f.shape == (2,32,4,4) for f in features)
        fallback = model.backbone.tokens_to_map(state.tokens,4,4)
        unselected = ~route.image_hard_masks.bool()
        assert torch.equal(features[-1].permute(0,2,3,1)[unselected], fallback.permute(0,2,3,1)[unselected])


def test_stage_gradients_updates_and_buffers():
    torch.manual_seed(1)
    model, _ = models.build_model('gazefollow')
    x = inputs()
    before = {k:v.clone() for k,v in model.state_dict().items()}
    configure_stage(model, 'support')
    opt = torch.optim.AdamW(model.router.parameters(), lr=.01)
    support_forward(model, x).support_logits.square().mean().backward()
    opt.step()
    changed = {k for k,v in model.state_dict().items() if not torch.equal(v,before[k])}
    assert changed and all(k.startswith('router.') for k in changed)
    before = {k:v.clone() for k,v in model.state_dict().items()}
    configure_stage(model, 'sparse_decoder')
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01)
    opt.zero_grad(set_to_none=True)
    output = model(x)
    torch.cat(output['heatmap']).mean().backward()
    for prefix in ('ggsf.', 'sasa.', 'linear.', 'transformer.', 'heatmap_head.'):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for k,p in model.named_parameters() if k.startswith(prefix))
    opt.step()
    changed = {k for k,v in model.state_dict().items() if not torch.equal(v,before[k])}
    assert not any(k.startswith(('backbone.', 'router.')) for k in changed)
    assert all(any(k.startswith(p) for k in changed) for p in ('ggsf.', 'sasa.', 'transformer.'))


def test_transfer_keeps_complete_config_and_shared_weights():
    gf, _ = models.build_model('gazefollow')
    vat, _ = models.build_model('vat')
    payload = {'format': models.FORMAT, 'model_config': gf.get_model_config(), 'model_state': runner.task_state(gf)}
    report = models.transfer_gf(vat, payload)
    assert set(report['new_inout_keys']) == models.INOUT_KEYS
    assert all(torch.equal(v,vat.state_dict()[k]) for k,v in payload['model_state'].items())
    payload['model_config']['fusion'] = 'raw_concat'
    with pytest.raises(ValueError): models.transfer_gf(vat, payload)


@pytest.mark.parametrize('dataset', ['gazefollow','vat'])
def test_query_export_and_aggregate(tmp_path, dataset):
    model, _ = models.build_model(dataset)
    rows = tmp_path/'rows.jsonl.gz'
    actual_data=MiniData(dataset)
    metrics = evaluate(model, make_loader(actual_data,2,0), 'cpu', dataset=dataset, keep_ratio=.5, rows_path=rows)
    aggregated, ids = audit_rows(rows, dataset, expected_dataset=actual_data)
    assert len(ids) == 3
    for k,v in aggregated.items(): assert v == pytest.approx(metrics[k], abs=1e-10)
    actual_data.data[0]['heads'][0]['gazex_norm']=[.01]
    with pytest.raises(ValueError,match='GT differs'):
        audit_rows(rows,dataset,expected_dataset=actual_data)


def test_atomic_resume_stages_and_independent_load(tmp_path, monkeypatch):
    args = parse_args(['--dataset','gazefollow','--preflight','unused','--data-path','unused',
        '--run-dir',str(tmp_path/'weights'), '--report-dir',str(tmp_path/'reports'), '--provenance','unused',
        '--device','cpu','--workers','0','--batch-size','2','--eval-batch-size','2'])
    args.decoder_epochs=3
    context={'fingerprint':'test'}
    torch.manual_seed(3)
    start, _=models.build_model('gazefollow')
    resumed=deepcopy(start)
    train, loader=MiniData('gazefollow', training=True),make_loader(MiniData('gazefollow'),2,0)
    full, _, selection=runner.run_stage(start,train,loader,'cpu',args,context,stage='sparse_decoder',epochs=3)
    expected=runner.task_state(start)
    full_last=torch.load(full.with_name('last.pt'),weights_only=False)
    # Simulate a committed epoch followed by process loss before the next epoch commit.
    args.run_dir=str(tmp_path/'resume'); args.report_dir=str(tmp_path/'resume-reports')
    original_save=runner.atomic_torch
    def interrupt(path, payload):
        original_save(path,payload)
        if str(path).endswith('last.pt') and payload['epoch']==0: raise RuntimeError('simulated interruption')
    monkeypatch.setattr(runner,'atomic_torch',interrupt)
    with pytest.raises(RuntimeError, match='simulated'):
        runner.run_stage(resumed,train,loader,'cpu',args,context,stage='sparse_decoder',epochs=3)
    monkeypatch.setattr(runner,'atomic_torch',original_save)
    args.resume=True
    best, history, chosen=runner.run_stage(resumed,train,loader,'cpu',args,context,stage='sparse_decoder',epochs=3)
    assert chosen==selection and [r['train']['train_keep_ratio'] for r in history]==[1.,.75,.5]
    assert all(torch.equal(v,expected[k]) for k,v in runner.task_state(resumed).items())
    fresh,_=models.build_model('gazefollow')
    loaded=torch.load(best,weights_only=False)
    models.restore_task(fresh,loaded['model_state'])
    assert all(torch.equal(v,expected[k]) for k,v in runner.task_state(fresh).items())
    # Fingerprint mismatches must fail before updates.
    with pytest.raises(ValueError, match='does not match'):
        runner.run_stage(resumed,train,loader,'cpu',args,{'fingerprint':'different'},stage='sparse_decoder',epochs=3)


def test_vat_recipe_has_no_router_joint_phase():
    args=parse_args(['--dataset','vat','--preflight','p','--gf-summary','gf','--data-path','d',
        '--run-dir','r','--report-dir','o','--provenance','v'])
    assert (args.decoder_epochs,args.router_lr,args.decoder_lr,args.inout_lr)==(8,0.,1e-5,1e-3)
    assert all(runner.stage_keep('sparse_decoder',i,.5,'vat')==.5 for i in range(8))


def test_full_gf_vat_runner_chain_save_resume_and_independent_accuracy(tmp_path, monkeypatch):
    from cscwd_router.code.stag import gazespot_evaluation as evaluation
    from cscwd_router.code.stag.gazespot_run import reference
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner.subprocess,'check_output',lambda *a,**kw: 'generated-test-commit')
    monkeypatch.setattr(runner,'source_hashes',lambda: {'generated_test':'fixed'})
    monkeypatch.setattr(evaluation,'ROOT',tmp_path)
    monkeypatch.setattr(evaluation,'source_hashes',runner.source_hashes)
    dense,_=models.build_model('gazefollow',dense=True)
    init=tmp_path/'dense.pt'; torch.save(runner.task_state(dense),init)
    backbone=tmp_path/'backbone.pth'; backbone.write_bytes(b'generated backbone identity')
    metadata={d:{'dataset':d,'test_frame_sample_every':1 if d=='gazefollow' else 6} for d in ('gazefollow','vat')}
    preflight=tmp_path/'preflight.json'; preflight.write_text('{}')
    pf={'backbone':reference(backbone), 'dense':{'gazefollow':{'artifact':reference(init)}}, 'data':metadata}
    monkeypatch.setattr(runner,'load_preflight',lambda _:pf)
    monkeypatch.setattr(runner,'make_datasets',lambda d,*a,**kw:(MiniData(d,training=True),MiniData(d),metadata[d]))
    monkeypatch.setattr(runner,'make_full_test',lambda d,*a:MiniData(d))
    def args(d):
        flags=['--dataset',d,'--preflight',str(preflight),'--data-path',str(tmp_path),
            '--run-dir',str(tmp_path/d/'weights'),'--report-dir',str(tmp_path/d/'reports'),
            '--provenance',str(tmp_path/d/'provenance.md'),'--workers','0','--device','cpu','--batch-size','2','--eval-batch-size','2']
        if d=='vat': flags+=['--gf-summary',str(tmp_path/'gazefollow/reports/summary.json')]
        return parse_args(flags)
    gf_args=args('gazefollow'); gf=runner.run(gf_args)
    assert gf['training_epochs']=={'support':3,'sparse_decoder':5}
    assert runner.load_source(tmp_path/'gazefollow/reports/summary.json')[0]==gf
    gf_args.resume=True
    assert runner.run(gf_args)==gf
    vat_args=args('vat'); vat=runner.run(vat_args)
    assert vat['training_epochs']=={'support':0,'sparse_decoder':8}
    initial=torch.load(vat['artifacts']['initial_checkpoint']['path'],weights_only=False)
    last=torch.load(vat['artifacts']['decoder_resume_checkpoint']['path'],weights_only=False)
    assert all(torch.equal(v,last['model_state'][k]) for k,v in initial['model_state'].items() if k.startswith('router.'))
    assert all(h['train']['trainable_parameters']['router']==0 and h['train']['train_keep_ratio']==.5 for h in last['history'])
    summary,manifest,payload=runner.load_source(tmp_path/'vat/reports/summary.json')
    fresh,_=models.build_model('vat',config=payload['model_config'])
    models.restore_task(fresh,payload['model_state'])
    metrics=evaluate(fresh,make_loader(MiniData('vat'),2,0),'cpu',dataset='vat',keep_ratio=.5)
    assert metrics==vat['metrics']
    vat_args.resume=True
    assert runner.run(vat_args)==vat
    vat_args.batch_size=1
    with pytest.raises(ValueError,match='resume configuration'):
        runner.run(vat_args)


def test_raw_timing_matrix_audit_rejects_mixed_sources():
    from cscwd_router.code.stag.gazespot_evaluation import ORDERS
    cells=[]
    for batch in (1,8):
        for order in ORDERS:
            req={'batch_size':batch,'order':order,'raw_input':{'samples':list(range(batch))},'checkpoint':'same',
                 'settings':{'repeats':1,'latency_iters':2,'throughput_iters':2}}
            result={}
            for variant in ORDERS['forward']:
                result[variant]={'timing':{'repeats':[{'latency_samples_ms':[1.,3.],'latency_median_ms':2.,'throughput_seconds':1.,'throughput_fps':2.*batch}],
                    'latency_ms_median':2.,'throughput_fps_median':2.*batch,'peak_allocated_mib':10.}}
            cells.append({'request':req,'results':result,'environment':{'gpu_uuid':'same'},'timing_scope':{'full_forward':True}})
    report=summarize_timings(cells)
    assert report['batches']['8']['c_speedup_vs_a']==1
    cells[-1]['request']['checkpoint']='wrong'
    with pytest.raises(ValueError,match='differ'): summarize_timings(cells)


def test_backbone_maps_cuda_tagged_checkpoint_to_cpu_and_keeps_strict_keys(tmp_path, monkeypatch):
    import zipfile
    from cscwd_router.code.stag.gazespot_backbone import GazeSpotBackbone
    native=MiniBackbone().model
    original=tmp_path/'cpu.pt'
    torch.save(native.state_dict(),original)
    path=tmp_path/'checkpoints/dinov3_vitb16_pretrain.pth'
    path.parent.mkdir()
    # Reproduce a CUDA-saved storage tag without requiring an available GPU.
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(path,'w') as target:
        for info in source.infolist():
            data=source.read(info.filename)
            if info.filename.endswith('/data.pkl'):
                assert b'X\x03\x00\x00\x00cpu' in data
                data=data.replace(b'X\x03\x00\x00\x00cpu',b'X\x06\x00\x00\x00cuda:0')
            target.writestr(info,data)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    monkeypatch.setattr(torch.hub,'load',lambda *a,**kw:deepcopy(native))
    with pytest.raises(RuntimeError,match='CUDA'):
        torch.load(path,weights_only=True)
    loaded=GazeSpotBackbone()
    assert loaded.out_indices==[2,5,8,11]
    assert all(v.device.type=='cpu' and torch.equal(v,native.state_dict()[k]) for k,v in loaded.model.state_dict().items())
    assert all(not p.requires_grad for p in loaded.parameters())
    bad=dict(native.state_dict());bad.pop(next(iter(bad)))
    torch.save(bad,path)
    with pytest.raises(RuntimeError,match='Missing key'):
        GazeSpotBackbone()
