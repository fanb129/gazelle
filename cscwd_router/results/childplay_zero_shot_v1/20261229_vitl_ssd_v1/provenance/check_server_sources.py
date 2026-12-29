
import json,time,subprocess
from pathlib import Path
from cscwd_router.code.data_prep.childplay import read_test_annotations,reference,sha256
from cscwd_router.code.stag.childplay_models import fixed_sources
root=Path.cwd()
run=root/'cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1'
m=json.loads((run/'manifest.json').read_text())
final=json.loads((run/'summary.json').read_text())
assert final['completed'] and final['request']==m
source,fixed=fixed_sources(root/'cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json',root/'checkpoints/gazelle_dinov2_vitl14.pt')
assert fixed==m['weights']
payload=json.loads(Path(m['prepared']['path']).read_text())
rows,audit=read_test_annotations(Path('/newhome/fb/dataset/ChildPlay'))
assert audit['annotations']==payload['audit']['annotations']
assert audit['counts']==payload['audit']['counts'] and len(rows)==len(payload['records'])
assert all(all(r[k]==v for k,v in raw.items()) for r,raw in zip(payload['records'],rows))
prepared_hash=sha256(m['prepared']['path'])
assert prepared_hash==m['prepared']['sha256']
parent=json.loads(Path(m['delivery']['parent_manifest']['path']).read_text())
assert sha256(parent['prepared']['path'])==prepared_hash
states=[]
for pid in [2779080,2475656,1970213,1970214,3618745]:
    path=Path(f'/proc/{pid}/cmdline')
    args=path.read_bytes().replace(b'\0',b' ').decode() if path.exists() else None
    matches=args is not None and ('cscwd_router/code/scripts/resume_childplay_ssd.py' in args or 'cscwd_router/code/scripts/eval_childplay_zero_shot.py' in args or 'cscwd_router/code/scripts/run_childplay_zero_shot.sh' in args)
    assert not matches
    states.append({'pid':pid,'pid_present':args is not None,'matches_original_childplay_task':matches})
report={'format':'childplay_server_readonly_verification_v1',
        'verified_at':time.strftime('%Y-%m-%d %H:%M:%S %z'),
        'server':'fb@3090.lab','repository':str(root),
        'repository_head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'summary':reference(run/'summary.json'),'manifest':reference(run/'manifest.json'),
        'completed':True,'all_fixed_weight_and_core_source_hashes_match':True,
        'selection_epoch_1based':fixed['selection_epoch_1based'],
        'weights':fixed['artifacts'],'core_sources':fixed['core_sources'],
        'native_sources':fixed['native_sources'],
        'prepared_sha256':prepared_hash,'original_and_ssd_prepared_match':True,
        'annotation_files_checked':len(audit['annotations']),
        'original_test_csv_hashes_and_raw_records_match':True,
        'annotation_counts':audit['counts'],'query_count':len(rows),'process_checks':states}
print(json.dumps(report,indent=2))
