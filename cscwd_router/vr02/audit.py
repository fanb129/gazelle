"""Independent scalar cross-checks of frozen decisions and native-track events."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output
    inputs = root / 'cscwd_router/vr01/inputs'
    with gzip.open(inputs/'20261229_gpu0_features/test_features.jsonl.gz', 'rt') as f:
        rows = [json.loads(line) for line in f]
    with gzip.open(inputs/'c_k50_predictions.jsonl.gz', 'rt') as f:
        original = [json.loads(line) for line in f]
    assert len(original) == len(rows) == 31978
    source = json.loads((root/'cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/evaluation/c_k50.json').read_text())
    assert hashlib.sha256((inputs/'c_k50_predictions.jsonl.gz').read_bytes()).hexdigest() == source['predictions']['sha256']
    fit = json.loads((root/'cscwd_router/vr01/results/20261229_review/fit/analysis.json').read_text())['fits']['B3']
    scores = []
    for row in rows:
        linear = fit['intercept'] + sum((row[f]-m)/s*c for f,m,s,c in zip(
            fit['features'],fit['scaler_mean'],fit['scaler_scale'],fit['coefficients']))
        scores.append(1/(1+math.exp(-linear)))
    threshold = 0.5717840185784613
    points = [q >= threshold for q in scores]
    truth = [bool(r['in_frame']) for r in rows]
    hit = [bool(r['in_frame']) and r['l2'] <= .1 for r in rows]
    settings = json.loads((output/'train_selection.json').read_text())['settings']
    a = json.loads((output/'A_results.json').read_text())
    a_count_checks = 0
    for name, result in a['methods'].items():
        act = []
        for i,r in enumerate(rows):
            if points[i]:
                continue
            s = r['inout_score']
            if name == 'defer_all':
                value = -1
            elif name == 'raw_binary_0_5':
                value = int(s >= .5)
            elif name == 'raw_binary_train_min':
                value = int(s >= settings['binary_train_min_error'])
            else:
                setting = next(x for x in settings['dual'] if x['name'] == name)
                value = (1 if setting['high'] is not None and s >= setting['high'] else
                         0 if setting['low'] is not None and s <= setting['low'] else -1)
            act.append((value,truth[i]))
        correct = sum(p == t for p,t in act if p >= 0)
        wrong = sum(p != t for p,t in act if p >= 0)
        defer = sum(p < 0 for p,t in act)
        assert (correct,wrong,defer) == (result['correct'],result['wrong'],result['defer'])
        assert correct+wrong+defer == 18142
        a_count_checks += 1
    identity = read_csv(output/'B_identity_map.csv')
    queries = read_csv(output/'B_query_decisions.csv')
    per_track = {}
    for mapping in identity:
        per_track.setdefault(mapping['track_id'],[]).append(int(mapping['sample_index']))
    masks = {'B3_single':points, 'confirm2':[False]*len(rows), 'ema_0_5':[False]*len(rows)}
    max_score_error = 0.
    for indices in per_track.values():
        indices.sort(key=lambda i:int(Path(rows[i]['path']).stem))
        previous_frame = None
        previous_score = None
        ema = None
        for i in indices:
            frame = int(Path(rows[i]['path']).stem)
            adjacent = previous_frame is not None and frame == previous_frame + 1
            masks['confirm2'][i] = bool(adjacent and scores[i] >= threshold and previous_score >= threshold)
            ema = (scores[i]+ema)/2 if adjacent else scores[i]
            masks['ema_0_5'][i] = ema >= threshold
            for method,col in [('B3_single','B3_point'),('confirm2','confirm2_point'),('ema_0_5','ema_point')]:
                assert masks[method][i] == bool(int(queries[i][col]))
            max_score_error = max(max_score_error,abs(scores[i]-float(queries[i]['B3_score'])))
            previous_frame, previous_score = frame,scores[i]
    events = []
    for tid, indices in per_track.items():
        for k in range(1,len(indices)):
            previous, current = indices[k-1:k+1]
            frame = int(Path(rows[current]['path']).stem)
            if truth[previous] or not truth[current] or frame-int(Path(rows[previous]['path']).stem) != 1:
                continue
            window=[]
            expected_frame=frame
            for i in indices[k:]:
                f=int(Path(rows[i]['path']).stem)
                if not truth[i] or f != expected_frame:
                    break
                window.append(i)
                expected_frame+=1
            events.append((tid,frame,window))
    stored = {(d['method'],d['track_id'],int(d['start_frame'])):d for d in read_csv(output/'B_events.csv')}
    assert len(stored) == len(events)*3
    b=json.loads((output/'B_results.json').read_text())['methods']
    for method,mask in masks.items():
        recovered=0
        for tid,frame,window in events:
            success=[i for i in window if mask[i] and hit[i]]
            delay=int(Path(rows[success[0]]['path']).stem)-frame if success else None
            d=stored[(method,tid,frame)]
            assert int(d['duration']) == len(window)
            assert (d['delay'] == '' and delay is None) or (delay is not None and int(d['delay']) == delay)
            recovered+=bool(success)
        assert recovered == b[method]['recovered']
        assert sum(mask) == b[method]['points']
        assert sum(p and not y for p,y in zip(mask,hit)) == b[method]['joint_errors']
        assert sum(p and not y for p,y in zip(mask,truth)) == b[method]['outside_points']
    # Post-hoc diagnosis only. The original coordinates are scored against GT.
    missed = [w for _, _, w in events if not any(points[i] and hit[i] for i in w)]
    suppressed = sum(any(hit[i] for i in w) for w in missed)
    assert len(missed) == b['B3_single']['unrecovered']
    summary=dict(status='passed', independent='scalar coefficient reconstruction, per-track loop, direct event scan',
                 original_prediction_sha_verified=True, queries=len(rows), state_methods_checked=a_count_checks,
                 temporal_decisions_checked=len(rows)*3, events_per_method=len(events),
                 max_b3_score_absolute_difference=max_score_error,
                 event_videos=len({str(Path(rows[w[0]]['path']).parent) for _,_,w in events}),
                 events_shorter_than_3_frames=sum(len(w)<3 for _,_,w in events),
                 b3_unrecovered_posthoc=dict(total=len(missed), raw_hit_suppressed=suppressed,
                                             no_raw_hit=len(missed)-suppressed))
    (output/'independent_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
