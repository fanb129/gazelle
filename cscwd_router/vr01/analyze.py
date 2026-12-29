"""VR-01: audit GR-02 C and compare point risk at matched query counts."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1'
COVERAGES = (.1, .2, .3, .4, .5, .6, .75, 1.)
HEAT = ['heatmap_entropy_normalized', 'heatmap_peak', 'heatmap_peak_mass_3x3',
        'heatmap_second_peak', 'heatmap_peak_margin', 'heatmap_peak_distance']
ROUTER = ['router_peak_support', 'router_peak_mass_3x3', 'router_peak_percentile',
          'router_candidate_margin', 'router_peak_distance', 'router_entropy_normalized',
          'router_heatmap_overlap', 'router_peak_kept']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_rows(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def key(row):
    return row['path'], row['head_index']


def annotations(path, rate=1):
    result = []
    for clip in json.loads(Path(path).read_text()):
        for frame in clip['frames'][::rate]:
            for h, head in enumerate(frame['heads']):
                result.append(dict(path=frame['path'], head_index=h, **head))
    return result


def audit_rows(rows, expected):
    if len(rows) != len(expected):
        raise ValueError('query count differs from annotation view')
    seen = set()
    max_l2_error = 0.
    for i, (row, label) in enumerate(zip(rows, expected)):
        if row['sample_index'] != i or key(row) != key(label) or key(row) in seen:
            raise ValueError(f'query order, identity or uniqueness differs at {i}')
        seen.add(key(row))
        if row['in_frame'] != label['inout']:
            raise ValueError(f'in-frame label differs at {i}')
        if not (np.allclose(row['gazex'], label['gazex_norm'], rtol=0, atol=1e-12)
                and np.allclose(row['gazey'], label['gazey_norm'], rtol=0, atol=1e-12)):
            raise ValueError(f'gaze label differs at {i}')
        if not all(math.isfinite(row[f]) for f in ['inout_score', 'heatmap_entropy_normalized']):
            raise ValueError(f'non-finite prediction at {i}')
        if row['actual_kept_patches'] != 512:
            raise ValueError('requires K50 with exactly 512 patches')
        if row['in_frame']:
            distance = math.dist(row['prediction_xy'], [row['gazex'][0], row['gazey'][0]])
            max_l2_error = max(max_l2_error, abs(row['l2'] - distance))
        elif 'l2' in row or 'auc' in row:
            raise ValueError('out-of-frame query must not carry localization metrics')
    if max_l2_error > 1e-12:
        raise ValueError('stored L2 differs from original coordinate distance')
    return dict(persons=len(rows), unique_queries=len(seen), max_l2_recompute_error=max_l2_error,
                clips=len({str(Path(r['path']).parent) for r in rows}),
                source_programs=len({str(Path(r['path']).parent.parent) for r in rows}))


def group_stats(rows, mask):
    selected = [r for r, keep in zip(rows, mask) if keep]
    outside = sum(not r['in_frame'] for r in selected)
    miss = sum(r['in_frame'] and r['l2'] > .1 for r in selected)
    hit = len(selected) - outside - miss
    return dict(count=len(selected), denominator_all=len(rows), coverage=len(selected) / len(rows),
                actual_outside=outside, inside_miss=miss, inside_hit=hit,
                joint_errors=outside+miss, risk=(outside+miss)/len(selected) if selected else None,
                inside_mean_l2=float(np.mean([r['l2'] for r in selected if r['in_frame']]))
                if miss+hit else None,
                inside_l2_quantiles=np.quantile([r['l2'] for r in selected if r['in_frame']], [.5,.9,.95]).tolist()
                if miss+hit else None)


def selected_mask(scores, count):
    # Stable sort preserves original sample_index at a tied score.
    indices = np.argsort(-np.asarray(scores), kind='stable')[:count]
    mask = np.zeros(len(scores), dtype=bool)
    mask[indices] = True
    return mask


def paired_bootstrap(rows, first, second, *, draws=2000, level='clip'):
    labels = [str(Path(r['path']).parent if level == 'clip' else Path(r['path']).parent.parent)
              for r in rows]
    groups, group_idx = np.unique(labels, return_inverse=True)
    errors = np.array([not (r['in_frame'] and r['l2'] <= .1) for r in rows])
    counts = np.stack([np.bincount(group_idx, weights=m, minlength=len(groups))
                       for m in (first, second)])
    wrong = np.stack([np.bincount(group_idx, weights=m & errors, minlength=len(groups))
                      for m in (first, second)])
    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws)
    denominator = weights @ counts.T
    valid = (denominator > 0).all(axis=1)
    risks = (weights @ wrong.T)[valid] / denominator[valid]
    delta = risks[:, 0] - risks[:, 1]
    both=(counts>0).all(axis=0)
    local_delta=wrong[0,both]/counts[0,both]-wrong[1,both]/counts[1,both]
    return dict(groups=len(groups), draws=draws, valid_draws=int(valid.sum()),
                risk_delta_ci95=np.quantile(delta, [.025, .975]).tolist(),
                fraction_delta_below_zero=float(np.mean(delta < 0)),
                groups_both_selected=int(both.sum()),first_lower_risk_groups=int((local_delta<0).sum()),
                first_higher_risk_groups=int((local_delta>0).sum()),equal_risk_groups=int((local_delta==0).sum()),
                method='paired cluster bootstrap, fixed selection masks; resampled coverage varies')


def matrix(rows, fields):
    # Explicit inference-only allowlist prevents accidental label leakage.
    if not set(fields) <= set(['inout_score'] + HEAT + ROUTER):
        raise ValueError('feature is not in inference-only allowlist')
    x = np.array([[r[f] for f in fields] for r in rows], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError('non-finite feature')
    return x


def fit(train, test, fields, labels, valid=None):
    valid = np.ones(len(train), dtype=bool) if valid is None else valid
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000))
    started = time.perf_counter()
    estimator.fit(matrix(train, fields)[valid], labels[valid])
    train_score = estimator.predict_proba(matrix(train, fields))[:, 1]
    test_score = estimator.predict_proba(matrix(test, fields))[:, 1]
    lr = estimator[-1]
    return train_score, test_score, dict(features=fields, supervised_rows=int(valid.sum()),
        parameters=len(fields)+1, seconds=time.perf_counter()-started,
        coefficients=lr.coef_[0].tolist(), intercept=float(lr.intercept_[0]),
        scaler_mean=estimator[0].mean_.tolist(), scaler_scale=estimator[0].scale_.tolist(),
        iterations=lr.n_iter_.tolist())


def calibration(labels, probabilities):
    bins, ece = [], 0.
    for j in range(10):
        mask = (probabilities >= j/10) & (probabilities < (j+1)/10 if j < 9 else probabilities <= 1)
        n = int(mask.sum())
        p = float(probabilities[mask].mean()) if n else None
        y = float(labels[mask].mean()) if n else None
        if n:
            ece += n/len(labels)*abs(p-y)
        bins.append(dict(lower=j/10, count=n, probability=p, observed_hit=y))
    return dict(brier=float(np.mean((labels-probabilities)**2)), ece10=ece, bins=bins)


def shuffled_router(rows):
    """A matched-dimensionality control: break query/Router alignment, keep marginals."""
    donors=np.random.default_rng(0).permutation(len(rows))
    return [{**row, **{f:rows[j][f] for f in ROUTER}} for row,j in zip(rows,donors)]


def verify_same_predictions(original, exported):
    if len(original) != len(exported):
        raise ValueError('exported test count differs')
    for a, b in zip(original, exported):
        if key(a) != key(b):
            raise ValueError('exported test order differs')
        for field in ['inout_score', 'heatmap_entropy_normalized', 'prediction_xy', 'in_frame']:
            if not np.allclose(a[field], b[field], rtol=0, atol=1e-6):
                raise ValueError(f'exported base prediction differs: {key(a)} {field}')


def run(args):
    started = time.perf_counter()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((REFERENCE/'evaluation/c_k50.json').read_text())
    manifest = json.loads((REFERENCE/'manifest.json').read_text())
    if sha(args.predictions) != source['predictions']['sha256']:
        raise ValueError('not the registered GR-02 C full-test prediction artifact')
    for path, split in [(args.test_annotation, 'test'), (args.train_annotation, 'train')]:
        if path and sha(path) != manifest['data'][split+'_annotation']['sha256']:
            raise ValueError(f'{split} annotation SHA differs')
    rows = read_rows(args.predictions)
    audit = audit_rows(rows, annotations(args.test_annotation))
    inside = np.array([bool(r['in_frame']) for r in rows])
    hit = np.array([bool(r['in_frame']) and r['l2'] <= .1 for r in rows])
    score = np.array([r['inout_score'] for r in rows])
    entropy = np.array([r['heatmap_entropy_normalized'] for r in rows])
    metrics = dict(auc=float(np.mean([r['auc'] for r in rows if r['in_frame']])),
                   l2=float(np.mean([r['l2'] for r in rows if r['in_frame']])),
                   inout_ap=float(average_precision_score(inside, score)))
    for f, value in metrics.items():
        if abs(value-source['metrics'][f]) > 1e-12:
            raise ValueError(f'reproduced {f} differs')
    diagnostics = {'all': group_stats(rows, np.ones(len(rows), dtype=bool))}
    for t in [.5, .7, .8, .9, .95]:
        diagnostics[f'inout_ge_{t}'] = group_stats(rows, score >= t)
    diagnostics['entropy_le_0.6'] = group_stats(rows, entropy <= .6)
    diagnostics['inout_ge_0.9_entropy_le_0.6'] = group_stats(rows, (score >= .9) & (entropy <= .6))
    quantiles = np.quantile(entropy, [0, .25, .5, .75, 1])
    for j in range(4):
        mask = (entropy >= quantiles[j]) & (entropy < quantiles[j+1] if j < 3 else entropy <= quantiles[j+1])
        diagnostics[f'entropy_quartile_{j+1}'] = group_stats(rows, mask)
    diagnostics['inout_ge_0.9_entropy_bottom_quartile'] = group_stats(rows,(score>=.9)&(entropy<=quantiles[1]))
    methods = {'B1': score, 'B2_entropy': -entropy}
    training_scores, fits, statuses = {}, {}, {'B0':'verified','B1':'verified','B2_entropy':'verified (simplified)',
        'B2_full':'pending heatmap features + official train predictions',
        'B3':'pending official train predictions', 'B4':'pending train/test Router features',
        'B5':'pending train/test Router features', 'B4_shuffled':'pending matched-dimensionality Router permutation control'}
    if args.train_features:
        if not args.test_features or not args.train_annotation or not args.feature_manifest:
            raise ValueError('fitting requires train annotation, train/test exports and export manifest')
        export=json.loads(Path(args.feature_manifest).read_text())
        if (export['partial'] or export['train_rate']!=args.train_rate or export['test_rate']!=1
                or export['precision']!='fp32' or export['augment']):
            raise ValueError('feature export scope differs')
        if (export['base_git_head']!='856076701ead8a744614418229f770dea80525fb'
                or export['request']['router_checkpoint']!=source['request']['router_checkpoint']
                or export['request']['backbone']!=source['request']['backbone']
                or export['request']['sources']!=source['request']['sources']):
            raise ValueError('feature export source or checkpoint differs')
        for split,path in [('train',args.train_features),('test',args.test_features)]:
            if sha(path)!=export['splits'][split]['sha256']:
                raise ValueError(f'{split} feature SHA differs from export manifest')
        train, test = read_rows(args.train_features), read_rows(args.test_features)
        audit['train'] = audit_rows(train, annotations(args.train_annotation, args.train_rate))
        audit['test_export'] = audit_rows(test, annotations(args.test_annotation))
        verify_same_predictions(rows, test)
        if {r['path'] for r in train} & {r['path'] for r in test}:
            raise ValueError('train/test frame paths overlap')
        train_hit = np.array([bool(r['in_frame']) and r['l2'] <= .1 for r in train])
        train_inside = np.array([bool(r['in_frame']) for r in train])
        training_scores.update(B1=np.array([r['inout_score'] for r in train]),
                               B2_entropy=-np.array([r['heatmap_entropy_normalized'] for r in train]))
        for name, fields in [('B2_full', HEAT), ('B3', ['inout_score']+HEAT),
                             ('B4', ['inout_score']+HEAT+ROUTER)]:
            tr, te, detail = fit(train, test, fields, train_hit)
            training_scores[name], methods[name], fits[name] = tr, te, detail
            statuses[name] = 'verified train-only fit'
        fields = ['inout_score']+HEAT+ROUTER
        tr_i, te_i, fit_i = fit(train, test, fields, train_inside)
        tr_l, te_l, fit_l = fit(train, test, fields, train_hit, train_inside)
        training_scores['B5'], methods['B5'] = tr_i*tr_l, te_i*te_l
        fits['B5'] = dict(inside=fit_i, conditional_localization=fit_l)
        statuses['B5'] = 'verified train-only hierarchical fit (two estimators)'
        tr,te,detail=fit(shuffled_router(train),shuffled_router(test),fields,train_hit)
        training_scores['B4_shuffled'],methods['B4_shuffled'],fits['B4_shuffled']=tr,te,detail
        statuses['B4_shuffled']='verified separate train/test joint Router-row permutation, seed0'
    points, masks = [], {}
    for name, prediction in methods.items():
        for coverage in COVERAGES:
            mask = selected_mask(prediction, int(len(rows)*coverage))
            masks[name, coverage] = mask
            point = dict(method=name, target_coverage=coverage, **group_stats(rows, mask))
            point.update(inside_coverage=float(np.mean(mask[inside])),
                         outside_coverage=float(np.mean(mask[~inside])),
                         inside_miss_coverage=float(np.mean(mask[inside & ~hit])),
                         high_score_low_entropy_error_coverage=float(np.mean(mask[(score>=.9)&(entropy<=.6)&~hit]))
                         if np.any((score>=.9)&(entropy<=.6)&~hit) else None)
            points.append(point)
    comparisons = []
    pairs = [('B2_entropy','B1')]
    if 'B4' in methods:
        pairs += [('B4','B3'),('B5','B4'),('B4','B4_shuffled')]
        strongest = min(['B1','B2_entropy','B2_full','B3'],
                        key=lambda n: next(p['risk'] for p in points if p['method']==n and p['target_coverage']==.5))
        pairs += [('B4',strongest), ('B5',strongest)]
    for a, b in dict.fromkeys(pairs):
        for coverage in COVERAGES:
            sa, sb = group_stats(rows,masks[a,coverage]), group_stats(rows,masks[b,coverage])
            comparisons.append(dict(method=a, baseline=b, coverage=coverage,
                risk_delta_pp=(sa['risk']-sb['risk'])*100,
                relative_risk_reduction=1-sa['risk']/sb['risk'] if sb['risk'] else None,
                clip_bootstrap=paired_bootstrap(rows,masks[a,coverage],masks[b,coverage]),
                program_bootstrap=paired_bootstrap(rows,masks[a,coverage],masks[b,coverage],level='program')))
    threshold_points = []
    for name, tr in training_scores.items():
        for coverage in COVERAGES:
            threshold = float(np.sort(tr)[-int(len(tr)*coverage)])
            threshold_points.append(dict(method=name, train_target_coverage=coverage, threshold=threshold,
                train_actual_coverage=float(np.mean(tr>=threshold)), **group_stats(rows, methods[name]>=threshold)))
    curves = []
    for name, prediction in methods.items():
        for coverage in np.linspace(.01, 1, 100):
            curves.append(dict(method=name, target_coverage=float(coverage),
                               **group_stats(rows,selected_mask(prediction,int(len(rows)*coverage)))))
    result = dict(protocol=dict(primary_coverage=.5, coverages=COVERAGES, radius=.1, bootstrap_seed=0,
                    base_checkpoint=source['request']['router_checkpoint'], selection=source['request']['source_selection'],
                    train_rate=args.train_rate, test_rate=1, no_test_fit=True),
        identity=dict(predictions=dict(path=str(args.predictions), sha256=sha(args.predictions)),
            test_annotation_sha256=sha(args.test_annotation),
            train_annotation_sha256=sha(args.train_annotation) if args.train_annotation else None,
            feature_manifest_sha256=sha(args.feature_manifest) if args.feature_manifest else None,
            script_sha256=sha(__file__)), audit=audit, metrics=metrics,
        metrics_scope='L2 recomputed from coordinates; AP recomputed; AUC aggregated from retained per-query scalar, not heatmap rerender',
        diagnostics=diagnostics, entropy_quantiles=quantiles.tolist(), statuses=statuses, points=points,
        comparisons=comparisons, train_threshold_points=threshold_points, fits=fits,
        error_detection_auroc={name:float(roc_auc_score(~hit,-p)) for name,p in methods.items()},
        probability_calibration={name:calibration(hit,p) for name,p in methods.items() if name in fits},
        environment=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn_version),
        offline_seconds=time.perf_counter()-started)
    for filename, data in [('analysis.json',result)]:
        (output/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    for filename, data in [('risk_coverage.csv',curves),('workpoints.csv',points),('train_thresholds.csv',threshold_points)]:
        if data:
            with (output/filename).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(data[0])); writer.writeheader();writer.writerows(data)
    with (output/'errors_inout_ge_0.9.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['path','head_index','inout_score','entropy','error_type','l2'])
        for r, wrong in zip(rows,~hit):
            if r['inout_score']>=.9 and wrong:
                writer.writerow([r['path'],r['head_index'],r['inout_score'],r['heatmap_entropy_normalized'],
                                 'actual_outside' if not r['in_frame'] else 'inside_miss',r.get('l2')])
    with (output/'clip_workpoints.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['clip','method','coverage','queries','selected','errors','risk'])
        labels=np.array([str(Path(r['path']).parent) for r in rows])
        for clip in np.unique(labels):
            for (name,coverage),mask in masks.items():
                keep=mask & (labels==clip);n=int(keep.sum());wrong=int((keep & ~hit).sum())
                writer.writerow([clip,name,coverage,int((labels==clip).sum()),n,wrong,wrong/n if n else ''])
    print(json.dumps(dict(metrics=metrics,diagnostics=diagnostics,statuses=statuses,offline_seconds=result['offline_seconds']),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',required=True);p.add_argument('--test-annotation',required=True)
    p.add_argument('--train-annotation');p.add_argument('--train-features');p.add_argument('--test-features')
    p.add_argument('--feature-manifest')
    p.add_argument('--train-rate',type=int,choices=(1,6),default=6)
    p.add_argument('--output-dir',required=True)
    run(p.parse_args())
