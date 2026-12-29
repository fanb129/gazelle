"""Frozen B3 CPU replay: train-only state thresholds and audited VAT tracks."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
VR01 = ROOT / 'cscwd_router/vr01'
LOCAL = Path(__file__).resolve().parent
THRESHOLD = 0.5717840185784613
RISKS = [.01, .02, .05, .10, .15, .20, .25, .30]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def csv_out(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_rows(path):
    with gzip.open(path, 'rt') as f:
        return [json.loads(line) for line in f]


def b3(rows, fit):
    x = np.array([[r[f] for f in fit['features']] for r in rows])
    x = (x - fit['scaler_mean']) / fit['scaler_scale']
    return expit(x @ np.array(fit['coefficients']) + fit['intercept'])


def labels(rows):
    inside = np.array([bool(r['in_frame']) for r in rows])
    hit = np.array([bool(r['in_frame']) and r['l2'] <= .1 for r in rows])
    return inside, hit


def audit_split(split, rows, rate, manifest):
    path = VR01 / 'inputs' / f'{split}_preprocessed.json'
    legacy = ROOT / 'cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/manifest.json'
    identity = json.loads(legacy.read_text())
    assert sha(path) == identity['data'][f'{split}_annotation']['sha256']
    feature = VR01 / 'inputs/20261229_gpu0_features' / f'{split}_features.jsonl.gz'
    assert sha(feature) == manifest['splits'][split]['sha256']
    expected = [(frame['path'], h, head) for seq in json.loads(path.read_text())
                for frame in seq['frames'][::rate] for h, head in enumerate(frame['heads'])]
    assert len(expected) == len(rows)
    assert len({(r['path'], r['head_index']) for r in rows}) == len(rows)
    for i, (r, (p, h, gt)) in enumerate(zip(rows, expected)):
        assert (r['sample_index'], r['path'], r['head_index']) == (i, p, h)
        assert r['actual_kept_patches'] == 512 and r['in_frame'] == gt['inout']
        assert r['gazex'] == gt['gazex_norm'] and r['gazey'] == gt['gazey_norm']
        if r['in_frame']:
            distance = np.linalg.norm(np.array(r['prediction_xy']) - [r['gazex'][0], r['gazey'][0]])
            assert abs(distance - r['l2']) < 1e-12
    return dict(rows=len(rows), inside=int(labels(rows)[0].sum()), frame_rate=rate,
                unique_queries=len(rows), annotation_sha256=sha(path), features_sha256=sha(feature))


def tail_threshold(score, inside, target, outside):
    order = np.argsort(score if outside else -score, kind='stable')
    ordered = score[order]
    errors = np.cumsum(inside[order] if outside else ~inside[order])
    counts = np.arange(1, len(score) + 1)
    ends = np.r_[ordered[1:] != ordered[:-1], True]
    eligible = ends & (counts >= 100) & (errors / counts <= target)
    if not eligible.any():
        return None
    end = np.flatnonzero(eligible)[-1]
    return float(ordered[end])


def actions(score, setting):
    result = np.full(len(score), -1, dtype=int)
    if setting['low'] is not None:
        result[score <= setting['low']] = 0
    if setting['high'] is not None:
        result[score >= setting['high']] = 1
    return result


def select_thresholds(score, inside):
    settings = []
    for risk in RISKS:
        low = tail_threshold(score, inside, risk, True)
        high = tail_threshold(score, inside, risk, False)
        if low is not None and high is not None and low >= high:
            low = min(low, float(np.nextafter(.5, -np.inf)))
            high = max(high, .5)
        settings.append(dict(name=f'dual_{risk:.2f}', target_risk=risk, low=low, high=high))
    # All tied scores stay together. Include both constant classifiers.
    values, inv = np.unique(score, return_inverse=True)
    n = np.bincount(inv)
    positives = np.bincount(inv, weights=inside)
    errors = np.r_[len(score) - inside.sum(),
                   np.cumsum(positives) + (len(score) - inside.sum()) - np.cumsum(n - positives)]
    j = int(np.argmin(errors))
    binary = float(values[j]) if j < len(values) else float(np.nextafter(values[-1], np.inf))
    return dict(dual=settings, binary_train_min_error=binary, binary_train_errors=int(errors[j]))


def state_stats(inside, action):
    given = action >= 0
    wrong = given & (action != inside)
    groups = {}
    for truth in [0, 1]:
        m = inside == truth
        groups[str(truth)] = dict(denominator=int(m.sum()), correct=int((m & given & ~wrong).sum()),
                                 wrong=int((m & wrong).sum()), defer=int((m & ~given).sum()))
    predictions = {}
    for predicted in [0, 1]:
        m = action == predicted
        count = int(m.sum())
        predictions[str(predicted)] = dict(outputs=count, correct=int((m & ~wrong).sum()),
                                          wrong=int((m & wrong).sum()),
                                          risk=float(wrong[m].mean()) if count else None)
    return dict(denominator=len(inside), outputs=int(given.sum()), correct=int((given & ~wrong).sum()),
                wrong=int(wrong.sum()), defer=int((~given).sum()), coverage=float(given.mean()),
                risk=float(wrong[given].mean()) if given.any() else None,
                by_truth=groups, by_prediction=predictions)


def bootstrap_weights(rows):
    clips, ids = np.unique([str(Path(r['path']).parent) for r in rows], return_inverse=True)
    weights = np.random.default_rng(0).multinomial(len(clips), np.full(len(clips), 1 / len(clips)), size=2000)
    return clips, ids, weights


def aggregate(ids, values, groups):
    return np.bincount(ids, weights=np.asarray(values, dtype=float), minlength=groups)


def ratio_ci(weights, numerator, denominator):
    n, d = weights @ numerator, weights @ denominator
    valid = d > 0
    return np.quantile(n[valid] / d[valid], [.025, .975]).tolist() if valid.any() else None


def state_interval(inside, action, ids, weights):
    given = action >= 0
    wrong = given & (action != inside)
    groups = weights.shape[1]
    agg = lambda v: aggregate(ids, v, groups)
    return dict(coverage_ci95=ratio_ci(weights, agg(given), agg(np.ones(len(inside)))),
                risk_ci95=ratio_ci(weights, agg(wrong), agg(given)))


def write_risk_coverage(path, results):
    # Keep both intervals even when the first rule never emits a state.
    fields = ('denominator', 'outputs', 'correct', 'wrong', 'defer', 'coverage', 'risk',
              'risk_ci95', 'coverage_ci95')
    csv_out(path, [dict(method=name, **{key: stats[key] for key in fields})
                   for name, stats in results.items()])


def stage_a(rows, score, settings, output):
    inside, hit = labels(rows)
    point = score >= THRESHOLD
    m = ~point
    assert (len(rows), int(point.sum()), int((point & ~hit).sum()), int(m.sum()),
            int((m & inside).sum()), int((m & ~inside).sum())) == (31978, 13836, 3020, 18142, 8182, 9960)
    raw = np.array([r['inout_score'] for r in rows])[m]
    truth = inside[m]
    state_rows = [r for r, keep in zip(rows, m) if keep]
    clips, ids, weights = bootstrap_weights(state_rows)
    methods = dict(defer_all=np.full(len(raw), -1), raw_binary_0_5=(raw >= .5).astype(int),
                   raw_binary_train_min=(raw >= settings['binary_train_min_error']).astype(int))
    methods.update({s['name']: actions(raw, s) for s in settings['dual']})
    results, per_clip = {}, []
    for name, act in methods.items():
        results[name] = {**state_stats(truth, act), **state_interval(truth, act, ids, weights)}
        for i, clip in enumerate(clips):
            stat = state_stats(truth[ids == i], act[ids == i])
            per_clip.append(dict(method=name, clip=clip, **{k: v for k, v in stat.items() if not isinstance(v, dict)}))
    main = results['dual_0.10']
    checks = dict(coverage_ge_25pct=main['coverage'] >= .25,
                  risk_le_10pct=main['risk'] is not None and main['risk'] <= .1,
                  each_prediction_risk_le_10pct=all(x['risk'] is None or x['risk'] <= .1
                                                 for x in main['by_prediction'].values()),
                  risk_ci_upper_le_10pct=main['risk_ci95'] is not None and main['risk_ci95'][1] <= .1)
    result = dict(point=dict(count=int(point.sum()), errors=int((point & ~hit).sum()),
                            inside_hit=int((point & hit).sum()), inside_miss=int((point & inside & ~hit).sum()),
                            actual_outside=int((point & ~inside).sum()), coverage=float(point.mean()),
                            risk=float((~hit)[point].mean())),
                  unpointed=dict(count=int(m.sum()), inside=int((m & inside).sum()), outside=int((m & ~inside).sum())),
                  methods=results, acceptance=checks, passes=all(checks.values()), bootstrap_clips=len(clips))
    save(output / 'A_results.json', result)
    csv_out(output / 'A_per_video.csv', per_clip)
    write_risk_coverage(output / 'A_risk_coverage.csv', results)
    return result


def smooth_boxes(raw):
    """Legacy uses raw unclipped boxes, 11-frame convolution, then clipping."""
    raw = np.asarray(raw, dtype=float)
    return np.stack([np.convolve(np.pad(raw[:, j], (5, 5), mode='edge'), np.ones(11)/11, mode='valid')
                     for j in range(4)], axis=1)


def match_boxes(observed, candidates, tolerance=1e-7):
    """Return unique one-to-one same-frame assignment; never use labels."""
    observed, candidates = np.asarray(observed), np.asarray(candidates)
    assert observed.shape == candidates.shape
    error = np.max(np.abs(observed[:, None, :] - candidates[None, :, :]), axis=2)
    possible = error <= tolerance
    if not ((possible.sum(axis=1) == 1).all() and (possible.sum(axis=0) == 1).all()):
        raise ValueError('Missing or ambiguous same-frame box identity')
    chosen = possible.argmax(axis=1)
    return chosen, float(error[np.arange(len(chosen)), chosen].max())


def align_tracks(rows, output):
    track_path = LOCAL / 'inputs/test_preprocessed_tracks.json'
    native_path = LOCAL / 'inputs/native_test_annotations.tar.gz'
    t1 = json.loads((ROOT / 'cscwd_v0/results/t1_track_recovery.json').read_text())['splits']['test']
    assert sha(track_path) == t1['output']['sha256']
    tracks = json.loads(track_path.read_text())
    legacy = json.loads((VR01 / 'inputs/test_preprocessed.json').read_text())
    raw_files = {}
    with tarfile.open(native_path, 'r:gz') as tar:
        for member in tar:
            if member.isfile() and Path(member.name).suffix.lower() in {'.txt', '.csv'}:
                raw_files[member.name] = tar.extractfile(member).read()
    digest = hashlib.sha256()
    for name in sorted(raw_files):
        digest.update(name.encode())
        digest.update(b'\0')
        digest.update(hashlib.sha256(raw_files[name]).digest())
    assert digest.hexdigest() == t1['annotation_manifest_sha256']
    by_frame, track_info = {}, {}
    raw_frame_count = 0
    for seq in tracks:
        width, height = seq['width'], seq['height']
        for track in seq['tracks']:
            csv_rows = list(csv.reader(io.StringIO(raw_files[track['source_csv']].decode())))
            assert len(csv_rows) == len(track['frames'])
            boxes = smooth_boxes([[float(v) for v in row[1:5]] for row in csv_rows])
            boxes[:, :2] = np.maximum(boxes[:, :2], 0)
            boxes[:, 2:] = np.minimum(boxes[:, 2:], [width, height])
            tid = track['track_id']
            track_info[tid] = track
            for row, box, frame in zip(csv_rows, boxes, track['frames']):
                assert Path(frame['path']).name == row[0]
                by_frame.setdefault(frame['path'], []).append((tid, box, frame))
                raw_frame_count += 1
    row_lookup = {(r['path'], r['head_index']): i for i, r in enumerate(rows)}
    mapping, serial, max_box_error, gaps = {}, [], 0., 0
    for seq in legacy:
        for frame in seq['frames']:
            candidates = by_frame[frame['path']]
            chosen, error = match_boxes([h['bbox'] for h in frame['heads']], [c[1] for c in candidates])
            max_box_error = max(max_box_error, error)
            for h, c in enumerate(chosen):
                tid, _, native = candidates[c]
                head = frame['heads'][h]
                assert native['inout'] == head['inout']
                assert native['gazex_norm'] == head['gazex_norm'] and native['gazey_norm'] == head['gazey_norm']
                i = row_lookup[(frame['path'], h)]
                mapping[i] = tid
                serial.append(dict(sample_index=i, path=frame['path'], head_index=h,
                                   track_id=tid, frame_index=native['frame_index']))
    sequences = {}
    for i, tid in mapping.items():
        sequences.setdefault(tid, []).append(i)
    for tid, indices in sequences.items():
        indices.sort(key=lambda i: int(Path(rows[i]['path']).stem))
        gaps += sum(int(Path(rows[b]['path']).stem) - int(Path(rows[a]['path']).stem) != 1
                    for a, b in zip(indices, indices[1:]))
    assert len(mapping) == raw_frame_count == len(rows) == t1['person_frames']
    assert len(sequences) == t1['tracks'] and len(by_frame) == t1['unique_image_frames']
    audit = dict(status='passed', sequences=len(tracks), tracks=len(sequences), person_frames=len(mapping),
                 unique_image_frames=len(by_frame), missing=0, ambiguous=0, frame_index_gaps=gaps,
                 matching='unique same-frame 11-frame-smoothed raw bbox; no gaze/inout in matching',
                 labels_independently_verified=True, max_box_absolute_error_pixels=max_box_error,
                 track_sha256=sha(track_path), native_archive_sha256=sha(native_path),
                 native_annotation_manifest_sha256=digest.hexdigest(), native_csv_files=len(raw_files),
                 legacy_future_box_smoothing='inherited benchmark input; replay decision is causal conditional on cached predictions')
    csv_out(output / 'B_identity_map.csv', sorted(serial, key=lambda r:r['sample_index']))
    save(output / 'B_identity_audit.json', audit)
    return sequences, audit


def temporal_scores(score, sequences, frame_indices):
    confirm = np.zeros(len(score), dtype=bool)
    ema = np.empty(len(score), dtype=float)
    for indices in sequences.values():
        prev = None
        for i in indices:
            adjacent = prev is not None and frame_indices[i] - frame_indices[prev] == 1
            ema[i] = .5 * score[i] + .5 * ema[prev] if adjacent else score[i]
            confirm[i] = bool(adjacent and score[i] >= THRESHOLD and score[prev] >= THRESHOLD)
            prev = i
    return confirm, ema


def reentry_events(rows, sequences, inside):
    frames = np.array([int(Path(r['path']).stem) for r in rows])
    events = []
    normal = inside.copy()
    for tid, indices in sequences.items():
        for k in range(1, len(indices)):
            i, prev = indices[k], indices[k-1]
            if frames[i] - frames[prev] != 1 or not inside[i] or inside[prev]:
                continue
            end = k + 1
            while end < len(indices) and inside[indices[end]] and frames[indices[end]] - frames[indices[end-1]] == 1:
                end += 1
            window = indices[k:end]
            normal[np.array(window)[frames[window] - frames[i] < 5]] = False
            events.append(dict(track_id=tid, clip=str(Path(rows[i]['path']).parent), start_frame=int(frames[i]),
                               duration=len(window), indices=window))
    return events, normal, frames


def point_stats(point, inside, hit, normal, baseline):
    return dict(points=int(point.sum()), joint_errors=int((point & ~hit).sum()),
                point_risk=float((~hit)[point].mean()) if point.any() else None,
                outside_denominator=int((~inside).sum()), outside_points=int((point & ~inside).sum()),
                outside_false_point_rate=float(point[~inside].mean()),
                inside_denominator=int(inside.sum()), inside_points=int((point & inside).sum()),
                inside_coverage=float(point[inside].mean()), correct_points=int((point & hit).sum()),
                normal_denominator=int(normal.sum()), normal_points=int((point & normal).sum()),
                normal_coverage=float(point[normal].mean()), normal_correct_points=int((point & hit & normal).sum()),
                removed_correct=int((baseline & ~point & hit).sum()), removed_errors=int((baseline & ~point & ~hit).sum()),
                added_correct=int((~baseline & point & hit).sum()), added_errors=int((~baseline & point & ~hit).sum()))


def delays(point, hit, events, frames):
    result = []
    for event in events:
        window = event['indices']
        good = [i for i in window if point[i] and hit[i]]
        delay = int(frames[good[0]] - event['start_frame']) if good else None
        result.append(dict(**{k:v for k,v in event.items() if k != 'indices'}, recovered=bool(good),
                           delay=delay, restricted_wait=delay if good else event['duration']))
    return result


def distribution(values):
    if not values:
        return dict(count=0, mean=None, median=None, p90=None, p95=None)
    return dict(count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
                p90=float(np.quantile(values, .9)), p95=float(np.quantile(values, .95)))


def paired_ratio(weights, num1, den1, num0, den0):
    a, b = weights @ den1, weights @ den0
    valid = (a > 0) & (b > 0)
    values = (weights @ num1)[valid]/a[valid] - (weights @ num0)[valid]/b[valid]
    return np.quantile(values, [.025, .975]).tolist() if len(values) else None


def stage_b(rows, score, output):
    sequences, audit = align_tracks(rows, output)
    inside, hit = labels(rows)
    events, normal, frames = reentry_events(rows, sequences, inside)
    confirm, ema = temporal_scores(score, sequences, frames)
    masks = dict(B3_single=score >= THRESHOLD, confirm2=confirm, ema_0_5=ema >= THRESHOLD)
    baseline = masks['B3_single']
    clips, ids, weights = bootstrap_weights(rows)
    groups = len(clips)
    agg = lambda v: aggregate(ids, v, groups)
    clip_lookup = {c:i for i,c in enumerate(clips)}
    event_ids = np.array([clip_lookup[e['clip']] for e in events], dtype=int)
    eagg = lambda v: aggregate(event_ids, v, groups)
    results, all_details, clip_rows = {}, [], []
    baseline_details = delays(baseline, hit, events, frames)
    for name, point in masks.items():
        details = delays(point, hit, events, frames)
        rec = np.array([d['recovered'] for d in details])
        rec0 = np.array([d['recovered'] for d in baseline_details])
        wait = np.array([d['restricted_wait'] for d in details])
        wait0 = np.array([d['restricted_wait'] for d in baseline_details])
        common = rec & rec0
        delta = np.array([d['delay'] - b['delay'] if d['recovered'] and b['recovered'] else 0
                          for d,b in zip(details, baseline_details)])
        stat = point_stats(point, inside, hit, normal, baseline)
        stat.update(events=len(events), recovered=int(rec.sum()), unrecovered=int((~rec).sum()),
                    unrecovered_rate=float((~rec).mean()),
                    recovered_delay_frames=distribution([d['delay'] for d in details if d['recovered']]),
                    restricted_wait_frames=distribution(wait.tolist()), common_recovered=int(common.sum()),
                    common_delay_delta_frames=distribution(delta[common].tolist()),
                    new_recovered=int((rec & ~rec0).sum()), lost_recovered=int((~rec & rec0).sum()))
        comparisons = dict(
            outside_false_point_rate_delta_ci95=paired_ratio(weights,agg(point & ~inside),agg(~inside),agg(baseline & ~inside),agg(~inside)),
            normal_coverage_delta_ci95=paired_ratio(weights,agg(point & normal),agg(normal),agg(baseline & normal),agg(normal)),
            correct_points_relative_delta_ci95=ratio_ci(weights,agg((point & hit).astype(int)-(baseline & hit).astype(int)),agg(baseline & hit)),
            unrecovered_rate_delta_ci95=paired_ratio(weights,eagg(~rec),eagg(np.ones(len(events))),eagg(~rec0),eagg(np.ones(len(events)))),
            common_delay_delta_frames_ci95=ratio_ci(weights,eagg(delta*common),eagg(common)),
            restricted_wait_delta_frames_ci95=ratio_ci(weights,eagg(wait-wait0),eagg(np.ones(len(events)))))
        stat['vs_B3'] = comparisons
        if name != 'B3_single':
            base = results['B3_single']
            relative_reduction = 1 - stat['outside_false_point_rate']/base['outside_false_point_rate']
            correct_loss = 1 - stat['correct_points']/base['correct_points']
            checks = dict(outside_false_points_reduction_ge_10pct=relative_reduction >= .1,
                          outside_delta_ci_upper_below_zero=comparisons['outside_false_point_rate_delta_ci95'][1] < 0,
                          correct_point_loss_le_2pct=correct_loss <= .02,
                          normal_coverage_loss_le_2pp=base['normal_coverage']-stat['normal_coverage'] <= .02,
                          unrecovered_increase_le_2pp=stat['unrecovered_rate']-base['unrecovered_rate'] <= .02,
                          common_mean_delay_increase_le_1frame=stat['common_delay_delta_frames']['mean'] is not None and
                          stat['common_delay_delta_frames']['mean'] <= 1)
            stat.update(outside_relative_reduction=relative_reduction, correct_point_relative_loss=correct_loss,
                        acceptance=checks, passes=all(checks.values()))
        results[name] = stat
        all_details.extend([dict(method=name, **d) for d in details])
        for j, clip in enumerate(clips):
            m = ids == j
            # Store counts for pooled paired comparisons, including zero-denominator clips.
            d = [d for d in details if d['clip'] == clip]
            clip_rows.append(dict(method=name, clip=clip, persons=int(m.sum()),
                                  outside=int((m & ~inside).sum()), outside_points=int((m & ~inside & point).sum()),
                                  inside=int((m & inside).sum()), inside_points=int((m & inside & point).sum()),
                                  correct_points=int((m & point & hit).sum()), normal=int((m & normal).sum()),
                                  normal_points=int((m & normal & point).sum()), normal_correct=int((m & normal & point & hit).sum()),
                                  events=len(d), unrecovered=sum(not x['recovered'] for x in d),
                                  recovered_delay_sum=sum(x['delay'] for x in d if x['recovered']),
                                  restricted_wait_sum=sum(x['restricted_wait'] for x in d)))
    save(output / 'B_results.json', dict(identity=audit, methods=results, bootstrap_clips=len(clips)))
    csv_out(output / 'B_events.csv', all_details)
    csv_out(output / 'B_per_video.csv', clip_rows)
    csv_out(output / 'B_query_decisions.csv', [dict(sample_index=i, B3_score=float(score[i]),
             B3_point=int(baseline[i]), confirm2_point=int(confirm[i]), ema_score=float(ema[i]),
             ema_point=int(masks['ema_0_5'][i])) for i in range(len(rows))])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=['A', 'B', 'all'], default='all')
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'execution.json').exists(), 'Use a new run_id'
    manifest_path = VR01 / 'inputs/20261229_gpu0_features/export_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert (manifest['train_rate'], manifest['test_rate'], manifest['partial']) == (6, 1, False)
    fit_path = VR01 / 'results/20261229_review/fit/analysis.json'
    fit = json.loads(fit_path.read_text())['fits']['B3']
    train = load_rows(VR01 / 'inputs/20261229_gpu0_features/train_features.jsonl.gz')
    train_audit = audit_split('train', train, 6, manifest)
    qtrain = b3(train, fit)
    train_mask = qtrain < THRESHOLD
    inside_train, _ = labels(train)
    raw_train = np.array([r['inout_score'] for r in train])[train_mask]
    settings = select_thresholds(raw_train, inside_train[train_mask])
    setting_report = dict(selected_from='official train rate-6 B3-unpointed only', b3_threshold=THRESHOLD,
                          train_point_count=int((~train_mask).sum()), train_unpointed_count=int(train_mask.sum()),
                          settings=settings,
                          training_results={s['name']:state_stats(inside_train[train_mask], actions(raw_train,s)) for s in settings['dual']})
    save(output / 'train_selection.json', setting_report)
    # The selection artifact is written before test rows are loaded or scored.
    test = load_rows(VR01 / 'inputs/20261229_gpu0_features/test_features.jsonl.gz')
    test_audit = audit_split('test', test, 1, manifest)
    original = load_rows(VR01 / 'inputs/c_k50_predictions.jsonl.gz')
    for a,b in zip(test, original):
        assert (a['path'], a['head_index'], a['prediction_xy'], a['inout_score']) == (b['path'], b['head_index'], b['prediction_xy'], b['inout_score'])
    qtest = b3(test, fit)
    if args.stage in ['A', 'all']:
        a = stage_a(test, qtest, settings, output)
        print('A:', json.dumps(dict(main=a['methods']['dual_0.10'], passes=a['passes']), ensure_ascii=False))
    if args.stage in ['B', 'all']:
        b = stage_b(test, qtest, output)
        print('B:', json.dumps(b, ensure_ascii=False))
    files = [Path(__file__), LOCAL/'PLAN.md', fit_path, manifest_path,
             ROOT/'cscwd_v0/results/t1_track_recovery.json']
    save(output / 'execution.json', dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
         git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
         branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
         command=' '.join(__import__('sys').argv), python=platform.python_version(), numpy=np.__version__,
         train_audit=train_audit, test_audit=test_audit,
         checkpoint_sha256=manifest['request']['router_checkpoint']['sha256'],
         base_execution=manifest['base_git_head'], source_selection=manifest['request']['source_selection'],
         sha256={str(p.relative_to(ROOT)):sha(p) for p in files}))


if __name__ == '__main__':
    main()
