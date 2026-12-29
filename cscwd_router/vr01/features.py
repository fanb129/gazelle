"""Inference-only summaries; each support map belongs to the queried person."""
import numpy as np


def summaries(heatmap, support, kept):
    heatmap = np.asarray(heatmap, dtype=float)
    support = np.asarray(support, dtype=float)
    kept = np.asarray(kept, dtype=bool)
    h, w = heatmap.shape
    sh, sw = support.shape
    py, px = np.unravel_index(heatmap.argmax(), heatmap.shape)
    # Second candidate lies outside radius 0.1 in normalized image coordinates.
    yy, xx = np.indices(heatmap.shape)
    separated = np.hypot((xx-px)/w, (yy-py)/h) > .1
    candidate = np.where(separated, heatmap, -np.inf)
    qy, qx = np.unravel_index(candidate.argmax(), heatmap.shape)
    sy, sx = min(sh-1, py*sh//h), min(sw-1, px*sw//w)
    qsy, qsx = min(sh-1, qy*sh//h), min(sw-1, qx*sw//w)
    ry, rx = np.unravel_index(support.argmax(), support.shape)
    hp = np.maximum(heatmap, 1e-12); hp = hp/hp.sum()
    sp = np.maximum(support, 1e-12); sp = sp/sp.sum()
    patch_h, patch_w = h//sh, w//sw
    if (patch_h*sh, patch_w*sw) != (h,w) or kept.shape != support.shape:
        raise ValueError('requires aligned heatmap and Router grid')
    down = hp.reshape(sh,patch_h,sw,patch_w).sum(axis=(1,3))
    local_h = hp[max(0,py-1):py+2,max(0,px-1):px+2].sum()
    local_s = support[max(0,sy-1):sy+2,max(0,sx-1):sx+2].sum()
    return dict(heatmap_peak=float(heatmap[py,px]), heatmap_peak_mass_3x3=float(local_h),
        heatmap_entropy_normalized=float(-np.sum(hp*np.log(hp))/np.log(hp.size)),
        heatmap_second_peak=float(heatmap[qy,qx]), heatmap_peak_margin=float(heatmap[py,px]-heatmap[qy,qx]),
        heatmap_peak_distance=float(np.hypot((qx-px)/w,(qy-py)/h)),
        router_peak_support=float(support[sy,sx]), router_peak_mass_3x3=float(local_s),
        router_peak_percentile=float(np.mean(support <= support[sy,sx])),
        router_candidate_margin=float(support[sy,sx]-support[qsy,qsx]),
        router_peak_distance=float(np.hypot((rx+.5)/sw-px/w,(ry+.5)/sh-py/h)),
        router_entropy_normalized=float(-np.sum(sp*np.log(sp))/np.log(sp.size)),
        router_heatmap_overlap=float(np.sum(down*support)), router_peak_kept=float(kept[sy,sx]))


def predict_fit(rows, fit):
    """Evaluate exported logistic coefficients without adding a server dependency."""
    if 'conditional_localization' in fit:
        return predict_fit(rows,fit['inside'])*predict_fit(rows,fit['conditional_localization'])
    x=np.array([[r[f] for f in fit['features']] for r in rows])
    z=((x-np.array(fit['scaler_mean']))/np.array(fit['scaler_scale'])) @ np.array(fit['coefficients'])+fit['intercept']
    return np.exp(-np.logaddexp(0,-z))
