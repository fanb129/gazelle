"""Render the full VR-01 comparison from saved, audited analysis results."""
import argparse
import json
from pathlib import Path


def percent(value):
    return '—' if value is None else f'{100*value:.2f}%'


def main(directory):
    directory=Path(directory)
    a=json.loads((directory/'analysis.json').read_text())
    names=['B1','B2_entropy','B2_full','B3','B4','B5','B4_shuffled']
    if not all(n in a['fits'] for n in ['B2_full','B3','B4','B5','B4_shuffled']):
        raise ValueError('full report requires real train/test features and all planned fits')
    points={(p['method'],p['target_coverage']):p for p in a['points']}
    primary={n:points[n,.5] for n in names}
    strongest=min(['B1','B2_entropy','B2_full','B3'],key=lambda n:primary[n]['risk'])
    comparisons={(c['method'],c['baseline'],c['coverage']):c for c in a['comparisons']}
    main_comparison=comparisons['B4',strongest,.5]
    increment=comparisons['B4','B3',.5]
    e=main_comparison['relative_risk_reduction']
    numeric_target=e is not None and e>=.1
    lines=[
        '# VR-01 · 完整特征与轻量可靠性对照',
        '',
        f"主要覆盖率 50% 下，最强简单对照为 **{strongest}**，错误率 **{percent(primary[strongest]['risk'])}**；"
        f"B4 为 **{percent(primary['B4']['risk'])}**，相对降险 **{percent(e)}**。"
        f"主要点 ≥10% 的数值门槛{'达到' if numeric_target else '未达到'}。"
        '跨视频稳定性、Router 独立增量与额外在线开销仍须结合下表判断，不能只依据总体单点作决定。',
        '',
        '## 数据和口径',
        '',
        '固定完整 GR-02 C：DINOv3 ViT-L/16、ggsf/sasa、K50、VAT seed0，原执行版本 8560767。'
        'FP32 张量并沿用原准确率脚本的 TF32 后端默认值；模型、检查点和原始坐标均冻结。',
        '',
        f"原完整 test {a['audit']['persons']:,} 个查询，{a['audit']['clips']} 个片段、"
        f"{a['audit']['source_programs']} 个来源节目；官方 train rate-6 {a['audit']['train']['persons']:,} 个查询。"
        '按 path + head_index 核对身份、标签、顺序与唯一性；新 test 特征已与原预测逐行核对。',
        '',
        f"冻结检查点 SHA `{a['protocol']['base_checkpoint']['sha256']}`，原选中 epoch "
        f"{a['protocol']['selection']['epoch']}（零起算）。底座沿用原 test-selected 选模；新增估计器只用 train 拟合。",
        '',
        '联合命中为真值画内且原始坐标 L2 ≤0.1；画外报点为联合错误。覆盖率分母为所有查询，'
        '风险分母为所报点。test 全局排序仅用于离线等报点数比较。'
        '既定主要点 50%，辅助点 10/20/30/40/60/75/100%；未按结果改选工作点。',
        '',
        f"原始 L2={a['metrics']['l2']:.12f}，逐人 AUC 汇总={a['metrics']['auc']:.12f}，"
        f"AP={a['metrics']['inout_ap']:.12f}。L2 由坐标复算，AP 由全体连续分数复算；"
        'AUC 是保存的逐查询标量汇总，未从热图重新计算。',
        '',
        '## 等报点数的主要比较',
        '',
        '| 方法 | 报点数 | 联合错误率 | 实际画外报点 | 画内偏离报点 | 画内查询覆盖 | 画外查询报点率 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in names:
        p=primary[n]
        lines.append(f"| {n} | {p['count']:,} | {percent(p['risk'])} | {p['actual_outside']:,} | "
                     f"{p['inside_miss']:,} | {percent(p['inside_coverage'])} | {percent(p['outside_coverage'])} |")
    lines+=['','![Risk–coverage and error composition](risk_coverage.png)','',
            '| 覆盖目标 | '+' | '.join(names)+' |',
            '|---|'+'---:|'*len(names)]
    for coverage in a['protocol']['coverages']:
        lines.append(f'| {coverage:.0%} | '+' | '.join(percent(points[n,coverage]['risk']) for n in names)+' |')
    lines+=['','## Router、分层及同维数消融','',
            '| 比较（候选−对照） | 风险差/百分点 | 相对降险 | 片段簇 95% 区间/百分点 | 节目簇 95% 区间/百分点 |',
            '|---|---:|---:|---|---|']
    pairs=list(dict.fromkeys([('B4','B3'),('B5','B4'),('B4','B4_shuffled'),('B4',strongest),('B5',strongest)]))
    for x,y in pairs:
        c=comparisons[x,y,.5]
        clip=c['clip_bootstrap']['risk_delta_ci95'];program=c['program_bootstrap']['risk_delta_ci95']
        lines.append(f"| {x}−{y} | {c['risk_delta_pp']:+.3f} | {percent(c['relative_risk_reduction'])} | "
                     f"[{100*clip[0]:+.3f}, {100*clip[1]:+.3f}] | [{100*program[0]:+.3f}, {100*program[1]:+.3f}] |")
    b=increment['clip_bootstrap']
    lines+=['',f"B4 对 B3：两方法均有报点的 {b['groups_both_selected']} 个片段中，"
            f"B4 风险更低 {b['first_lower_risk_groups']} 个、更高 {b['first_higher_risk_groups']} 个、"
            f"相同 {b['equal_risk_groups']} 个。2,000 次成对簇 bootstrap、seed0；固定原始选择集合，"
            '重采样时覆盖会变化。来源节目分组只作更粗的敏感性分析，不将相邻帧视为独立样本。',
            '',
            'B3/B4 是相同正则和预算的线性估计器，分别 8/16 个系数（含截距）；'
            'B4_shuffled 也为 16 个系数，分别在 train/test 内打乱整组 Router 特征。'
            'B5 为两个估计器，共 32 个系数，条件定位只用画内 train 监督。'
            '所有特征均为推理可得统计，GT、L2、AUC 和真值覆盖量不作输入。',
            '',
            '## 训练侧阈值与概率校准','',
            '以下阈值仅由拟合后的 train 分数确定；训练内覆盖并非独立校准验证，'
            'test 实际覆盖与上面的严格等报点数表分开报告。乱序方法仅为离线消融。','',
            '| 方法 | train 阈值 | train 实际覆盖 | test 实际覆盖 | test 错误率 |',
            '|---|---:|---:|---:|---:|']
    for p in a['train_threshold_points']:
        if p['train_target_coverage']==.5:
            lines.append(f"| {p['method']} | {p['threshold']:.8g} | {percent(p['train_actual_coverage'])} | "
                         f"{percent(p['coverage'])} | {percent(p['risk'])} |")
    lines+=['','| 方法 | 错误识别 AUROC | 联合命中 Brier | ECE（固定 10 箱） |',
            '|---|---:|---:|---:|']
    for n in names:
        cal=a['probability_calibration'].get(n)
        lines.append(f"| {n} | {a['error_detection_auroc'][n]:.6f} | "+
                     (f"{cal['brier']:.6f} | {cal['ece10']:.6f} |" if cal else '— | — |'))
    lines+=['','## 成本与验收状态','',
            f"本地完整分析耗时 {a['offline_seconds']:.2f} s。各拟合的监督样本数、系数、标准化参数、"
            '迭代次数与时间均保存在 analysis.json。此耗时不代替在线开销。',
            '',
            '**在线额外耗时待核实。** 当前导出按用户指定共用 GPU 0，导出吞吐不能代替同卡同批量、'
            '含特征和判断的净前向增量。≤5% 门槛须另行测量，视频恢复、UI 等也未在本轮实施。',
            '',
            '主要点的数值门槛、跨覆盖率方向、B4−B3/乱序控制和分组区间都需交 Master 合并判断。'
            'Router 无稳定独立增益时，按既定停止条件去掉该贡献，不据总体筛选收益自动扩大范围。',
            '',
            '## 原始证据','',
            '[analysis.json](analysis.json) · [工作点](workpoints.csv) · [曲线数据](risk_coverage.csv) · '
            '[训练侧阈值](train_thresholds.csv) · [逐片段对照](clip_workpoints.csv)。'
            '完整特征及导出 manifest 留在输入目录和服务器；SHA、执行版本和 source identity 见 analysis.json。','']
    (directory/'REPORT.md').write_text('\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('result_dir');main(parser.parse_args().result_dir)
