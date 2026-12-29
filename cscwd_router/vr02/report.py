"""Render the frozen VR-02 results without selecting new operating points."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def pct(v):
    return '—' if v is None else f'{100*v:.2f}%'


def interval(v, factor=100):
    return '—' if v is None else f'[{factor*v[0]:.2f}, {factor*v[1]:.2f}]'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    p=args.output
    a=json.loads((p/'A_results.json').read_text())
    b=json.loads((p/'B_results.json').read_text())
    selection=json.loads((p/'train_selection.json').read_text())
    audit=json.loads((p/'independent_audit.json').read_text())
    root=Path(__file__).resolve().parents[2]
    run=json.loads((p/'execution.json').read_text())
    methods=b['methods']
    base=methods['B3_single']
    missed=audit['b3_unrecovered_posthoc']
    lines=[
        '# VR-02 · 未报点状态与同人重入的 CPU 验证', '',
        '**A、B 均未通过预设效果门槛。保留 B3 单帧基线，停止扩展本轮分级状态与两项历史机制。** A 给出了额外状态信息，但主点风险超标。B 的两帧确认以少报和延迟换取部分降险，EMA 未降低画外误报且减少恢复事件。', '',
        '## 身份、协议与证据', '',
        f'- run_id：`{p.name}`；执行起点 `{run["git_head"]}`，分支 `{run["branch"]}`。冻结 GR-02 C、VAT ViT-L K50、epoch 0，底座仍是既有 test-selected 权重；未重训、未运行 GPU、未修改服务器。',
        '- [预先固定的协议](../../PLAN.md) 在本轮 test 统计前写入；主点、风险水平、两项历史机制、参数与停止条件此后未改。全部阈值仅从 train 选择，test 不用于参数选择或新增工作点。',
        f'- train rate-6：22,641 查询 / 15,169 画内；test rate-1：31,978 查询 / 20,655 画内。注释与特征 SHA、逐查询顺序/标签、原坐标及原预测 SHA 核验通过。[执行记录](execution.json)',
        '- B3 从 VR-01 `fits.B3` 保存的标准化参数和系数重建，不重新拟合。报点阈值固定 `0.5717840185784613`，test 13,836 点，正确 10,816、画内偏离 1,657、实际画外 1,363，总错 3,020；覆盖 43.27%，联合风险 21.83%。',
        f'- A、B 都保留原预测坐标。联合正确要求 GT 画内且 L2 ≤ 0.1，正确判断画内/画外不计为落点命中。以视频片段为簇重采样 2,000 次（seed 0），每次按汇总计数重算比率。A 使用有未报点查询的 {a["bootstrap_clips"]} 个片段，另 {b["bootstrap_clips"]-a["bootstrap_clips"]} 个片段没有此类查询。B 使用全部 {b["bootstrap_clips"]} 个片段，差值按视频配对。',
        f'- [独立标量审计](independent_audit.json) 重算全部 11 项状态规则、95,934 个时间决策及全部事件。B3 分数最大差 `{audit["max_b3_score_absolute_difference"]:.3g}`，所有决策与计数一致。', '',
        '## A：状态信息的收益和代价', '',
        '固定未报点 18,142 条：GT 画内 8,182、画外 9,960。全部解释为画外会误判这 8,182 条。以下所有状态覆盖均以 18,142 为分母，状态风险以实际给出状态的数量为分母；原 13,836 报点集合完全不变。', '',
        '| 状态规则 | 正确状态 | 错误状态 | 暂缓 | 状态覆盖 | 状态风险 | 风险 95% 区间 |',
        '|---|---:|---:|---:|---:|---:|---|']
    names={'defer_all':'全部暂缓','raw_binary_0_5':'原始分数 ≥ 0.5 二分类',
           'raw_binary_train_min':'train 最小错误单阈值二分类', 'dual_0.05':'双阈值，train 目标 5%',
           'dual_0.10':'双阈值，train 目标 10%（主点）'}
    for name,label in names.items():
        s=a['methods'][name]
        risk_interval='—' if s['risk_ci95'] is None else interval(s['risk_ci95'])+'%'
        lines.append(f'| {label} | {s["correct"]:,} | {s["wrong"]:,} | {s["defer"]:,} | {pct(s["coverage"])} | {pct(s["risk"])} | {risk_interval} |')
    mainpoint=a['methods']['dual_0.10']
    setting=next(s for s in selection['settings']['dual'] if s['target_risk']==.1)
    lines += ['',
        f'主点低端阈值 `{setting["low"]!r}` 报画外，高端阈值 `{setting["high"]!r}` 报画内，中间暂缓；train 未报点 11,321 条中输出 5,255 条，错误率 9.99%。test 实际输出 6,919 条（全 test 的 {pct(6919/31978)}），多提供 6,113 个正确状态，同时引入 806 个错误状态。未报点内覆盖 {pct(mainpoint["coverage"])}，95% 区间 {interval(mainpoint["coverage_ci95"])}%；风险 {pct(mainpoint["risk"])}，区间上界 15.51%，未达到预先固定的 10% 上限。', '',
        '| 主点按 GT 分组 | 分母 | 状态正确 | 状态错误 | 暂缓 |',
        '|---|---:|---:|---:|---:|']
    for truth,label in [('1','实际画内'),('0','实际画外')]:
        s=mainpoint['by_truth'][truth]
        lines.append(f'| {label} | {s["denominator"]:,} | {s["correct"]:,} | {s["wrong"]:,} | {s["defer"]:,} |')
    lines += ['',
        '主点“报画外”共 5,406 条，其中正确 4,805、错 601，风险 11.12%；“报画内”共 1,513 条，其中正确 1,308、错 205，风险 13.55%。两端均超过 10%。状态正确的 1,308 个画内查询并未因此取得可靠坐标，不能加到 10,816 个正确报点中。原报点中的 3,020 个错误也没有被 A 撤回或修复。', '',
        f'train 最小错误单阈值为 `{selection["settings"]["binary_train_min_error"]!r}`，test 错误率 26.79%；比 0.5 阈值少错 334 条，但仍不可视为可靠状态。双阈值 5% 预设点总体风险降到 2.52%，只覆盖未报点 14.01%，仍暂缓 85.99%；其“报画内”端风险为 9.28%，并非两端都实现 5% 风险。低风险主要靠放弃多数查询取得。', '',
        '### 全部预设风险工作点', '',
        '| train 目标 | 画外阈值 ≤ | 画内阈值 ≥ | train 状态覆盖 | test 状态覆盖 | test 正确 / 错误 / 暂缓 | test 风险 |',
        '|---|---|---|---:|---:|---|---:|']
    for s in selection['settings']['dual']:
        tr=selection['training_results'][s['name']]
        te=a['methods'][s['name']]
        low='无输出' if s['low'] is None else f'{s["low"]:.9f}'
        high='无输出' if s['high'] is None else f'{s["high"]:.9f}'
        lines.append(f'| {pct(s["target_risk"])} | {low} | {high} | {pct(tr["coverage"])} | {pct(te["coverage"])} | {te["correct"]:,} / {te["wrong"]:,} / {te["defer"]:,} | {pct(te["risk"])} |')
    lines += ['',
        '25%、30% 点的两端原候选重叠，按预设 0.5 分界裁开，因此覆盖曲线不强制单调；没有按 test 删除劣点或重新优化阈值。所有阈值完整精度和 train 分组统计见 [train_selection.json](train_selection.json)。1% 点在 test 仅输出 441 个画外状态，观察到零错，簇重采样区间退化为零，不构成未见视频源上的零风险保证。', '',
        '![状态风险与覆盖](A_risk_coverage.png)', '',
        '**A 建议：停止本轮可靠分级增益主张。** 有额外正确状态，但未满足“≥25% 未报点覆盖且 ≤10% 风险”的预定实用标准。严格拒答可以保留为描述性取舍，不继续加复杂估计器，也不把拒答本身当作贡献。', '',
        '## B：同人身份与恢复', '',
        '### 身份映射已验证', '',
        '- 本地起初缺少轨迹；只读服务器并下载 T1 的 test track JSON 与 298 份原生 test 人物 CSV，未写服务器。track SHA 和原始标注 manifest SHA 均与 `cscwd_v0/results/t1_track_recovery.json` 完全一致。',
        '- 人物 ID 来自原生标注文件名，在片段内有效。先用 CSV 原始未裁剪头框复现旧预处理的 11 帧端点填充卷积，再裁剪；只用同帧框建立唯一一一映射。匹配过程不使用 gaze 或 inout，匹配后逐条复核标签。',
        f'- 全部 131 视频、298 轨迹、13,127 图像帧、31,978 人物帧对齐；缺失 0、歧义 0、断帧 0；框的最大绝对差 {b["identity"]["max_box_absolute_error_pixels"]:.3g} 像素。[身份审核](B_identity_audit.json) · [逐查询映射](B_identity_map.csv)',
        '- 没有把 head_index 当跨帧 ID。原生轨迹属于离线评测分组，不证明在线跟踪能力。既有缓存依赖 benchmark 含未来邻帧的平滑 GT 头框；新增决策只用过去和当前预测，整体输入流水线不能因此称为完全因果的在线系统。', '',
        '### 固定机制与事件分母', '',
        '- `B3_single`：当前 B3 达到原阈值即报当前原坐标。`confirm2`：当前和上一连续帧均达到原阈值；起点暂缓。`ema_0_5`：当前 B3 与上一 EMA 各占一半，EMA 达到同一阈值即报当前原坐标；起点 EMA 等于当前分数。换轨/断帧重置，标注状态仅用于评测。',
        f'- 251 个相邻 GT 画外→画内事件，分布于 {audit["event_videos"]} 个视频；{audit["events_shorter_than_3_frames"]} 个事件可观察画内段不足 3 帧。全部事件均计入分母，不要求连续 3 帧成功。从重入到再次画外/轨迹结束前找第一个正确报点，无成功记未恢复；不因 GT 坐标跳变另切窗口。',
        '- 延迟单位为原始帧，未换算秒。成功事件的均值与共同成功事件的配对时延一起报，避免因少恢复难例而显得更快；失败事件另记可观察画内段长度作为受限等待值。此值受观察窗口长度影响，须结合未恢复率。正常画内为 GT 画内且不在重入后前 5 帧，共 19,431 条。', '',
        '| 规则 | 报点 | 画外误报 / 11,323 | 画内报点 / 20,655 | 正确点 | 正常画内覆盖 | 未恢复 / 251 | 成功事件均值时延 |',
        '|---|---:|---|---|---:|---:|---|---:|']
    for name,s in methods.items():
        lines.append(f'| {name} | {s["points"]:,} | {s["outside_points"]:,} ({pct(s["outside_false_point_rate"])}) | {s["inside_points"]:,} ({pct(s["inside_coverage"])}) | {s["correct_points"]:,} | {pct(s["normal_coverage"])} | {s["unrecovered"]} ({pct(s["unrecovered_rate"])}) | {s["recovered_delay_frames"]["mean"]:.3f} 帧 |')
    lines += ['',
        '| 机制减 B3 | 画外误报率差（百分点） | 正常覆盖差（百分点） | 正确点相对变化 | 未恢复率差（百分点） | 共同成功平均时延差（帧） |',
        '|---|---|---|---|---|---|']
    for name in ['confirm2','ema_0_5']:
        s=methods[name]; ci=s['vs_B3']
        lines.append(f'| {name} | {100*(s["outside_false_point_rate"]-base["outside_false_point_rate"]):+.3f} {interval(ci["outside_false_point_rate_delta_ci95"])} | {100*(s["normal_coverage"]-base["normal_coverage"]):+.3f} {interval(ci["normal_coverage_delta_ci95"])} | {-100*s["correct_point_relative_loss"]:+.3f}% {interval(ci["correct_points_relative_delta_ci95"])} | {100*(s["unrecovered_rate"]-base["unrecovered_rate"]):+.3f} {interval(ci["unrecovered_rate_delta_ci95"])} | {s["common_delay_delta_frames"]["mean"]:+.3f} {interval(ci["common_delay_delta_frames_ci95"],1)} |')
    lines += ['',
        '表中方括号为视频配对 95% 区间。两机制分别与 B3 在 157、156 个共同恢复事件上配对。`confirm2` 没有新增恢复事件，丢失 5 个；EMA 没有新增恢复事件，丢失 6 个。受限等待均值由 B3 的 13.570 帧增加到 14.482、14.578 帧，差值区间分别 [0.589, 1.291]、[0.613, 1.472] 帧。', '',
        '| 机制 | 撤回正确点 | 撤回错误点 | 新增正确点 | 新增错误点 | 正常正确点净损失 |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ['confirm2','ema_0_5']:
        s=methods[name]
        lines.append(f'| {name} | {s["removed_correct"]} | {s["removed_errors"]} | {s["added_correct"]} | {s["added_errors"]} | {base["normal_correct_points"]-s["normal_correct_points"]} |')
    lines += ['',
        '两帧确认的画外误报少 123 个，相对降 9.02%，低于预定 10%；正确点少 395 个（3.65%，高于允许 2%），正常覆盖降 2.43 个百分点（高于允许 2），共同恢复平均慢 1.127 帧（高于允许 1）。这是一项有明确少报代价的降险结果，不能说明恢复增强。EMA 画外误报多 4 个，联合错误多 22 个、正确点少 82 个，未恢复增加 2.39 个百分点，平均慢 1.135 帧；画外误报差的区间跨零，恢复损害的区间为正。', '',
        '**B 建议：移除本轮两项历史机制，不进入复杂时间模型或 UI。** 本轮同时记录收益、损害和未恢复事件，预定标准均失败。结果限于这些机制、冻结模型与 VAT，不能推广为所有历史信息都无用。VAT 事件称为“画内重入”，不称为真实遮挡恢复。', '',
        '![恢复与误报取舍](B_tradeoffs.png)', '',
        f'**验收补充（事后分析）**　B3 未恢复的 {missed["total"]} 次事件中，{missed["raw_hit_suppressed"]} 次至少出现过一个正确的原始坐标，但正确坐标均未通过筛选。另 {missed["no_raw_hit"]} 次全程没有正确坐标。分组使用真实标注，只说明固定坐标下的潜在空间，无法据此估计在线可挽回的次数。见[独立复算](independent_audit.json)。', '',
        '## 交付边界与下一步', '',
        '- **已实现、已验证**：固定 B3 重建、train-only 阈值选择、状态分组/曲线、原生逐人映射、因果决策回放、事件/正常覆盖指标、逐视频配对区间、独立审计。完整数值见 [A_results.json](A_results.json)、[B_results.json](B_results.json)，逐视频/逐事件及逐查询决策 CSV 同目录。',
        '- **停止**：本轮高覆盖可靠状态主张、两帧确认/EMA 恢复增益、进一步 test 调参、B4/B5 扩展、原型。A 没有做可撤回报点的对照，故没有减少固定报点错误的结论。',
        '- **待核实**：全在线流水线与新增开销、真实跟踪、真实遮挡、外部视频源风险与复杂时间机制。没有运行 K100、ChildPlay、UI、端云或 GPU。原底座选模仍沿用 test-selected，不视为全流程盲测。',
        '- 第五章后续方向见[研究决策 D016](../../../../research/DECISIONS.md)。', '',
        '复现见 [README](../../README.md)。图只呈现预先固定工作点，不依据 test 选择新阈值。']
    (p/'REPORT.md').write_text('\n'.join(lines)+'\n')
    # Export scientific figures; labels are English to avoid host font dependency.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':180})
    fig,ax=plt.subplots(figsize=(7.8,4.7),layout='constrained')
    for setting in selection['settings']['dual']:
        s=a['methods'][setting['name']]
        x,y=100*s['coverage'],100*s['risk']
        lo,hi=[100*v for v in s['risk_ci95']]
        color='#d35d3b' if setting['target_risk']==.1 else '#315b7a'
        ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',color=color,capsize=3)
        offset=(-2,13) if setting['target_risk']==.01 else (12,3) if setting['target_risk']==.02 else (5,6)
        ax.annotate(f'{100*setting["target_risk"]:.0f}%',(x,y),xytext=offset,textcoords='offset points',fontsize=9)
    for name,marker,label in [('raw_binary_0_5','s','Raw score >= 0.5'),('raw_binary_train_min','^','Train min-error binary')]:
        s=a['methods'][name]
        ax.scatter(100,100*s['risk'],marker=marker,label=label,color='#777777')
    ax.axhline(10,ls='--',color='#c17050',lw=1)
    ax.axvline(25,ls=':',color='#999999',lw=1)
    ax.set(xlabel='State coverage among 18,142 unpointed queries (%)',ylabel='State error among answered queries (%)',
           title='A: Frozen train thresholds; test risk and clip-bootstrap 95% intervals',xlim=(-2,105),ylim=(-1,36))
    ax.text(2,33,'Labels: prespecified train risk targets\nNo interpolation or test selection',fontsize=9)
    ax.legend(loc='lower right',fontsize=9)
    fig.savefig(p/'A_risk_coverage.png');fig.savefig(p/'A_risk_coverage.pdf');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.6),layout='constrained')
    labels=['B3','Confirm2','EMA 0.5'];colors=['#315b7a','#d29245','#b8534c']
    for ax,field,title,scale in [(axs[0],'outside_false_point_rate','Outside false-point rate (%)',100),
                                (axs[1],'normal_coverage','Normal inside coverage (%)',100),
                                (axs[2],'unrecovered_rate','Unrecovered reentry events (%)',100)]:
        values=[methods[k][field]*scale for k in methods]
        ax.bar(labels,values,color=colors,width=.65)
        for i,v in enumerate(values): ax.text(i,v+.4,f'{v:.2f}',ha='center',fontsize=9)
        ax.set(title=title,ylim=(0,max(values)*1.2))
    fig.suptitle('B: Less reporting and slower reentry did not pass the fixed utility criteria')
    fig.savefig(p/'B_tradeoffs.png');fig.savefig(p/'B_tradeoffs.pdf');plt.close(fig)
    print(str(p/'REPORT.md'))


if __name__=='__main__':
    main()
