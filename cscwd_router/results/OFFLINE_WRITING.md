# 写作资产已在本机保存

2026-11-25完成同步。大文件位于`/Users/fanb/src/gazelle/cscwd_router/results/local_artifacts_20261125/`，该目录使用单独`.gitignore`排除全部数据和权重，仅保留忽略规则入Git。小报告、最终PNG/SVG、案例JSON和索引使用Git保存。

## 可直接使用的内容

- `../latex/CORE_DRAFT_ZH.md`：表1–6的实际数据及来源；新增GOO零样本表。
- `QUALITATIVE_FIGURES.md`及`../latex/figures/final{,_inframe3}_seed0/`：两套真实图，共12张PNG、12张SVG、20个便携案例；人物support、实际mask、热图与GT可离线重排。已补齐11张去重高清原图。
- `OFFLINE_WRITING_MANIFEST.json`：104个远端工件，4,218,514,743字节，逐文件源路径→本机路径→SHA。包括4个冻结预训练骨干、55个任务/初始化/必要恢复权重、24份逐查询预测gzip、4份GOO固定案例npz、11张高清原图和GF/VAT/GOO标注。
- `OFFLINE_GOO_RGB_MANIFEST.json`：全部2,146张GOO test原图，1,868,206,378字节；包含原zip成员路径和逐图SHA。实际图像在`local_artifacts_20261125/gooreal_data/`，同目录附原始test pickle与预处理JSON。
- `OFFLINE_NATIVE_SOURCE_MANIFEST.json`：331份DINOv2/v3 Python源码已保存于`local_artifacts_20261125/native_source/`，两棵评测源码树SHA与服务器一致。项目本身的方法代码保留在当前Git分支。

前两份数据清单合计6,086,721,121字节（约6.09GB），另外保存原生源码及GOO标注副本。GF/VAT写作用的选定原图与全部已导出的案例均已保存。

## 已执行的离线核对

104个远端工件全部通过源文件和本机副本SHA核对；GOO原图逐图SHA一致。40个便携案例/RGB引用SHA通过，补充组在CPU离线重绘12个PNG/SVG并查看机制图。GOO四个模型的逐查询原始均值在本地重新聚合，与服务器最终指标完全一致；2,146条本地标注再次对照原始pickle，全部RGB路径存在。详情见`offline_writing_checks.json`。

本机制图重绘命令：

```bash
cd /Users/fanb/src/gazelle
MPLCONFIGDIR=/private/tmp/gazelle-mpl XDG_CACHE_HOME=/private/tmp/gazelle-cache python \
  cscwd_router/code/scripts/render_final_visualizations.py \
  --manifest cscwd_router/results/final_visualizations_inframe3_seed0/manifest.json \
  --output-dir /private/tmp/gazelle-offline-writing-figures
```

GOO原始指标离线核对命令（副本输出，保留Git中的原报告）：

```bash
cd /Users/fanb/src/gazelle
cp -R cscwd_router/results/gooreal_zero_shot_seed0 /private/tmp/gazelle-offline-gooreal-check
python cscwd_router/code/scripts/summarize_gooreal.py \
  --report-root /private/tmp/gazelle-offline-gooreal-check \
  --artifact-root-mirror /Users/fanb/src/gazelle/cscwd_router/results/local_artifacts_20261125/server
```

数据同步入口为`../code/scripts/sync_writing_assets.py --include-backbones`和`sync_gooreal_images.py`。服务器维护期间无需重新执行。大文件保持本机归档，不执行`git add -f`；新机器要复制归档目录和Git仓库，并按manifest定位原绝对路径的镜像。

## 2026-11-27 补充备份

补充实验的21个新工件（17个PT、4份预测gzip）已下载至 `local_artifacts_20261127/`，共347,012,988字节，逐项路径／SHA见 `overnight_backup_20261127.json`。四个原始报告位于 `overnight_20261126/`，结论见 `W20_OVERNIGHT_REVIEW.md`；原11月25日备份及清单保留。AP试验最终采用原模型，新增无条件GF/VAT权重、训练末态与逐查询输出均已离线保存。
