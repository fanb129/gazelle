# GazeLLE正式会议版正文与附录

2026-11-25从CVF官方页面下载，供离线核对GOO评测设置。原PDF保持不变；正文11页，单独附录10页。原链接、SHA和代码核查记录位于`../../results/gazelle_goo_protocol_sources.json`。

- `gazelle_cvpr2025_main.pdf`：PDF第5页§4的指标/输入设置；第6页§4.1 Cross-dataset Results与Table5明确GF训练后不微调评测GOO；第7页Figure3图注再次确认。
- `gazelle_cvpr2025_supplement.pdf`：全文核对§6–15，GOO只在PDF第8页§15和第9页Figure9出现，为定性结果；没有补充GOO训练配方、测试文件名或样本数。

当前实验决定见`../../GOOREAL_PROTOCOL.md`：保持已完成的GF→GOO零样本评测，不实施之前讨论的目标域迁移训练。
