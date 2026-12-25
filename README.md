# 硕士研究项目

新会话从 [项目约定](AGENTS.md)、[研究导航](research/INDEX.md) 和 [当前状态](research/STATUS.md) 开始。学位论文见 [三级目录](thesis/OUTLINE.md)。沿用当前工作分支，按目录管理不同工作。

## 早期 MM rebuttal 环境记录

以下是历史说明，保留用于追溯。

1. 当时的开发分支为 v1。
2. 本地环境只用于修改代码，真实的运行，我会在服务器pull代码之后手动运行，并给你反馈运行结果
3. 本次任务主要是进行rebuttal，我的论文、论文附件、以及评审意见都放在了rebuttal目录
4. 我已经在服务器`fb@3090.lab`(已经在本地配置了密钥登陆)以下位置下载了gooreal数据集，但是ChildPlay-gaze数据集因为无法访问youtube所以还没有下载
```
fb@nise-server:/newhome/fb/dataset/gooreal_data$ tree
.
├── gooreal.zip
├── oneshotrealhumansNew.pickle
├── testrealhumansNew.pickle
├── testrealhumansSparsedNew.pickle
├── valrealhumansNew.pickle
├── wget-log
├── wget-log.1
├── wget-log.2
├── wget-log.3
└── wget-log.4
```
