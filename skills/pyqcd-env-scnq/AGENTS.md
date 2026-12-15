# AGENTS.md — pyqcd-env-scnq

SC 集群（`login02` / `kshctest` / `kshdtest01`，DTK 25.04.2 / gfx906）上的 PyQCD
环境复现技能。

- 规范全文：`SKILL.md`
- 按需读取：`references/environment-facts.md`（硬件/分区/解释器/动态库指纹）、
  `references/kupl-build.md`（LP64 OpenBLAS 与 KUPL 构建）
- 可执行模板：`scripts/scnq_job_template.sh`
- 硬边界：登录节点无 DCU、只做功能验证；性能数字一律来自 `kshctest`/`kshdtest01`
  作业；DCU 只用 `venv-torch` 的解释器；不改系统级配置。
- 上游环境快照：`configure/lib/scnq-v20261214`（本技能只记与 PyQCD 运行相关的差异）。
