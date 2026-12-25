# AGENTS.md — logs

仅存放日志与运行记录（如 `txt/json/log/tsv`）；图像、数据、脚本和安装文件统一归档于
`data/from-logs/`，文档统一归档于 `docs/from-logs/`。嵌套 `AGENTS.md` 作为目录治理例外保留。

## 批次索引

### 20261020-git-slimming - final - 2026-10-20 01:03:46 +0800
- 主任务: Git 历史大文件与 LFS 清理
- 日志文件: logs/v2026102001.txt
- 文件大小: 5962 bytes
- 触发原因: 任务完成
- 关键内容: 删除12个大文件及全部LFS历史内容，重写并同步main与88个标签；Gitee服务端GC待网页触发
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
### 20261020-git-slimming-gc-verify - final - 2026-10-20 01:08:39 +0800
- 主任务: Gitee GC 后远程物理删除复核
- 日志文件: logs/v2026102001-2.txt
- 文件大小: 3510 bytes
- 触发原因: 任务完成
- 关键内容: Gitee GC后旧main SHA仍可读取，逻辑删除完成但服务端物理回收未确认
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
### pyqcd-form-20261020 - final - 2026-10-20 01:21:15 +0800
- 主任务: PyQCD 2026-10-20 form 整改与功能复现
- 日志文件: logs/v2026102001-3.txt
- 文件大小: 5660 bytes
- 触发原因: 任务完成
- 关键内容: 清理现行标签形代码标识符，登记历史归档例外，完整回归 110 项通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## reference-review-20261020 - final - 2026-10-20 03:27:57 +0800
- 主任务: 审查新增参考文档与代码并合并修正
- 日志文件: logs/v2026102003.txt
- 文件大小: 6063 bytes
- 触发原因: 任务完成
- 关键内容: 修复 TMD ratio、NLO matching、Fourier 归一化及 fail-closed 数值门；全量 110 项通过；一致性验证因缺失大体积参考产物未执行
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## form-20261021 - final - 2026-10-21 04:01:36 +0800
- 主任务: PyQCD ~form 格式治理：登记参考库分析文档本地例外并补齐来源清单
- 日志文件: logs/v2026102104.txt
- 文件大小: 5037 bytes
- 触发原因: 任务完成
- 关键内容: 25 项 REFERENCE_DOC_MISPLACED 登记为本地例外 9，审计 0 未登记，全量测试 110 passed
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## form-20261021-refer - final - 2026-10-21 04:16:14 +0800
- 主任务: PyQCD ~form：迁移参考库分析文档并把 refer/git-rep 重建为 submodule
- 日志文件: logs/v202610210416.txt
- 文件大小: 5633 bytes
- 触发原因: 任务完成
- 关键内容: 25 个分析文档迁入 refer/git-rep/docs，4 个普通拷贝改为 submodule，审计 0 未登记，110 项回归通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## agent-config-tui-fix - final - 2026-10-21 22:54:55 +0800
- 主任务: debug co go 启动失败
- 日志文件: logs/v2026102122.txt
- 文件大小: 3230 bytes
- 触发原因: 任务完成
- 关键内容: 定位并修复 co go TUI 启动漏传 CODEX_BIN 的回归
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## form-audit-20261022 - final - 2026-10-22 01:34:44 +0800
- 主任务: PyQCD form 只读格式审计（main，无整改项）
- 日志文件: logs/v2026102201.txt
- 文件大小: 4504 bytes
- 触发原因: 任务完成
- 关键内容: form 审计通过：registered exceptions=1147 unexpected=0；110 passed/0 failed
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dev20-absorb-debug - final - 2026-10-22 03:09:58 +0800
- 主任务: dev20 外来内容吸收与胶子 TMD-PDF 全面 debug
- 日志文件: logs/v2026102203.txt
- 文件大小: 7011 bytes
- 触发原因: 任务完成
- 关键内容: 111 tests pass; source-resolved real conf6250 smoke; physical PDF remains blocked by missing soft/mixing/multi-scale data
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dev20-absorb-debug-2 - final - 2026-10-22 06:51:46 +0800
- 主任务: dev20 外来内容吸收与胶子 TMD-PDF 全面 debug
- 日志文件: logs/v2026102206.txt
- 文件大小: 11485 bytes
- 触发原因: 任务完成
- 关键内容: 修复 C2×OPE ensemble 归一化、replica AIC、helicity 复数分母/Fourier/soft 域；112 项回归通过；物理 PDF 仍因 P000 质量和多尺度缺失而 blocked
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## dev20-absorb-debug-3 - final - 2026-10-22 07:18:08 +0800
- 主任务: dev20 外来内容吸收与胶子 TMD-PDF 全面 debug
- 日志文件: logs/v2026102207.txt
- 文件大小: 8388 bytes
- 触发原因: 任务完成
- 关键内容: 扩展到 11 组态并采用 1000 bootstrap；记录 flow b-window 失败；112 项回归通过，物理 PDF 仍 blocked
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## dev20-absorb-debug-4 - final - 2026-10-22 07:22:06 +0800
- 主任务: dev20 外来内容吸收与胶子 TMD-PDF 全面 debug
- 日志文件: logs/v2026102207-2.txt
- 文件大小: 8544 bytes
- 触发原因: 任务完成
- 关键内容: 完成 11 组态/1000 bootstrap 真实诊断、严格 LIME 解析、flow b-window fail-closed；112 项回归通过，物理 PDF 仍 blocked
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## dev20-absorb-debug-5 - final - 2026-10-22 07:55:38 +0800
- 主任务: dev20 外来内容吸收与胶子 TMD-PDF 全面 debug
- 日志文件: logs/v2026102207-3.txt
- 文件大小: 7481 bytes
- 触发原因: 任务完成
- 关键内容: 完成 11 组态 1000 bootstrap、tau=0.5/1.0 受控 flow-window 扫描、严格 LIME I/O；112 项回归通过，物理 PDF 仍 blocked
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## dev24 - final - 2026-10-22 13:58:04 +0800
- 主任务: 创建 dev24 Git 开发快照标签
- 日志文件: logs/v2026102213.txt
- 文件大小: 5144 bytes
- 触发原因: 任务完成
- 关键内容: 验证 dev23..HEAD 后创建本地 annotated tag dev24，全量回归 112 passed，未推送远程
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## tag-dev - final - 2026-10-24 21:29:37 +0800
- 主任务: 创建 dev26 本地注释标签
- 日志文件: logs/v2026102421.txt
- 文件大小: 4676 bytes
- 触发原因: 任务完成
- 关键内容: dev26 已创建并验证，标签链通过；文档登记与尾随空白待后续处理，未推送远程
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## tmd-equivalence - final - 2026-10-24 22:01:09 +0800
- 主任务: PyQCD 与 refer/donghx 的核子胶子 TMD-PDF 等价性审计
- 日志文件: logs/v2026102422.txt
- 文件大小: 9468 bytes
- 触发原因: 任务完成
- 关键内容: 结论：整库及完整核子胶子 TMD-PDF 不等价；直线胶子 OPE、flow-to-quasi 与 gg 匹配核为算法/移植等价，PyQCD 的横向 staple TMD 是扩展诊断原型。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## donghx-cross-reference - final - 2026-10-24 22:20:55 +0800
- 主任务: PyQCD 与 refer/donghx 在 4x4x4x8 格点上的胶子 OPE 对照测试
- 日志文件: logs/v2026102422-2.txt
- 文件大小: 8720 bytes
- 触发原因: 任务完成
- 关键内容: 同一 4x4x4x8 SU(3) thin-link 场上完成双方实跑；共享 flow/OPE/matching 链 23/23 通过并两次复现，完整横向 TMD 因 donghx 无对应实现不可直接对照。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## handoff-donghx-cross-reference - final - 2026-10-24 22:26:59 +0800
- 主任务: 4x4x4x8 PyQCD/donghx 对照测试跨设备交接
- 日志文件: logs/v2026102422-3.txt
- 文件大小: 41261 bytes
- 触发原因: 任务完成
- 关键内容: 单一日志包含完整源码补丁、环境、哈希、23/23 对照结果、回归失败清单与跨设备恢复步骤。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## cross-device-resume - final - 2026-10-24 22:33:41 +0800
- 主任务: 衔接 4x4x4x8 PyQCD/donghx 对照测试跨设备交接
- 日志文件: logs/v2026102422-4.txt
- 文件大小: 5266 bytes
- 触发原因: 任务完成
- 关键内容: Linux 本机复跑 23/23 PASS，固定输入 SHA 匹配，生成并校验 artifact。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## tmd-finite-b-oracle - final - 2026-10-24 22:57:21 +0800
- 主任务: 扩展有限 b_perp staple/TMD 验证
- 日志文件: logs/v2026102422-5.txt
- 文件大小: 5126 bytes
- 触发原因: 任务完成
- 关键内容: 新增常量链接闭式路径、b=0/L 无关性和纯规范零场强三项 oracle；全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-ratio-v2 - final - 2026-10-24 23:08:51 +0800
- 主任务: 有限 b_perp 胶子 TMD C3/C2 ratio-v2 长任务
- 日志文件: logs/v2026102423.txt
- 文件大小: 6889 bytes
- 触发原因: 任务完成
- 关键内容: 新增有限 b ratio-v2 公共 API、显式 b 元数据、独立 jackknife oracle 与中心-only JK 状态；全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-integration-gate - final - 2026-10-24 23:33:45 +0800
- 主任务: 有限 b_perp TMD 端到端输入审计与跨组态统计集成
- 日志文件: logs/v2026102423-2.txt
- 文件大小: 8095 bytes
- 触发原因: 任务完成
- 关键内容: 新增 source-resolved 跨组态 ratio-v2 API 与只读输入审计 CLI；真实工作区因 Nconf=1、C2 非源分辨且 OPE 非全通道而 blocked；全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-full-channel-ope - final - 2026-10-25 00:02:53 +0800
- 主任务: 有限 b_perp 全通道 TMD OPE producer 与 canonical cache
- 日志文件: logs/v2026102500.txt
- 文件大小: 7115 bytes
- 触发原因: 任务完成
- 关键内容: 新增 (2,4,6,nz,nb,Nt) producer、独立 full-channel v2 cache/loader 与严格审计；b=0 全方向 straight 差异 1.243e-14；全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-end-to-end-synthetic - final - 2026-10-25 00:06:11 +0800
- 主任务: 两配置有限 b TMD audit-to-ratio 合成端到端链
- 日志文件: logs/v2026102500-2.txt
- 文件大小: 5580 bytes
- 触发原因: 任务完成
- 关键内容: 完成 producer→OPE cache→source-resolved C2 cache→audit ready→ratio-v2→Im(R_H) 两配置受控闭环；物理契约 16/16、全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-2d-geometry - final - 2026-10-25 00:12:41 +0800
- 主任务: 二维有限横向位移 staircase 与 full-channel TMD OPE geometry
- 日志文件: logs/v2026102500-3.txt
- 文件大小: 5002 bytes
- 触发原因: 任务完成
- 关键内容: 新增显式 transverse_order 的二维 staple、2D 端点矩阵元与 (2,4,6,nz,nbx,nby,Nt) producer；常量闭式、规范协变、1D 退化均通过；全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## finite-b-2d-cache - final - 2026-10-25 00:21:42 +0800
- 主任务: 二维 full-channel TMD OPE canonical cache 与 loader
- 日志文件: logs/v2026102500-4.txt
- 文件大小: 5361 bytes
- 触发原因: 任务完成
- 关键内容: 新增 v3 2D cache contract/compute/loader，绑定 bx/by 网格、方向与 transverse_order；三请求隔离、1D loader 不误命中、全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## finite-b-ratio-v3-public-data - final - 2026-10-25 01:46:42 +0800
- 主任务: 二维 finite-b ratio-v3、真实 full-channel OPE 与跨组态审计
- 日志文件: logs/v2026102501.txt
- 文件大小: 7752 bytes
- 触发原因: 任务完成
- 关键内容: 完成 ratio-v3/cross-config、full-channel OPE/cache、真实 4150/6250 输入审计；全量 112/112 PASS，结构 ready，真实 pol35 仍缺失。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## polarized-c2-v3-real-4150-6250 - final - 2026-10-25 02:49:07 +0800
- 主任务: source-resolved nopol/pol35 v3 C2 与真实 4150/6250 ratio 接线
- 日志文件: logs/v2026102502.txt
- 文件大小: 6326 bytes
- 触发原因: 任务完成
- 关键内容: 完成 v3 双极化合同、真实 4150/6250 C2、audit v2 和 ratio 接线；4150 公共参考误差 1e-8/1e-6，全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## readonly-size-audit - final - 2026-10-25 03:39:49 +0800
- 主任务: 统计 Gradient Flow GluonPDF 参考目录数据大小
- 日志文件: logs/v2026102503.txt
- 文件大小: 2951 bytes
- 触发原因: 任务完成
- 关键内容: 统计当前目录逻辑与实际占用大小，交叉核验文件数量且不跟随符号链接
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## key-data-size-audit - final - 2026-10-25 05:06:34 +0800
- 主任务: 统计 Gradient Flow GluonPDF 相关关键数据大小
- 日志文件: logs/v2026102505.txt
- 文件大小: 4289 bytes
- 触发原因: 任务完成
- 关键内容: 统计当前代码及两套组态、传播子、本征矢、2pt、流动结果与OPE派生数据；记录权限缺口
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## data-list-v20261025 - final - 2026-10-25 05:21:14 +0800
- 主任务: 生成 Gradient Flow GluonPDF 数据路径与意义清单
- 日志文件: logs/v2026102505-2.txt
- 文件大小: 3118 bytes
- 触发原因: 任务完成
- 关键内容: 创建 222 行数据路径清单，修正并核验总量与权限缺口
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## data4pyqcd-2tb - final - 2026-10-25 05:39:29 +0800
- 主任务: 生成 2TB 预算内的 PyQCD 数据取样下载清单
- 日志文件: logs/v2026102505-3.txt
- 文件大小: 3129 bytes
- 触发原因: 任务完成
- 关键内容: 101 条分层取样路径，含 4 个传播子配置和 33 个 donghx 对照结果
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## data4pyqcd-downloader - final - 2026-10-25 05:45:16 +0800
- 主任务: 编写 data4pyqcd 清单远程下载脚本
- 日志文件: logs/v2026102505-4.txt
- 文件大小: 2927 bytes
- 触发原因: 任务完成
- 关键内容: 实现清单驱动、dry-run、断点续传和双远端根目录的 SSH 下载脚本
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-infra-data-transfer - final - 2026-10-25 05:49:39 +0800
- 主任务: 将对照数据取样经验写入 pyqcd-infra 技能
- 日志文件: logs/v2026102505-5.txt
- 文件大小: 3475 bytes
- 触发原因: 任务完成
- 关键内容: 新增 data-transfer reference 并同步技能入口、注册表和验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## all11-polarized-tmd-diagnostic - final - 2026-10-25 08:24:36 +0800
- 主任务: 11 组态极化 gluon TMD 真实诊断链与 GPU flow 内存修复
- 日志文件: logs/v2026102508.txt
- 文件大小: 7357 bytes
- 触发原因: 任务完成
- 关键内容: 完成 11 组态 v3 C2、1D/2D full-channel OPE、audit、ratio、JK 协方差与 staircase 对照；修复 GPU flow OOM，全量 112/112 PASS。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dev25-report-20261025 - final - 2026-10-25 18:10:40 +0800
- 主任务: 恢复 dev25 胶子 TMD 报告任务：PDF 交付与 112 项全量回归验证
- 日志文件: logs/v2026102518.txt
- 文件大小: 5833 bytes
- 触发原因: 任务完成
- 关键内容: 交付 30 页 PDF（三零）；112/112 回归通过；未提交
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dev25-report-20261025 - general - 2026-10-25 18:15:13 +0800
- 主任务: dev25 报告收尾：审计问题闭环复核与文档索引同步
- 日志文件: logs/v20261025181513.txt
- 文件大小: 2521 bytes
- 触发原因: 一般记录
- 关键内容: 审计高优先级项 0 遗留；AGENTS.md 登记 dev25 报告
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-audit-20261025 - final - 2026-10-25 19:13:08 +0800
- 主任务: dev25 报告后续：分母约定量化、τ=1 流窗口试点与入库
- 日志文件: logs/v2026102519.txt
- 文件大小: 5797 bytes
- 触发原因: 任务完成
- 关键内容: 4 提交；分母差 5.7σ；τ=1 试点 11 组态；33 页 11 图三零；112/112
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## v20261026 - final - 2026-10-26 03:40:41 +0800
- 主任务: rename and fix download_data4pyqcd-v20261026.sh
- 日志文件: logs/v2026102603.txt
- 文件大小: 5392 bytes
- 触发原因: 任务完成
- 关键内容: Fix SCP directory transfers and preserve remote absolute paths from /
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## v20261026 - final - 2026-10-26 03:51:29 +0800
- 主任务: fix download skip-existing re-download behavior
- 日志文件: logs/v2026102603-2.txt
- 文件大小: 6764 bytes
- 触发原因: 任务完成
- 关键内容: Verify unmarked existing files by remote/local size and SHA-256 before skipping
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## v20261026 - final - 2026-10-27 00:13:53 +0800
- 主任务: 新增 L24x72 50 组态完整数据下载脚本
- 日志文件: logs/v2026102700.txt
- 文件大小: 6763 bytes
- 触发原因: 任务完成
- 关键内容: 新增 50 组态、1200 项数据传输脚本，完成 dry-run、清单与静态验证；远端认证未通过
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## v20261026 - final - 2026-10-27 00:24:08 +0800
- 主任务: 收紧 L24x72 50 组态下载脚本为 core-only
- 日志文件: logs/v2026102700-2.txt
- 文件大小: 5566 bytes
- 触发原因: 任务完成
- 关键内容: 默认改为 gauge/eigensystem/light perambulator 共 150 项；增强数据改为显式开关；补充 scp+tar 目录回退
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## donghx-gradient-flow-audit-20261027 - stage - 2026-10-27 01:35:42 +0800
- 主任务: Donghx Gradient Flow GluonPDF 全面 debug 与小实例比对
- 日志文件: logs/v202610270135.txt
- 文件大小: 12638 bytes
- 触发原因: 阶段成果
- 关键内容: C++/PyQCD 小实例对照与归档树缺陷审计完成，真实数据子代理待完成
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261027T003813.r7UP9v - final - 2026-10-27 05:57:04 +0800
- 主任务: Donghx 梯度流胶子 PDF 审计与真实数据 TMD-PDF 失败关闭诊断
- 日志文件: logs/v2026102705.txt
- 文件大小: 8518 bytes
- 触发原因: 任务完成
- 关键内容: 恢复任务完成：23/23 跨实现验证、34/34 独立验证、27 图与报告生成，物理结论保持 diagnostic_only
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## download-scripts-20261028 - final - 2026-10-28 20:28:44 +0800
- 主任务: 为 download_**-v20261026.sh 添加多线程下载
- 日志文件: logs/v2026102820.txt
- 文件大小: 3657 bytes
- 触发原因: 任务完成
- 关键内容: 两个下载脚本新增 --jobs/-j 并发传输、并发安全计数与失败日志
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## 20261028T21-resume - final - 2026-10-29 02:18:46 +0800
- 主任务: 恢复 20261028T21 系列 TMD 梯度流运行
- 日志文件: logs/v2026102902.txt
- 文件大小: 6870 bytes
- 触发原因: 任务完成
- 关键内容: 完成五个组态续跑、9 组态分析、零检验、复算验证、图件与报告；保持 diagnostic_only
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## resume-20261029T010609.rMWf2s - general - 2026-10-29 03:51:32 +0800
- 主任务: 整理用户输入指令并归档
- 日志文件: logs/v20261029035132.txt
- 文件大小: 577 bytes
- 触发原因: 一般记录
- 关键内容: 身份规则、恢复目标、资源约束与日志归档要求的一句话摘要
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## dev29-to-20261029 - general - 2026-10-29 03:56:22 +0800
- 主任务: 整理 dev29 以来用户实质输入指令
- 日志文件: logs/v20261029035622.txt
- 文件大小: 756 bytes
- 触发原因: 一般记录
- 关键内容: dev29 以来用户实质输入指令的一句话汇总
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261029T010609.rMWf2s - final - 2026-10-29 04:02:19 +0800
- 主任务: 恢复逐组态 pion 2pt 并绑定 m_pi(config)
- 日志文件: logs/v2026102904.txt
- 文件大小: 4625 bytes
- 触发原因: 任务完成
- 关键内容: 9 组态 pion 2pt、逐组态 m_pi、图件、报告与 264 项验证完成；最终胶子 TMD-PDF 仍待物理闭合
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tmd-c2-v3-20261029 - stage - 2026-10-29 04:51:04 +0800
- 主任务: GPU 生成 9 组态 v3 双极化 C2 并复核 finite-b 审计
- 日志文件: logs/v202610290451.txt
- 文件大小: 2244 bytes
- 触发原因: 阶段成果
- 关键内容: 54/54 v3 C2 完成；source-resolved C2 门通过，full-channel OPE 仍阻塞
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-finite-b-ope-20261029 - stage - 2026-10-29 06:10:29 +0800
- 主任务: 完成 1D/2D full-channel OPE、论文对照与技能固化
- 日志文件: logs/v202610290610.txt
- 文件大小: 3066 bytes
- 触发原因: 阶段成果
- 关键内容: C2 54/54、1D/2D OPE 9/9、双 audit ready；论文对照和 GPU 技能经验完成
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261029T032103.ZSXbIi - final - 2026-10-29 06:28:11 +0800
- 主任务: 恢复 run 20261029T032103.ZSXbIi 并修复 finite-b ratio-v3 的 JK 统计缺陷
- 日志文件: logs/v2026102906.txt
- 文件大小: 5512 bytes
- 触发原因: 任务完成
- 关键内容: 识别 codex run 无可恢复 thread_id；修复 ratio-v3 JK conf 轴被索引吞掉的缺陷并重跑，秩恢复为 8
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tmd-tsep16-audit-20261029 - stage - 2026-10-29 08:17:39 +0800
- 主任务: tsep 扩到 16 的两态联合拟合与全产物数据审计
- 日志文件: logs/v202610290817.txt
- 文件大小: 5207 bytes
- 触发原因: 阶段成果
- 关键内容: C3 网格不变性 0.0；修正 C2 下界后 [5,10] 复现差 0.0；B00 显著性仍 0/12；审计 0 硬错误
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tmd-tau1-plateau-20261029 - stage - 2026-10-29 08:46:06 +0800
- 主任务: 流窗内 τ=1 的固定插入时间分析与相关组合 P(τ)=B00+B01·exp(−dm·τ)
- 日志文件: logs/v202610290846.txt
- 文件大小: 6216 bytes
- 触发原因: 阶段成果
- 关键内容: τ=1 相关组合 P(1)=0.11σ；信号在 τ≥3 出流窗；审计 NaN 假阳性修复后 0 硬错误；数据集新增 plateau_combination.csv
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-b7-common-window-20261029 - final - 2026-10-29 10:36:22 +0800
- 主任务: 梯度流胶子准 TMD-PDF：b 扩展到 0..6 与共同流窗流时分析收尾
- 日志文件: logs/v2026102910.txt
- 文件大小: 9762 bytes
- 触发原因: 任务完成
- 关键内容: 27 个 b7 缓存与共同流窗 16 点流时分析验收通过；A/B/C/D 全过、0 硬错误、未重算
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## download-beta-l24x72-source-local-20261029 - final - 2026-10-29 20:02:10 +0800
- 主任务: 检查并修复 L24x72 数据下载脚本在源端环境卡死
- 日志文件: logs/v2026102920.txt
- 文件大小: 6971 bytes
- 触发原因: 任务完成
- 关键内容: 确认默认150项存在、定位SSH认证卡死并新增source-local模式
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## download-l24x72-auth-rollback-20261029 - final - 2026-10-29 20:12:32 +0800
- 主任务: 回滚 L24x72 下载脚本 SSH 二步验证认证模式
- 日志文件: logs/v2026102920-2.txt
- 文件大小: 4326 bytes
- 触发原因: 任务完成
- 关键内容: 恢复 SSH 密码与动态验证码交互认证，保留 source-local 和连接安全参数
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## refer/donghx/_Gradient_Flow_GluonPDF - final - 2026-10-29 20:35:38 +0800
- 主任务: 为 L24x72 下载脚本添加下载进度条与速度显示
- 日志文件: logs/v2026102920-3.txt
- 文件大小: 5776 bytes
- 触发原因: 任务完成
- 关键内容: 新增统一字节进度、实时速度、TTY 自动模式、并行聚合与强制开关；完成语法、串行/并行、TTY、慢速中间进度和远程探针命令验证。
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## configure-agent-pyqcd-init-20261031 - final - 2026-10-31 23:31:18 +0800
- 主任务: PyQCD diff-init-validate-commit-push-tag-final-log
- 日志文件: logs/v2026103123.txt
- 文件大小: 11714 bytes
- 触发原因: 任务完成
- 关键内容: 初始化 PyQCD 受维护目录治理文件并完成验证、提交、main 推送、dev31 标签和 final 日志
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## data-inventory - final - 2026-11-01 01:30:15 +0800
- 主任务: 盘点 /public 下 beta6.20_mu-0.2770_ms-0.2400_L24x72 可用数据
- 日志文件: logs/v2026110101.txt
- 文件大小: 4674 bytes
- 触发原因: 任务完成
- 关键内容: 1套系综、19个原始规范场组态；完整跨产品数据仅4150
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tmd-full-production - general - 2026-11-01 07:44:44 +0800
- 主任务: TMD 12 组态全链生产资源门暂停
- 日志文件: logs/v20261101074444.txt
- 文件大小: 3871 bytes
- 触发原因: 一般记录
- 关键内容: 完成三组态蒸馏与 flow，OPE 部分完成；磁盘达到 77.9%，需授权存储策略
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-full-production-resume - stage - 2026-11-01 18:12:12 +0800
- 主任务: 恢复 20261101T012354.TgopEG 的 12 组态梯度流胶子 TMD-PDF 全链
- 日志文件: logs/v202611011812.txt
- 文件大小: 5142 bytes
- 触发原因: 阶段成果
- 关键内容: 确认运行断点与产物，五个关键契约通过；磁盘 81.79% 超过 80% 硬门，生产保持暂停
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-full-production-resume - stage - 2026-11-01 19:42:22 +0800
- 主任务: 恢复 12 组态梯度流胶子 TMD-PDF 全链：放宽磁盘门并续跑生产
- 日志文件: logs/v202611011942.txt
- 文件大小: 4248 bytes
- 触发原因: 阶段成果
- 关键内容: 实现独立 95% 磁盘门和 checkpoint 所有权修复，三卡生产已恢复并从既有缓存继续
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261102T - stage - 2026-11-02 04:06:45 +0800
- 主任务: 恢复匹配 20261102T* 的 agent run
- 日志文件: logs/v202611020406.txt
- 文件大小: 2890 bytes
- 触发原因: 阶段成果
- 关键内容: 匹配运行均为 stopped/finished/alive，无可恢复断点
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-full-20261101-stage1 - stage - 2026-11-02 04:41:21 +0800
- 主任务: 6250-8450 梯度流核子胶子 PDF/TMD-PDF 全链生产与分析
- 日志文件: logs/v202611020441.txt
- 文件大小: 4638 bytes
- 触发原因: 阶段成果
- 关键内容: 生产续跑、并行审计、分析轴/报告门修复与自动收尾器已就绪
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-full-20261101-progress-0906 - stage - 2026-11-02 09:07:17 +0800
- 主任务: 下载与梯度流胶子 TMD-PDF 全链生产进度简报
- 日志文件: logs/v202611020907.txt
- 文件大小: 9786 bytes
- 触发原因: 阶段成果
- 关键内容: 汇总两组下载任务与 12 组态生产的最新可审计进度
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-flow-reuse-qa - general - 2026-11-02 09:45:31 +0800
- 主任务: 梯度流重整化方案的 VVV/VdV、smear、2pt、OPE 复用边界
- 日志文件: logs/v20261102094532.txt
- 文件大小: 5481 bytes
- 触发原因: 一般记录
- 关键内容: 确认蒸馏顶点和同外态关联函数可复用，flowed gauge/OPE 与下游分析必须重算
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-smear-role-clarification - general - 2026-11-02 09:59:27 +0800
- 主任务: 澄清 HYP/stout/momentum smear 与 Wilson flow 在 2pt/3pt 和 OPE 中的不同角色
- 日志文件: logs/v20261102095927.txt
- 文件大小: 5910 bytes
- 触发原因: 一般记录
- 关键内容: 2pt/3pt 消费外部态 perambulator/eigenvector；OPE 消费独立 Wilson-flowed gauge，二者不可混为同一层
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-dependency-chains - general - 2026-11-02 10:12:37 +0800
- 主任务: 后台汇报：胶子 TMD-PDF 全链依赖关系与 Wilson-flow/非-Wilson-flow 两条链
- 日志文件: logs/v20261102101237.txt
- 文件大小: 13071 bytes
- 触发原因: 一般记录
- 关键内容: 区分外部态、胶子算符、收缩与下游重整化层，并标明 HYP/stout/momentum-smear/Wilson-flow 的作用对象
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-full-20261101-final - final - 2026-11-02 20:13:32 +0800
- 主任务: 6250–8450 梯度流核子胶子 PDF/TMD-PDF 全链生产、分析与中文报告
- 日志文件: logs/v2026110220.txt
- 文件大小: 6701 bytes
- 触发原因: 任务完成
- 关键内容: 12 组态生产、诊断分析、strict verification、29 页中文报告与三零 XeLaTeX 验收完成
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## tmd-full-20261101 - final - 2026-11-02 20:24:21 +0800
- 主任务: 使用 6250–8450 完成梯度流重整化核子胶子 PDF/TMD-PDF 全链生产、分析、图表、docs 报告与 logs 归档
- 日志文件: logs/v2026110220-2.txt
- 文件大小: 16867 bytes
- 触发原因: 任务完成
- 关键内容: 12 组态全链完成；813 个产物、48,248,396,007 字节；验证 passed；111 passed/1 skipped/0 failed；报告 29 页三零；diagnostic_only
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-closeout-dev32 - final - 2026-11-03 03:01:58 +0800
- 主任务: PyQCD diff-init-push-tag closeout
- 日志文件: logs/v2026110303.txt
- 文件大小: 5330 bytes
- 触发原因: 任务完成
- 关键内容: 完成改动复查、init 幂等检查、全量回归、main 推送、dev32 标签创建与远端验证
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## dev32-input-inventory - stage - 2026-11-03 23:44:03 +0800
- 主任务: 承接 tag:dev32，盘点可继续用于计算的输入数据
- 日志文件: logs/v202611032344.txt
- 文件大小: 6634 bytes
- 触发原因: 阶段成果
- 关键内容: 三层原始输入齐备 21 组态，已生产 12、可扩 9；缓存 588 文件自洽可读
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## dev32-extend - stage - 2026-11-04 00:01:21 +0800
- 主任务: 承接 dev32：补算 9 个未生产组态并扩展分析链
- 日志文件: logs/v202611040001.txt
- 文件大小: 4882 bytes
- 触发原因: 阶段成果
- 关键内容: 3 组态已开算，6 个待上游；分析/报告链参数化完成，31 契约测试通过
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## tmd-ext-20261103 - final - 2026-11-04 07:52:35 +0800
- 主任务: 承接 dev32：补算未生产组态并完成分析与报告交付
- 日志文件: logs/v2026110407.txt
- 文件大小: 5755 bytes
- 触发原因: 任务完成
- 关键内容: 4150 全链完成；13 组态统一分析/验证/报告交付，其余组态受上游制约
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## refer/git-rep - final - 2026-11-05 21:21:25 +0800
- 主任务: 添加 opt_einsum 参考子库
- 日志文件: logs/v2026110521.txt
- 文件大小: 5354 bytes
- 触发原因: 任务完成
- 关键内容: opt_einsum 以 submodule 固定到 fccdd5aa，README 已登记
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-einsum-performance - stage - 2026-11-06 09:15:41 +0800
- 主任务: qcd-einsum CUDA/KUPL 性能进度
- 日志文件: logs/v202611060915.txt
- 文件大小: 5133 bytes
- 触发原因: 阶段成果
- 关键内容: T1 蒸馏实例：KUPL 四项 PASS；CUDA E4/E5 PASS，E1/E2 未达 3x；CUDA MPI 降轴路径测试失败待修
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261105T211848 - general - 2026-11-07 10:48:06 +0800
- 主任务: pyqcd-einsum 跨平台续跑引导（source run 20261105T211848.lHpHeY）
- 日志文件: logs/resume_20261105T211848.lHpHeY.txt
- 文件大小: 19458 bytes
- 触发原因: 一般记录
- 关键内容: resume bootstrap：run/agent/model 元数据 + 已证实事实与推断分类，供任意 agent 无历史接手；源会话状态 running（无 turn-end/session-end）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd/einsum - stage - 2026-11-08 05:24:29 +0800
- 主任务: pyqcd-einsum: CUDA/KUPL 原生收缩引擎构建、正确性验证与 3x 性能基线
- 日志文件: logs/v202611080524.txt
- 文件大小: 10420 bytes
- 触发原因: 阶段成果
- 关键内容: KUPL/CUDA 构建成功、verify_native 各 16/16、CPU 基线 T0/T1 实测、resume 文件落盘
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd/einsum - general - 2026-11-08 05:50:17 +0800
- 主任务: pyqcd-einsum: 基准口径改造、sush 真实方程、L24 profile 与子代理分工进度
- 日志文件: logs/v20261108055017.txt
- 文件大小: 4188 bytes
- 触发原因: 一般记录
- 关键内容: planner/data 口径改造、S1-S3 方程、L24 profile、100ms 可比性门槛、L24/E5 实跑 0.888x 且退出期 segfault
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd/einsum - general - 2026-11-08 06:35:52 +0800
- 主任务: 修复 KUPL transpose_copy 在输出全 1 维时返回未初始化缓冲（影响 E2 的 greedy/auto）
- 日志文件: logs/v20261108063552.txt
- 文件大小: 2892 bytes
- 触发原因: 一般记录
- 关键内容: 最小复现 abcde,cedb->ac；根因 axes.empty() 提前返回；修复后 E2 三 planner 全对
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## resume-20261108T053500 - general - 2026-11-08 07:21:22 +0800
- 主任务: pyqcd-einsum CUDA + KUPL 高性能化续跑包（generated_at 2026-11-08T05:35:00）
- 日志文件: logs/resume_20261108T053500_pyqcd-einsum.txt
- 文件大小: 19588 bytes
- 触发原因: 一般记录
- 关键内容: 用户指令全集与已实测结果/经验合并归档；head=eff826b、worktree clean、未验证项标【推断】
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd/einsum - general - 2026-11-08 07:33:54 +0800
- 主任务: CUDA 后端缺陷排查与专用路径开关缓存键修复
- 日志文件: logs/v20261108073355.txt
- 文件大小: 3096 bytes
- 触发原因: 一般记录
- 关键内容: 400+ 随机差分全通过；修复 specialize 开关缓存键（CUDA/KUPL 双向生效）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pypi-hardening-dev34 - final - 2026-11-09 09:42:38 +0800
- 主任务: PyQCD PyPI / Read the Docs 发布硬化（cron 自动循环 22 轮 R0-R21）
- 日志文件: logs/pypi-hardening-20261108.txt
- 文件大小: 16934 bytes
- 触发原因: 任务完成
- 关键内容: 0.1.3→0.1.11 版本轨迹（11:46-17:47，约 6 h），每轮含发现与处置；结项 tag dev34（cae654c0→42cda20）
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## einsum-benchmark-024 - stage - 2026-11-11 09:46:51 +0800
- 主任务: qcd-einsum 0.2.4 基准原始记录（CPU + RTX 4060 Laptop）
- 日志文件: logs/einsum-benchmark-20261109.txt
- 文件大小: 8566 bytes
- 触发原因: 阶段成果
- 关键内容: 逐 case 7 轮交替顺序，pyqcd 0.2.4 vs opt_einsum 3.4.0 的 pyqcd_s/opt_s/ratio/rmin/rmax/inner/rel_err；JSON 由 bench_public_ab 重新生成
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## einsum-four-engine - stage - 2026-11-11 09:46:51 +0800
- 主任务: 四引擎 15-case 基准（2026-11-10 修正版）
- 日志文件: logs/einsum-four-engine-20261110.txt
- 文件大小: 6859 bytes
- 触发原因: 阶段成果
- 关键内容: qcd/opt/einsums 三引擎 CPU+GPU 逐 case ms（rounds=3、交替顺序、inner 0.3 s、CPU 8 线程固定）+ Einsums 引擎与分配耗时拆分
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-einsum/direct-mode-rollback - final - 2026-11-11 10:12:40 +0800
- 主任务: 承接 resume 20261108T044254.N2qMUN：核实 direct 模式回滚与 0.2.7/dev41 状态，把失败经验写入 skills 并修正记录失真
- 日志文件: logs/v2026111110.txt
- 文件大小: 6909 bytes
- 触发原因: 任务完成
- 关键内容: direct 模式复盘入 skills、发布技能回滚口径与标签前驱坑、复盘文档失真修正
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-parallel/einsum-batch - final - 2026-11-11 11:44:43 +0800
- 主任务: 新增 pyqcd.parallel.einsum.einsums：批量独立 einsum 的 MPI 任务级并行（LPT 装箱 + 结果一一对应）
- 日志文件: logs/v2026111111.txt
- 文件大小: 9369 bytes
- 触发原因: 任务完成
- 关键内容: einsums 任务级并行、12 项契约、真实 sush 方程实测（collective 3.09x / 自建池 2.47x）与文档技能同步
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-parallel/einsum-release-028 - final - 2026-11-11 12:53:53 +0800
- 主任务: 复核原有功能与 einsums 正确性/性能，文档性能页新增 einsums 基准，发布 0.2.8 并推送三端
- 日志文件: logs/v2026111112.txt
- 文件大小: 8523 bytes
- 触发原因: 任务完成
- 关键内容: 全量 124 passed、契约 13/13、collective 1.43-3.97x、PyPI 0.2.8、tag dev42
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-parallel/einsum-init-run-finalize - final - 2026-11-11 15:36:44 +0800
- 主任务: 接续 resume[20261111T095325.nigwgy]：收口 pyqcd.parallel.einsum 的 init+run 重构（彻底移除 einsums/plan_einsums），并复核既有稳定功能
- 日志文件: logs/v2026111115.txt
- 文件大小: 8014 bytes
- 触发原因: 任务完成
- 关键内容: 删除孤儿 _package、修正文档标题空行与 max_proc 参数名；全量 124 passed、契约 19 passed、release_check 10/10
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pypi-release/0.3.0 - final - 2026-11-11 15:50:32 +0800
- 主任务: 复检复测后发布 pyqcd 0.3.0（移除 einsums/plan_einsums，init + run 为唯一入口）并同步双语文档与文档站
- 日志文件: logs/v2026111115-2.txt
- 文件大小: 9210 bytes
- 触发原因: 任务完成
- 关键内容: 全量 124 passed、契约 19 passed、release_check 10/10；sdist 修复 depends 绝对路径告警；PyPI 0.3.0 + tag dev45 + RTD 双站 0.3.0
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pypi-release/drop-py38 - stage - 2026-11-11 16:01:17 +0800
- 主任务: 放弃 Python 3.8：requires-python 提到 3.9、迁移 PEP 639 许可证元数据、版本升到 0.3.1（仅本地构建与验证）
- 日志文件: logs/v202611111601.txt
- 文件大小: 6122 bytes
- 触发原因: 阶段成果
- 关键内容: setuptools>=77 + license=MIT/license-files，构建告警清零；全量 124 passed、release_check 10/10、干净 venv 装本地 0.3.1 通过（未上传）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pypi-release/0.3.1 - final - 2026-11-11 16:13:05 +0800
- 主任务: 发布 pyqcd 0.3.1：放弃 Python 3.8（>=3.9）、PEP 639 许可证元数据，上传 PyPI 并完成双推/标签/文档站联动
- 日志文件: logs/v2026111116.txt
- 文件大小: 5089 bytes
- 触发原因: 任务完成
- 关键内容: Requires-Python>=3.9 + License-Expression MIT；远程安装复验通过；tag dev46 三端一致；release_check 18/18
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-parallel/timing-and-collective-deprecation - stage - 2026-11-11 16:35:56 +0800
- 主任务: 修正批量收缩的计时口径：init（规划）与 run（执行）分开计时，文档/表格/harness 同步；collective 模式弃用并移除其测试（0.3.2）
- 日志文件: logs/v202611111635.txt
- 文件大小: 7039 bytes
- 触发原因: 阶段成果
- 关键内容: plan/exec/total 分列（S1 Nvec=100 ×exec 2.15×）；契约 19→16；release_check 11/11；修掉文档脚本 (4,2) 投影算符硬错误
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pypi-release/0.3.2 - final - 2026-11-11 16:55:10 +0800
- 主任务: 发布 pyqcd 0.3.2：init/run 分开计时的口径修正 + collective 弃用与测试移除
- 日志文件: logs/v2026111116-2.txt
- 文件大小: 5619 bytes
- 触发原因: 任务完成
- 关键内容: 上传并远程复验（含 DeprecationWarning）；tag dev47 三端一致；RTD 双站 0.3.2；release_check 18/18
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-docs/batch-bench-switches - stage - 2026-11-11 17:19:45 +0800
- 主任务: 批量基准脚本对齐 15-case 基准的 cpu/gpu 快捷切换与 single/double 精度调整
- 日志文件: logs/v202611111719.txt
- 文件大小: 5975 bytes
- 触发原因: 阶段成果
- 关键内容: 脚本参数化 + 同步计时 + 版本头；实跑刷新表格（S1 ×exec 0.65×、Nvec=100 2.37×）；release_check 10/10；gpu 分支未实跑
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pypi-release/0.3.3-native-fix - final - 2026-11-11 17:49:00 +0800
- 主任务: 修复 KUPL 原生库静默缺失（编译器探测误判 + 失败仅告警）并发布 0.3.3，含批量基准脚本的 cpu/gpu 与精度切换
- 日志文件: logs/v2026111117.txt
- 文件大小: 9532 bytes
- 触发原因: 任务完成
- 关键内容: 三子代理并行取证：非版本回归，CXX=/bin/false 可复现；KUPL 缺库改为默认硬失败；125 passed；PyPI 0.3.3 远程复验 native_available=True；tag dev48
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pypi-release/0.3.4-mpi-link - final - 2026-11-11 19:01:11 +0800
- 主任务: 修复 MPI 未解析符号与构建诊断：MPI 端到端链接判定、依赖缺失四段式报错、加载韧性、GPU 批量脚本；发布 0.3.4
- 日志文件: logs/v2026111119.txt
- 文件大小: 9205 bytes
- 触发原因: 任务完成
- 关键内容: 六子代理并行：非版本回归，坏库源于开 MPI 却用 g++ 链接；端到端判定+硬校验；126 passed；PyPI 0.3.4 远程复验 dlopen=OK；tag dev50
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pyqcd-einsum/topology-kernels - stage - 2026-11-11 20:00:42 +0800
- 主任务: 扩展 KUPL/CUDA qcd-einsum 特化 kernel 至 wick_12cases 的拓扑路径（阶段 1：探索与拓扑归并）
- 日志文件: logs/v202611112000.txt
- 文件大小: 5912 bytes
- 触发原因: 阶段成果
- 关键内容: 两路探索报告落地；实测 2582 条方程=2582 个唯一拓扑（元数 13/14/16 为主）；确定参数化家族 kernel 路线与精度策略；未改仓库
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd-einsum/topology-kernels - stage - 2026-11-11 20:48:57 +0800
- 主任务: 扩展 qcd-einsum 特化 kernel：拓扑匹配 + 原生拓扑入口（阶段 2：全语料验证与性能断崖定位）
- 日志文件: logs/v202611112048.txt
- 文件大小: 4993 bytes
- 触发原因: 阶段成果
- 关键内容: 2582/2582 命中原生拓扑入口且数值正确；全量 126 passed；size≥4 执行器断崖（size=3 4ms / size=4 >90s），性能目标未达成
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress
## pyqcd-einsum/topology-kernels - stage - 2026-11-11 20:59:57 +0800
- 主任务: 拓扑专用 kernel 性能定位：同尺寸通用路径 2ms vs kernel >90s，缺陷收敛到 runtime 执行器
- 日志文件: logs/v202611112059.txt
- 文件大小: 2480 bytes
- 触发原因: 阶段成果
- 关键内容: size=4 对照实验：generic=2ms、kernel=>90s；计划仅 13 步/4e5 FLOP；下一步 runtime step 计时 + BLAS 装箱
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/topology-kernels - stage - 2026-11-11 21:10:45 +0800
- 主任务: 拓扑 kernel 性能定位：TRACE 显示 13 步均亚毫秒，瓶颈在步循环之外
- 日志文件: logs/v202611112110.txt
- 文件大小: 1747 bytes
- 触发原因: 阶段成果
- 关键内容: TRACE: 13 步 0.01-0.1ms 但整调用 >90s；下一步在 topology_apply.cpp 步循环后加计时
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## 2026-11-12 einsum 抽样复核 - final - 2026-11-12 17:14:14 +0800
- 主任务: einsum 抽样复核（承接 run 20261111T152611.6bhu2O）
- 日志文件: logs/v2026111217.txt
- 文件大小: 7550 bytes
- 触发原因: 任务完成
- 关键内容: bench_specialized --sample + REF-FAIL 降级 + 场景内存估算修正；118 passed
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-opt-20261112 - final - 2026-11-12 20:54:20 +0800
- 主任务: qcd-einsum KUPL/CUDA 生产特化优化
- 日志文件: logs/v2026111220.txt
- 文件大小: 6979 bytes
- 触发原因: 任务完成
- 关键内容: CPU seq6585 22.445s->10.310s; GPU 四条轻中量 0.157-0.265x; v9 suite 117/2/2, 两项仅缺 gvar
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-expanded-20261112 - stage - 2026-11-12 21:26:49 +0800
- 主任务: qcd-einsum 扩展生产路径测试
- 日志文件: logs/v202611122126.txt
- 文件大小: 3687 bytes
- 触发原因: 阶段成果
- 关键内容: 43 条 full-scene 路径普遍加速；全 8638 条计划门审计 0 unavailable
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## release-0.4.0-20261112 - final - 2026-11-12 23:15:59 +0800
- 主任务: PyQCD 0.4.0 production specialization release
- 日志文件: logs/v2026111223.txt
- 文件大小: 5239 bytes
- 触发原因: 任务完成
- 关键内容: qcd-einsum production gating, release hardening, PyPI 0.4.0 publication and dual-remote dev57 delivery
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-specialized-query - final - 2026-11-13 08:01:22 +0800
- 主任务: qcd-einsum 特化路径查询入口
- 日志文件: logs/v2026111308.txt
- 文件大小: 7481 bytes
- 触发原因: 任务完成
- 关键内容: 新增 pyqcd.einsum.verify_specialized 纯查询入口与契约，119 passed/0 failed
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-stable-0.4.1 - final - 2026-11-13 08:43:17 +0800
- 主任务: qcd-einsum 0.4.1 冻结稳定版：特化路径查询入口
- 日志文件: logs/v2026111308-2.txt
- 文件大小: 7540 bytes
- 触发原因: 任务完成
- 关键内容: 新增 verify_specialized 纯查询、固化冻结约定、升版 0.4.1、121 passed/11-11 release_check
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-release-0.4.1 - final - 2026-11-13 08:49:18 +0800
- 主任务: qcd-einsum 0.4.1 发布与 stab31 稳定标签
- 日志文件: logs/v2026111308-3.txt
- 文件大小: 6336 bytes
- 触发原因: 任务完成
- 关键内容: PyPI 0.4.1 发布 + stab31 + 双远端同步 + 冻结约定固化
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-release-0.4.2 - final - 2026-11-13 11:03:15 +0800
- 主任务: 发布 pyqcd 0.4.2（冻结稳定版文档修正）
- 日志文件: logs/v2026111311.txt
- 文件大小: 4068 bytes
- 触发原因: 任务完成
- 关键内容: 0.4.2 发布：三处版本同步、release_check 11/11、远程安装复验通过、双远端推送
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-dev58-tag - final - 2026-11-13 13:02:15 +0800
- 主任务: 为 PyQCD 打 dev58 标签（~tag 默认流程）
- 日志文件: logs/v2026111313.txt
- 文件大小: 5567 bytes
- 触发原因: 任务完成
- 关键内容: dev58 标签：基线 stab31 以来 4 提交 23 文件，标签链自检 131 标签 PASS，~init 无变更，仅本地创建未推送
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-dev58-push - general - 2026-11-13 13:07:17 +0800
- 主任务: 推送 dev58 与 main 到 origin
- 日志文件: logs/v20261113130717.txt
- 文件大小: 3714 bytes
- 触发原因: 一般记录
- 关键内容: dev58 与 main 推送成功；WSL 默认 DNS 不响应，间歇失败靠重试通过；远端对象与本地一致
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/dtype-parity - final - 2026-11-14 09:16:56 +0800
- 主任务: qcd-einsum complex128 支持修补与四类 dtype 平权/正确性/生产性能
- 日志文件: logs/v2026111409.txt
- 文件大小: 8744 bytes
- 触发原因: 任务完成
- 关键内容: 四类 dtype 平权+复数步表；全语料对拍抓到并修好 unpack 转置 bug；生产档性能按方程分化
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## pyqcd-einsum/dtype-parity-cuda - stage - 2026-11-14 09:46:06 +0800
- 主任务: CUDA 生产档四 dtype 复测（V100，隔离 mamba 环境）
- 日志文件: logs/v202611140946.txt
- 文件大小: 5290 bytes
- 触发原因: 阶段成果
- 关键内容: V100 生产档 16 单元格全部不慢于通用；CUDA 对拍 600 条 0 失配；基础环境已恢复
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/dtype-parity-cuda-v100 - stage - 2026-11-14 10:01:42 +0800
- 主任务: V100 CUDA 生产档四 dtype 复测与单精度判据纠偏
- 日志文件: logs/v202611141001.txt
- 文件大小: 5507 bytes
- 触发原因: 阶段成果
- 关键内容: 16/16 不慢于通用；双精度全量 0 失配；float32 临界格证明特化更准；基础环境已恢复
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/optimization-hardening - stage - 2026-11-14 12:21:06 +0800
- 主任务: einsum 攻坚：#1/#3/#4 评估、out= 与 cuBLAS 双副本两个 bug、生产档复测
- 日志文件: logs/v202611141221.txt
- 文件大小: 6709 bytes
- 触发原因: 阶段成果
- 关键内容: #4 采纳(热 14.6us/条)、#1 否决回退、#3 不做；修 out= 丢虚部与 cuBLAS 双副本；121 passed 0 failed
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/four-dtype-coverage - stage - 2026-11-14 12:32:08 +0800
- 主任务: einsum 测试面扩到四 dtype + 生产档 10 轮
- 日志文件: logs/v202611141232.txt
- 文件大小: 4981 bytes
- 触发原因: 阶段成果
- 关键内容: verify_native 16→49 项、plan_gate/topology 四 dtype；修两处测试口径；生产档 10 轮 16/16 不慢
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/more-test-groups - stage - 2026-11-14 12:55:18 +0800
- 主任务: einsum 新增三组结构契约（语义/分派/缓存）四 dtype
- 日志文件: logs/v202611141255.txt
- 文件大小: 3594 bytes
- 触发原因: 阶段成果
- 关键内容: 新增 25 项；套件 124 passed 0 failed；修三个测试自身缺陷
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/concurrency-and-coverage - stage - 2026-11-14 13:20:14 +0800
- 主任务: einsum 懒加载加锁 + dim≥5/GPU 并发覆盖 + 各 dtype 加速简报
- 日志文件: logs/v202611141320.txt
- 文件大小: 3885 bytes
- 触发原因: 阶段成果
- 关键内容: 124 passed 0 failed；冷启动并发可重入；CUDA 四 dtype 全赢、CPU 普遍略慢
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/full-metrics - stage - 2026-11-14 13:25:33 +0800
- 主任务: einsum 生产档完整数据表（绝对耗时 + 规模）
- 日志文件: logs/v202611141325.txt
- 文件大小: 3507 bytes
- 触发原因: 阶段成果
- 关键内容: 两表 32 格全量数据；CPU 重路径偏慢/轻路径赚，CUDA 16/16 全赢
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/topology-no-fallback - stage - 2026-11-14 13:50:27 +0800
- 主任务: 去掉 KUPL 拓扑兜底，两侧 topology 语义统一
- 日志文件: logs/v202611141350.txt
- 文件大小: 4819 bytes
- 触发原因: 阶段成果
- 关键内容: 去兜底；连带修探测方程与容差；124 passed 0 failed；基表 44/44 命中
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/opt-einsum-parity - stage - 2026-11-14 13:55:40 +0800
- 主任务: 新增 opt_einsum 对照测试组（数值/路径/行为/退化门）
- 日志文件: logs/v202611141355.txt
- 文件大小: 3777 bytes
- 触发原因: 阶段成果
- 关键内容: 9 项；全量 125 passed 0 failed；修正脚手架开销导致的 13x 误报
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## pyqcd-einsum/routing-evidence - stage - 2026-11-14 14:04:33 +0800
- 主任务: 修 allowlist 惰性解析 bug + CPU 步表选路证据标定
- 日志文件: logs/v202611141404.txt
- 文件大小: 3647 bytes
- 触发原因: 阶段成果
- 关键内容: 修 NameError 真 bug；三个判据假设被否；126 passed 0 failed
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## dev59 - final - 2026-11-14 23:16:01 +0800
- 主任务: pyqcd-einsum/Mom_curr-可变量契约修正 + dev59 打标推送
- 日志文件: logs/v2026111423.txt
- 文件大小: 5921 bytes
- 触发原因: 任务完成
- 关键内容: Mom_curr 从固定字面值改为可变量集合；蒸馏契约 10 passed、性能闸门 11 passed；全量 11→9 failed；dev59 已创建并推送
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## resume-20261114T082653 - stage - 2026-11-15 10:54:32 +0800
- 主任务: qcd-einsum 续跑：修复测试环境假设导致的两项失败
- 日志文件: logs/v202611151054.txt
- 文件大小: 7287 bytes
- 触发原因: 阶段成果
- 关键内容: 全量套件 125/1/4 -> 129/1/0；两处断言改为覆盖真实状态；发布物不含 GPU 限制
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## v3-order-fix - stage - 2026-11-15 11:20:43 +0800
- 主任务: v3 收缩序按生产尺寸定型 + CUDA 原生库构建
- 日志文件: logs/v202611151120.txt
- 文件大小: 7937 bytes
- 触发原因: 阶段成果
- 关键内容: 步表收缩序改生产尺寸定型（中位 222x）；topology 补 pack-bound 守卫；CUDA 原生库建成，GPU 侧 topology 可用
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## parallel-A-B - stage - 2026-11-15 11:49:34 +0800
- 主任务: 并行攻坚：cpu-einsums native 组 + v3 步表复数支持
- 日志文件: logs/v202611151149.txt
- 文件大小: 6737 bytes
- 触发原因: 阶段成果
- 关键内容: native 组 17/17 PASS（原整组 SKIP），169/169；复数接通 v3，rel ≤1.4e-15/7.9e-07；全量 129/1/0
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## remove-matx-einsums-perf - stage - 2026-11-15 12:45:21 +0800
- 主任务: 移除 Einsums/MatX + 生产尺寸性能重测
- 日志文件: logs/v202611151245.txt
- 文件大小: 7594 bytes
- 触发原因: 阶段成果
- 关键内容: 净删 6506 行且 qcd-einsum 不受影响（127/1/0）；四 dtype 重测 80 格全在容差内，复数与实数无系统差异，旧 v2 数字作废
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## v3-direct-input - stage - 2026-11-15 13:22:53 +0800
- 主任务: v3 输入侧 direct 直连
- 日志文件: logs/v202611151322.txt
- 文件大小: 5518 bytes
- 触发原因: 阶段成果
- 关键内容: 补 gemm_call_trans + 运行期 direct 判定；最差比值 62x→13.8x，seq=3 49ms→5.52ms；全量 127/1/0
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## parallel-CD - stage - 2026-11-15 14:30:19 +0800
- 主任务: 并行子任务：batch direct + CUDA 同步
- 日志文件: logs/v202611151430.txt
- 文件大小: 6434 bytes
- 触发原因: 阶段成果
- 关键内容: batch direct 放开（语料内 batch 步为 0，无性能变化）；CUDA 摘要 96→128 位修复恒 miss（对照 miss→hit）；全量 127/1/0
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## release-dev60 - final - 2026-11-15 17:29:58 +0800
- 主任务: 整理核查改动 + 更新性能文档 + 发布 dev60
- 日志文件: logs/v2026111517.txt
- 文件大小: 6093 bytes
- 触发原因: 任务完成
- 关键内容: 按 route 分组更正 topology 性能数据；128/1/0 全绿；提交 82641d51、push main、打并推 dev60，标签链 PASS
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-retest-dev60 - stage - 2026-11-16 00:52:23 +0800
- 主任务: dev60（HEAD aa048e8a）只读独立复测归档（复测作业日 2026-11-15）
- 日志文件: logs/einsum-retest-20261115.txt
- 文件大小: 108093 bytes
- 触发原因: 阶段成果
- 关键内容: A `_label_sizes`/batch 口径、B topology 路线与真 v3 性能、C CUDA（V100+NVRTC 12.4 预载）、D pack-bound 逐侧记账；隔离重建 2582 表 KUPL 库，附 6 项修复结论速览
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-equivalence-gain - stage - 2026-11-16 10:47:03 +0800
- 主任务: 等价映射层（`pyqcd/einsum/_equivalence.py`）实际性能收益量化（只读测量，重写前实现）
- 日志文件: logs/einsum-equivalence-gain-20261116.txt
- 文件大小: 40598 bytes
- 触发原因: 阶段成果
- 关键内容: 609 行；理论上界中位 1.86×/1.92×，视图口径映射仅 1.83×/1.70× 且 18/59、15/53 格变慢；`normalize_equation` 中位 39.4 ms（97% 在候选枚举），盈亏平衡 CPU 139 次 / GPU 32 次
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## einsum-guide-resume - final - 2026-11-16 12:46:09 +0800
- 主任务: 恢复 run 20261115T103110.iHuxVq：einsum 用户手册同步到 aeea4faf 并修正查询开销数字
- 日志文件: logs/v2026111612.txt
- 文件大小: 9349 bytes
- 触发原因: 任务完成
- 关键内容: 手册口径核对+点名校验入口复跑（41/107 全绿）+查询开销按 arity 重测（0.32-2.54ms）
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-equivalence-gain-errata - stage - 2026-11-16 15:18:05 +0800
- 主任务: 旧性能测量报告勘误（勘误基准 commit 02fdd54b，tag dev61）
- 日志文件: logs/einsum-equivalence-gain-20261116-errata.txt
- 文件大小: 25282 bytes
- 触发原因: 阶段成果
- 关键内容: A/B/C 三类：已作废 9 / 仍成立 6 / 需重测 8；旧报告测的是 aeea4faf 重写前的实现，GPU 全标 unverified（本机 cupy/nvrtc `--gpu-architecture` 报错）
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## einsum-guide-resume - stage - 2026-11-16 15:18:38 +0800
- 主任务: 并行子代理推进：旧报告勘误 + 手册补 §3.7 + GPU 栈诊断
- 日志文件: logs/v202611161518.txt
- 文件大小: 6405 bytes
- 触发原因: 阶段成果
- 关键内容: 3 路并行（勘误 A9/B6/C8、手册+176行、GPU 诊断定位到 nvrtc 13.2 错位）；产物均经本机复跑复核
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## einsum-equivalence-gain-v2 - stage - 2026-11-16 17:41:00 +0800
- 主任务: 等价映射重写后的收益全量重测（CPU 独占、重写后实现；对照 logs/einsum-equivalence-gain-20261116.txt）
- 日志文件: logs/einsum-equivalence-gain-v2-20261116.txt
- 文件大小: 38023 bytes（原始 35248 + 同日追加的「十、勘误」）
- 触发原因: 阶段成果
- 关键内容: gainV 中位 1.73 / gainC 1.62 / bound 1.69（16 格仅 seq 3 <1，且是本机"特化比通用慢"而非视图问题）；映射开销中位 0.50 ms vs 旧 39.4 ms（≈79×），盈亏平衡 139 次→4 次；冷启动 805 ms 未解决；§4.2 发现 `_alignment` 用"共有字母数"压过了零置换写法
- 验证: path, size, required sections, conflict markers；勘误见文末「十」（2589/256 是 seq 1..2589 前缀口径，全语料为 772/8638=8.9%）
- 批次状态: in-progress

## einsum-profile-cache-kernelforce - stage - 2026-11-17 13:24:45 +0800
- 主任务: qcd-einsum 0.4.4→0.4.5 与 profile-cache/kernel-force 收窄的可复用经验落盘并登记索引
- 日志文件: logs/einsum-profile-cache-kernelforce-20261117.txt
- 文件大小: 25628 bytes
- 触发原因: 阶段成果
- 关键内容: 10 条经验 + 2 条附注；复扫 8638 语料基数（772/8638=8.9%）、两层 _MATCH_CACHE 契约（内层不增长/外层 +8638）、status 7 根因去重、0.4.1–0.4.5 sdist-only（PyPI JSON）、版本竞态、--kernel 缩写、bypass_negative_cache、as_equivalence ~2.9ms 固定开销、_label_sizes 禁则、scratchpad 127；4 项 unverified 明列
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## einsum-profile-cache-route-20261117 - stage - 2026-11-17 18:21:46 +0800
- 主任务: qcd-einsum 画像路由/缓存的经验落盘（8 条：命中判据、generic 空元组、可重放性、稀疏写与 force_write/drop、提示诚实、反向断言、子代理交付）
- 日志文件: logs/einsum-profile-cache-route-20261117.txt
- 文件大小: 24475 bytes
- 触发原因: 阶段成果
- 关键内容: 30 组 tune 只落 1 行（3%）→按"真正按命中执行"跳过；generic 内部为 ()、if forced 误判；equivalence 不可重放 vs generic/backend 可重放（10 操作数 364–385 ms vs 2735–2792 ms）；force_write + 每键 4 条；drop 撤不回已落盘历史行；命中未采纳与 generic 强制的提示矛盾；反向断言 + durable 报告；2 项 unverified 明列
- 验证: path, size, required sections, conflict markers
- 批次状态: in-progress

## einsum-framework-convergence - stage - 2026-11-18 12:00:00 +0800
- 主任务: qcd-einsum 收敛重构的 12 条经验落盘（只写文档与注释，不改可执行代码）
- 日志文件: logs/einsum-framework-convergence-20261118.txt
- 文件大小: 14913 bytes
- 触发原因: 阶段成果
- 关键内容: 死代码判据（入口可达，非"看起来没人用"）、弱符号 Python 侧 0 命中是常态、git archive 隔离 A/B、删符号先 grep、forced_labels(None)==() 的显式布尔位、bool("false")==True、--help 不渲染 markdown、基线不可跨环境、kupl_topology 与 v2 是路线、optimize=auto 同名不同义；配套 docs/einsum_framework_convergence_20261118.md
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-topology-unification - final - 2026-11-18 17:51:00 +0800
- 主任务: 拓扑步表统一的口径 / 生成 / 交付经验归档（只写文档与代码注释）
- 日志文件: logs/einsum-topology-unification-20261118.txt
- 文件大小: 12205 bytes
- 触发原因: 阶段成果
- 关键内容: ROLE_SHAPES 唯一形状源、旧表作废；判据=新旧 sha256 必须不同 + 两次生成必须相同 + --verify 全零；两表不可互译（cblas 字节码 vs int8 活表位置对）；.gz 入库与双侧解压（mtime=0）；图纸生成物纪律与 seq 连续 1..N；[match]/[kernel] 分离与"删功能同步改提示"；配套 docs/einsum_topology_unification_20261118.md
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## einsum-tune-timeout - final - 2026-11-19 11:20:00 +0800
- 主任务: qcd-einsum `--tune` 卡死/超时/参照/准入的经验落盘（只写文档与注释，不改可执行语句）
- 日志文件: logs/einsum-tune-timeout-20261119.txt
- 文件大小: 12187 bytes
- 触发原因: 任务完成
- 关键内容: best-effort 超时实测（纯 Python 0.30s 准点抛 / 原生 2.34s 调用超限 1.99s 才抛）、fork 必 cudaErrorInitializationError、spawn 每组 497.6ms、组级窗口 =7×limit、参照门 2e6 元素（生产方程 2.56e8）、跳过参照须补自洽参照、先改写再强制内核（rel=1.54e-16）、旧性能页 30 个比例全删；配套 docs/einsum_tune_timeout_20261119.md 与 logs/kf/EXP3.report.md
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## readthedocs-acknowledgements - final - 2026-11-23 16:34:02 +0800
- 主任务: docs: 参考代码与参考 Git 仓库统一置于文档结尾并加强致谢
- 日志文件: logs/v2026112316.txt
- 文件大小: 5521 bytes
- 触发原因: 任务完成
- 关键内容: 更新双语 README、双语 RTD 站点与 refer/git-rep/README.md：致谢页移到导航末尾，集中列出 refer/ 参考代码与 refer/git-rep/ 固定 commit 的参考仓库
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## readthedocs-acknowledgements - final - 2026-11-23 16:42:29 +0800
- 主任务: docs: 致谢部分移至文档开头、对象单列子标题并使用贡献者全名
- 日志文件: logs/v2026112316-2.txt
- 文件大小: 5109 bytes
- 触发原因: 任务完成
- 关键内容: 按更正把双语 README、双语 RTD 站点与 refer/git-rep/README.md 的致谢移到开头；每个参考代码来源、参考仓库与开源软件单列子标题；缩写替换为董宏鑫、苏世皓、黄丞乐、张鑫、曾春华
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pypi-release-0517 - final - 2026-11-23 16:59:06 +0800
- 主任务: release: 发布 pyqcd 0.5.17（文档版项目页）并推送 stab51
- 日志文件: logs/v2026112316-3.txt
- 文件大小: 6057 bytes
- 触发原因: 任务完成
- 关键内容: bump 0.5.17 并上传 sdist 刷新 PyPI 项目页；安装态自检通过；push main 并打 tag stab51（沿用 0.5.16 包实现，无代码改动）
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## acknowledgements-group - final - 2026-11-23 17:14:20 +0800
- 主任务: docs: 致谢主体统一为中国科学院近代物理研究所格点QCD课题组
- 日志文件: logs/v2026112317.txt
- 文件大小: 3313 bytes
- 触发原因: 任务完成
- 关键内容: 将四份文档致谢中的个人名与拼音缩写统一为课题组致谢（含链接），跑通双语、Sphinx、文档示例与 API 门；按要求不重新构建、不发新版本
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## pypi-release-0518 - final - 2026-11-23 17:17:20 +0800
- 主任务: release: 发布 pyqcd 0.5.18（课题组致谢文档版）并推送 stab52
- 日志文件: logs/v2026112317-2.txt
- 文件大小: 3938 bytes
- 触发原因: 任务完成
- 关键内容: bump 0.5.18 并上传 sdist 刷新 PyPI 项目页；项目页验证课题组致谢且无人名；push main 与 stab52；沿用既有实现，无代码改动
- 验证: path, size, required sections, conflict markers
- 批次状态: complete
## absorb-donghx-nnlo-20261127 - final - 2026-11-27 16:23:28 +0800
- 主任务: absorb refer NNLO/line-mass/tail + push/tag stab54
- 日志文件: logs/v2026112716.txt
- 文件大小: 8161 bytes
- 触发原因: 任务完成
- 关键内容: 吸收 refer 新增的三项两圈/线质量/解析尾公式，新增 27 条契约；157 passed/18 skipped/3 failed（失败均为登录节点 GPU 驱动与 einsum 时序项）；push main 并打标签 stab54
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## absorb-refer-20261225 - final - 2026-12-25 05:17:51 +0800
- 主任务: 吸收 refer 新增内容：胶子匹配核/局域短距 OPE/fit_bare 契约/Blending BI 筛选
- 日志文件: logs/v2026122505.txt
- 文件大小: 8075 bytes
- 触发原因: 任务完成
- 关键内容: 吸收 refer 自 stab54 新增（373 refer 候选全处置：13 adapt/13 keep/347 reference-only）；新增 _gluon_matching/_gluon_short_distance/_bare_fit 与 BI 筛选，契约 15+9 用例通过，全量 162 passed/1 skipped/6 既有失败
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

## comments-skills-refer-20261225 - final - 2026-12-25 09:39:36 +0800
- 主任务: 为 PyQCD 生产源码补充详细注释、丰富 skills、同步参考子库并 push/tag
- 日志文件: logs/v2026122509.txt
- 文件大小: 9379 bytes
- 触发原因: 任务完成
- 关键内容: 140 生产源文件中文导读/注释（AST/词法审计仅注释）、新增 pyqcd-onboarding 并丰富 10 技能+README、更新 4 参考子库 gitlink；全量 162 passed/1 skipped/6 既有失败；push main + tag stab62 并远端核验
- 验证: path, size, required sections, conflict markers
- 批次状态: complete

