# 昇腾执行与测量检查表

以下示例对应 RSInfer 的 Qwen4 A3 eager 适配。不同分支先核实 `deploy/rsinfer.py`、`deploy/ascend/validate.py` 与本次任务单。默认分支可能缺少该平台。不要为匹配示例去切换用户工作树、升级运行库或改设备分配。

## 复验与调优分开

1. 复验沿用指定版本的 `deploy/ascend/Windows-Agent-Prompt.md` 和 `deploy/ascend/README.md`，保存结果和证据后按任务单停止。`smoke_passed` 只说明相应功能检查通过。没有外部参考输出时，准确性结论限于已做的相对回归。
2. 获准进入 RSI 后，从通过验收的同版源码、锁文件、镜像和权重重新装配干净基线。核对宿主机、容器可见设备、进程逻辑编号和 HCCL 配置，使用分配给实验的资源。不要覆盖现有服务或运行目录。参考验收的 serve 参数，在 A3 上用独立端口和运行目录。当前 CLI 用 `--device npu` 和 `--cuda-graph off`，多设备参数仍名为 `--gpus`，填容器可见范围内各 rank 的不同逻辑编号。不要直接套用机器物理编号。
3. 在该版本的 A3 Linux 容器内装配时，`STOCK` 指向已核对的本地 stock.tgz，`BASE` 指向尚不存在的实验目录。缺少离线归档时不要省略参数触发下载。

```bash
python deploy/ascend/assemble.py --archive "${STOCK:?}" --device npu --workspace "${BASE:?}"
```

## 每次变更

运行目录 RUN 必须指向本次独占的实验实例。A 是当前最佳工作区，B 是仅有本轮差异的工作区。以下命令仅适用于源码候选。先在 A 完成基线测量。

```bash
python deploy/rsinfer.py control check --run "${RUN:?}" --source "${B:?}"
python deploy/rsinfer.py control apply --run "$RUN" --source "$B" --dry-run
```

核对所有 rank 的计划后，才在授权范围内切换到 B。检查变更结果和下表各项，完成 B 的正确性检查和去探针计时。

```bash
python deploy/rsinfer.py control apply --run "${RUN:?}" --source "${B:?}" --wait-empty
```

恢复 A 前也要预览并核对计划。只在计划符合预期且引擎可正常操作时执行恢复，随后复查并复测 A。

```bash
python deploy/rsinfer.py control apply --run "${RUN:?}" --source "${A:?}" --dry-run
python deploy/rsinfer.py control apply --run "$RUN" --source "$A" --wait-empty
```

配置候选单独使用 control apply 的 `--config`，保留生效前的精确配置并验证能恢复，再做 dry-run 和实际切换。若原键未显式设置，写回默认值可能改变 Identity，须能还原原始配置或改用干净实例对照。热更拒绝、撤回失败或计划要求重启时，记录真实动作，不能计作成功的原地热更。

| 证据 | 如何检查 |
|---|---|
| 引擎身份 | 记录变更前后和恢复后的 Identity、活跃 worker PID 与启动时间、重载单元清单、权重读取日志。没有重载权重单元只说明清单情况 |
| 设备 | 逐个核对本次运行的 worker 日志，取最新 core.plan。确认 platform 为 npu_eager、cuda_graph.mode 为 off、buckets 为空。该版本主动关图时 reason 为 disabled，符合预期。若本次未重载 plan，注明沿用上次计划并用新请求日志确认当前代码 |
| 模型实现 | 当前 Qwen4 默认计划在 prefill 和 decode 的 layers.qwen4@1 下应选中 ascend.qwen4.*，核对 gdn、attention、hc、ple、moe。候选可能改变 solution 名称，须与预期差异相符。核对实际后端、输入及命中次数 |
| 正确性 | 覆盖短输入、分块边界、长输入、混合长度、连续解码、并发与前缀状态隔离。核对各 rank 的 token ID、长度和结束原因。有状态算子逐步比较输出与状态。使用当前验收脚本的阈值，不能把某模型的阈值推广到全部算子 |

## 从观测选检索标签

| 观察 | 可单独传入的标签 | 核验重点 |
|---|---|---|
| Decode 有短算子和主机间隙 | GDN、卷积窗口、短算子、同步 | 先区分实际 recurrent 后端、分块路径与外围索引。当前 A3 版本明确禁用曾崩溃的 torch_npu.npu_chunk_gated_delta_rule，不能因旧经验而重试 |
| 长输入搬运变多 | QSA、KV、FIA、布局 | 分块、选块、尾部 token、掩码与跨请求槽位。当前验证场景覆盖至少 2052 个输入 token，其他模型以其真实边界为准 |
| 多 rank 耗时差异大 | MoE、HCCL、负载不均、分组矩阵乘 | 对齐各 rank 的时间线、路由分布和集合通信到达时间，区分慢 rank 与通信本身 |
| 主机查表或拷贝等待 | PLE、主机查表、D2H、H2D | 核对主机内存、数据依赖、哈希与历史 token，排除隐式同步 |

先采短时 NPU 和主机时间线，使用环境中已批准且可用的工具。避免把异步下发的 CPU 耗时当作设备完成时间。计时窗口前后核实设备完成语义，去掉逐步同步与诊断输出后再做正式测量。按相同预热做多次独立测量，保留原始值及波动。只有首个非空文本块时间时标为首段延迟。总吞吐使用成功请求的实际输出 token 总数除以整个测量窗口的墙钟秒数，同时列出失败、超时和提前结束的请求。
