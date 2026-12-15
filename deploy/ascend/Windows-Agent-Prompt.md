# Windows Agent · 通过 SSH 复验 Qwen4-35B-A3B W4A8

本次只做功能验收。通过、失败或受阻都要交付报告并停止。不要自动修复、调优或切换候选，不要修改已有服务、旧验收目录或权重。

1. 在 Windows 上使用现有 SSH 认证连接指定 A3，核实主机身份。复用上次验证的镜像、只读模型、离线包、环境脚本和专用容器。重新核对授权范围、两个 Die 的占用、内存和设备映射，不要根据上次的空闲状态直接启动。不要降低 SSH 或 TLS 校验。
2. 在 A3 宿主机的 RSInfer 仓库核对 origin，获取分支 `codex/ascend-eager`。核对交接时指定的完整 Git 提交，按本目录 README 在容器持久化挂载下新建独立 Git 工作树。保留原分支、本地改动与上次结果。若 A3 无法访问 origin，可在 Windows 从同一 origin 获取已核对的提交并用 Git bundle 转交。禁止覆盖或重置已有工作区。
3. 记录 Git 提交、镜像 ID、权重目录、设备、驱动及运行库版本。读取新工作树的 `AGENTS.md`、`.claude/skills/rsinfer/SKILL.md` 和 `deploy/ascend/README.md` 的验收说明。初始化原容器的 CANN 环境，确认 Python 和 torch_npu 可用。核对 `stock.tgz` 的 SHA-256。仅使用现有环境，不要替换厂商运行库。
4. 在运行脚本前开始采集本次 worker 的 PID、启动时间、设备占用和加载日志。使用新源码、全新持久化输出目录和原来的离线依赖包，执行
   ```bash
   python deploy/ascend/validate.py --model "$MODEL" --archive "$STOCK" --out "$OUT"
   ```
   核对 `platform.log` 的三项检查、`result.json` 的 `operators` 和 `gdn.log` 中选择的预填充及解码后端。记录 `flash-linear-attention-npu-a3` 版本。核对六步 GDN 每条请求的输出余弦、状态余弦和状态最大变化量。特别检查双请求与单请求 Decode 的长度、槽位及状态类型。保留首个失败步骤、退出码、信号和调用栈。不要另行探测已发生段错误的旧算子，不得用 CPU 模拟代替真机结果。
5. 逐项验收 14 分片、包测试、GDN/PLE/Attention/MoE 数值、双进程 HCCL、真实 40 层加载、长短输入和采样。核查两个 worker 的最新执行计划为 `npu_eager`、图关闭、实现符合预期。保留两项性能开关的默认关闭状态。仅使用脚本的临时 GDN 标记验证热更新和回滚，核查实际标记、输出 token、身份恢复、PID 和权重重载记录。禁止用单元清单代替权重实际读取证据。
6. 无论结果如何，检查本次引擎已停止。只恢复本次临时启动的专用容器到原状态，保留源码、日志和工作区。生成中文 `A3复验报告.md`，逐项写 PASS、FAIL、BLOCKED 或 NOT RUN。附复现命令、首个失败位置、与上轮的差异、证据及未覆盖项。未与可信输出对拍时，只报告功能和回归结果。将报告和实际生成的 `result.json`、`report.zip` 复制到 Windows 新目录，核对两端 SHA-256。不得外传日志或认证信息。交付后结束任务。
