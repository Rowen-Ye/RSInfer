# 从 Git 工作树验证 A3 上的 RSInfer

本次只复验 Qwen4-35B-A3B W4A8 文本推理。任务单见 [Windows-Agent-Prompt.md](Windows-Agent-Prompt.md)。报告交付后停止。Git 仓库提供源码，不包含模型、镜像或上游离线归档。

## 1. 在 A3 上取得指定版本

Windows Agent 通过 SSH 登录用户指定的 A3，复用现有 Git 仓库。下面的 `REPO` 指向原有检出，`MOUNT` 是专用验证容器持久化挂载的宿主机目录，`EXPECTED` 是交接时指定的完整提交号。先确认 origin 指向预期仓库。命令在宿主机执行，避免在容器内使用宿主机的 Git 凭据。

```bash
set -e
: "${REPO:?}" "${MOUNT:?}" "${EXPECTED:?}"
git -C "$REPO" fetch --no-tags origin refs/heads/codex/ascend-eager
REV=$(git -C "$REPO" rev-parse 'FETCH_HEAD^{commit}')
test "$REV" = "$EXPECTED"
EXP_HOST=$(mktemp -d "$MOUNT/retest-XXXXXXXX")
git -C "$REPO" worktree add --detach "$EXP_HOST/RSInfer" "$REV"
git -C "$EXP_HOST/RSInfer" rev-parse HEAD > "$EXP_HOST/commit.txt"
printf 'Host path %s, revision %s\n' "$EXP_HOST" "$REV"
```

不在原目录 pull、切换分支或覆盖改动。若主机无法直接抓取，可在 Windows 从同一 origin 获取提交并生成 Git bundle，经内网 SCP 传到专用目录，在 A3 使用 `git bundle verify` 和 `git fetch` 读入，仍须核对提交号。保留已有权重和 `stock.tgz`。若使用独立工作树，容器内只执行推理，所有 Git 操作都在宿主机进行。

## 2. 在 A3 宿主机选择实验环境

```bash
hostname
npu-smi info
free -h
docker image ls --digests
docker ps --format '{{.Names}}  {{.Image}}  {{.Status}}'
```

- 确认目标是用户指定的 A3。已有镜像标签为 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3`，内部重打标签时按实际镜像 ID 核实。查找已有权重目录，优先检查用户提供的路径、已有挂载和模型缓存。不要打印认证配置或完整容器环境。
- 优先复用专属实验容器，或用本地镜像新建隔离容器。沿用该机已验证的昇腾容器启动方式，禁止重新拉取镜像。以下示例假定专用持久化目录挂载到 `/work`，原模型目录只读挂载到 `/model`。已有容器沿用其实际路径和初始化脚本。只使用分配给本次实验的设备和端口，切勿操作其他服务。
- 核对宿主机设备、容器内设备和进程逻辑编号的对应关系。优先同一物理卡上两个空闲 Die。记录主机内存与容器限制，双进程 PLE 表合计约 42.92 GiB，建议容器至少有 64 GiB 可用主机内存。核对共享内存及 HCCL、Gloo 网卡配置。
- 以下命令均在 **A3 Linux 实验容器** 内执行。若使用不同挂载路径，请相应替换。读取 `AGENTS.md`、`.claude/skills/rsinfer/SKILL.md` 和 `deploy/ascend/README.md` 中与验证有关的说明。仅执行现有验证脚本，忽略历史交接文件和后续阶段规划。

## 3. 在验证容器运行一次功能验收

在启动验证脚本前，先安排另一个 SSH 会话或后台任务，按本次实验路径观察两个 worker 的 PID、启动时间、HBM 和加载日志。脚本结束即停止实例，不能事后靠进程列表补证。

使用与目标环境兼容的 Python 3.12 或更高版本及已配套的 torch、torch_npu、CANN、HCCL。对照 `deploy/ascend/requirements-a3.txt`，缺少必要依赖时记录阻塞及所需版本。勿用 CPU 依赖同步覆盖厂商运行时。继承已验证的设备掩码，不要在容器内重写物理编号。若缺失 pytest-timeout，记录单项超时保护缺失。hypothesis 用于仓库其他测试。这两个包不属于本次功能脚本的必要依赖。不要绕过证书校验安装依赖。

在容器内将 `EXP` 设为上一步新目录对应的挂载路径，先按既有方式初始化 CANN 环境。上次解压的 `stock.tgz` 可以跨复验复用。

```bash
set -e
: "${EXP:?}" "${ASCEND_RT_VISIBLE_DEVICES:?}"
cd "$EXP/RSInfer"
MODEL=/model
STOCK=/work/bundle/stock.tgz
OUT="$EXP/validation"
test -f "$MODEL/quant_model_weights.safetensors.index.json"
test ! -e "$OUT"
echo "f6acdabef13e49817b964136ae13e3a05364d1fec922599fc2ddc1fad6fa57c2  $STOCK" | sha256sum -c -
export OMP_NUM_THREADS=1
python deploy/ascend/validate.py --model "$MODEL" --archive "$STOCK" --out "$OUT"
```

`validate.py` 要求新输出目录。若出现环境或代码错误，保留现场和完整日志，不更改源码、测试门槛或权重。脚本会检查 14 个 safetensors 分片、索引、量化标记、`tokenizer-compat/`、真实 NPU 平台和算子，启动 40 层模型，测试长短请求、采样、GDN 探针热更新及回滚，并停止自己的实例。需要核对完整文件哈希时可以加 `--sha256`，会读取约 49 GB。

- 用 `gdn.log` 确认预填充实际选择的后端。`fla_npu.chunk64` 使用镜像已有的独立 A3 FLA 接口，`torch.chunk64` 使用当前设备上的分块张量运算。后者用于缺少兼容接口的环境，不需要安装新包。两者均不调用或试运行已出现段错误的 `torch_npu.npu_chunk_gated_delta_rule`。不要手工重试旧算子。
- 解码优先使用 `fla_npu.recurrent`，按 A3 FLA 的要求在每条序列的长度前加一个公共起始偏移 0。两条单 token 请求应得到 `[0, 1, 1]` 和槽位 `[0, 1]`，单条请求应得到 `[0, 1]` 和槽位 `[0]`。递归状态沿用 FP32。若接口缺失或签名不兼容，解码使用当前分块后端。执行失败或数值不合格时直接报错。检查 `result.json` 中 `versions.flash-linear-attention-npu-a3`，仅凭 `fla-npu` 为空无法判断模块是否可用。
- GDN 按 `[19, 6] → [1, 1] → [65, 1] → [1, 1] → [1, 1] → [1]` 连续写回状态。每步、每条请求的最小输出余弦和状态余弦都应大于 0.99，测试数据对应的每个状态槽都应有变化。用 `result.json` 的 `operators` 核对四个子进程的 `returncode`、`exit_code` 和异常时的 `signal`，结合各自的 `.log` 和 `.log.stderr` 定位失败。负返回码表示信号终止，例如 `-11` 对应 `SIGSEGV` 和 shell 退出码 `139`。脚本对算子子进程启用了 Python 故障栈记录。
- `result.json` 为 `smoke_passed` 表明功能检查通过，未验证外部基线一致性。若已有获准的可信参考输出，可额外进行准确性对照。无需另起其他引擎。
- 若为 `failed`，检查对应步骤的 `.log`、`.stderr`、`engine-run/engine.log` 和 worker 日志。记录首个失败步骤、复现条件、调用栈、源文件和行号。保留 `report.zip`，它包含控制记录和日志末尾。发生设备或进程异常时仅处理本次实验实例。
- 复核两个 worker 的 PID、最近的 `core.plan`、实际加载清单和权重读取日志。若证据不足则标明未测。检查日志中各 worker 的 `npu_eager`、图模式 `off`、空图桶和预期昇腾实现。脚本只在临时副本中加入标记。

## 4. 回传并停止

将报告写到 `$EXP/A3复验报告.md`。按下表填写实测证据。逐项用 PASS、FAIL、BLOCKED、NOT RUN 标识。先记录主机、镜像 ID、驱动和库版本、可见设备、模型目录、Windows 和 A3 的项目位置、容器映射、`commit.txt` 以及实际执行的命令。注意区分以下证据。

| 检查 | 结果依据 |
|---|---|
| 完整模型与 NPU | 查看 `validation/weights.log`、`platform.log`、分算子日志、服务启动日志及 worker 的最新执行计划。确认 40 层、真实 W4A8、双进程和 HCCL |
| 推理与一致性 | 核对 `result.json` 的 `generations`、`seeded_sampling`、输出 token 数量、长输入覆盖和双进程一致性。未做外部对拍时不要写成跨引擎精度通过 |
| 热更新及回滚 | 结合 `dry-run.json`、`apply.json`、`rollback.json` 和 worker 日志，核对 GDN 标记、输出、身份、PID 及权重加载。区分单元未重载和实际未重新读取权重的证据 |
| 结束状态 | 查 `stop.log` 及 `stop.log.stderr`，确认仅本次实例停止。如果强制中断后仍有残留，确认路径和身份后仅用 `python deploy/rsinfer.py stop --run "$OUT/engine-run"` 处理本次实例 |

对照持久化挂载把容器内的 `$EXP` 换算为宿主机路径。使用 Windows 的 `scp.exe` 取回报告，以及实际生成的 `validation/result.json` 和 `validation/report.zip`。文件需符合公司内网传输规定。若阻塞发生在脚本启动前，仍写阻塞报告。不得复制权重、认证文件或整套运行环境。

保留服务器项目与原始日志，报告两端文件路径。**验证结束即停止，不另起服务，不修改算子，不做调优。**
