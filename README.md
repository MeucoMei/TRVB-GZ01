# TRVB-GZ01

## PX4/Gazebo 仿真复现：原始核心资料已恢复

已从原始 `TRVB_GZ01_Core.zip` 解压并提交 123 个文件，逐文件比对 Git blob SHA，全部一致。原始控制器、冻结参数、初始状态及实验记录未修改。

### 本地恢复与完整性检查

```bash
git clone https://github.com/MeucoMei/TRVB-GZ01.git
cd TRVB-GZ01
sha256sum -c SHA256SUMS.txt
```

先阅读 `README_MINI_CN.txt` 与 `TRVB_boundary/README_CN.md`。

- 控制器原始目录：`TRVB_P0P1_Study/source/TRVB_P0_Research_Audit/input/CG01G_R3/`
- 控制器：`rc_complete.py`（Policy: ORIGINAL, RC, PROJECTION），并保留原始依赖代码。
- 原始评分权重：控制器目录下的 `inputs/physical_weights.npz`。
- 三组 RR 冻结参考：控制器目录下的 `r2_results/references/{0300000,0500000,0750000}/RR/product.npz`。
- 18 个初始状态：`TRVB_boundary/results/tasks.json`。
- 原冻结实验协议及哈希：`TRVB_boundary/results/protocol.json`。
- 历史对照数据与结果：`TRVB_boundary/prior_AB/` 和 `TRVB_boundary/results/`。
- 运行与回放入口：`TRVB_boundary/run.py`、`TRVB_boundary/replay_check.py`。
- R3 补充材料：`R3_Supplement.pdf`。

### 复验原则

当前仓库为精简核心包，不是完整历史归档。历史全量轨迹及部分上游结果未包含。不要使用完整上游包的 `verify_package.py` 判断此精简包是否完整；应检查本仓库的 SHA256SUMS.txt 和原冻结协议。根目录 README_Codex_CN.md 为此前完整归档的交接说明，现有核心文件已经展开，无需再解压其中提到的 ZIP。

先核验本地 Python、求解器插件及版本与原协议；复验同状态三个控制器的输出，再进行 PX4/Gazebo 接口与工程准入测试。正式闭环实验必须等待准入通过。

本次只完成文件恢复和上传，未实际执行求解器或 Gazebo 仿真。不得将文件完整性检查视为仿真通过。
