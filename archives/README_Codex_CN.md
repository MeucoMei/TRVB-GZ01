# TRVB-GZ-01 原始资料交接（仅归档恢复，不是新实验）

本交接包由已保存的原始文件组合而成，内部 ZIP 保持原始字节。没有改动控制器、参数或实验结果，也没有执行 Gazebo。先核验 SHA256SUMS.txt；不要覆盖唯一原始副本。

## 解压与控制器定位
在本地 Linux 的独立目录中解压本包，再解压两个原始实验 ZIP：

```bash
sha256sum -c SHA256SUMS.txt
unzip TRVB_P0P1_Reproducible_Study.zip
unzip TRVB_Boundary_ClosedLoop_Study.zip
```

冻结控制器目录：
`TRVB_P0P1_Study/source/TRVB_P0_Research_Audit/input/CG01G_R3/`

- `rc_complete.py`：同一个 `Policy` 类的 `ORIGINAL`、`RC`、`PROJECTION` 分支；`model('RR', rho)` 获取原模型。
- `run_g.py`、`run_r2.py`、`run_r3.py`、`vendor/CG01D/code/block_mpc.py`：原依赖。
- `inputs/physical_weights.npz`：Q、R、P、hx。
- `r2_results/references/{0300000,0500000,0750000}/RR/product.npz`：三个冻结参考，包括 A、B、F、y、vertex_inputs、D、w、hx、hu、reference_id、disturbance_scale。
- `TRVB_boundary/results/tasks.json`：18 个原始 10 状态初值，12 material、6 control，含原始首输入、切换扰动和分类；不要重新抽样。
- `TRVB_boundary/results/protocol.json`：冻结协议、9项源码/参数哈希、2项 AB 输入哈希及 runner 哈希。
- `TRVB_boundary/prior_AB/{protocol.json,rows.json}`：前序静态状态与首输入对照。
- `TRVB_boundary/results/episodes/`：132 条保存的原始线性闭环轨迹、求解尝试及评分摘要。
- `TRVB_boundary/results/paired_results.csv`：原配对评分。
- `TRVB_boundary/run.py`、`replay_check.py`：原复跑/审计入口。

归档恢复时已核验：边界包协议的9个冻结文件哈希、2个AB哈希、runner哈希全部匹配；tasks.json 共有18项，12 material、6 control；保存的trajectory.npz共132个。未重新求解QP。

## 原实验环境与复验
近边界协议记录 Python 3.13.5、NumPy 2.3.5、SciPy 1.17.0、CasADi 3.7.2；QP 使用 ProxQP（备选 OSQP），LP 使用 HiGHS（备选 HiGHS-IPM）。注意 P0P1 包根 requirements.txt 记录的是较早研究的不同环境（Python 3.12.16、CasADi 3.8.2），不能将其当作近边界实验的准确环境。先检查本地可用版本、求解器插件及实际差异。

先在 P0P1 原始目录执行 `python verify_package.py`，再按 `TRVB_boundary/README_CN.md` 在独立副本中复验：

```bash
cd TRVB_boundary
python run.py ../TRVB_P0P1_Study ./prior_AB ./rerun
python replay_check.py ../TRVB_P0P1_Study ./prior_AB ./rerun
```

完整复跑不等同于 Gazebo；上述历史实验为线性动力学。TRVB-GZ-01 应复用冻结控制器，先审计 PX4/Gazebo 接口及实际输入生效，不得把数值复跑当作非线性飞行验证。

## 其他资料
R3 Supplement 是当前补充材料；R3 双语 LaTeX 包中的 evidence 和独立 Novelty Audit 为补充 S19 专项检查（36状态、108方案），不是全量原始闭环源包。更早历史证据另有 TRVB_Evidence_Chain_Source_and_Evidence.zip 等归档。
