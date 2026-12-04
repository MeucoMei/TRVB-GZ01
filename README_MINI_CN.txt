TRVB-GZ-01 精简原始资料包（供 G0-G2）
全部源码、参考、任务和协议均按原路径直接从原始归档提取，未改动。已核对原协议 9 项冻结哈希、2 项 AB 哈希、runner SHA-256。
本包不是完整研究归档：省略历史批量轨迹、其他研究结果和上游完整性清单对应的大量文件，因此不能用全量 verify_package.py 判断完整性。用本包 SHA256SUMS.txt 检查本包文件，再与 TRVB_boundary/results/protocol.json 的冻结哈希对照。
原始控制入口：TRVB_P0P1_Study/source/TRVB_P0_Research_Audit/input/CG01G_R3/rc_complete.py（Policy: ORIGINAL, RC, PROJECTION）。原始 18 状态：TRVB_boundary/results/tasks.json。原求解器版本见 TRVB_boundary/results/protocol.json（不是旧 requirements.txt 中的版本）。
原始运行脚本、AB 输入、配对汇总及 R3 补充材料已附。可以先运行同状态首输入复验与 Gazebo 接口审计。历史完整闭环轨迹不在本包中；不要声称已复验全部历史数据。依赖与插件需在本地核验。此处没有实际运行求解器或 Gazebo。
