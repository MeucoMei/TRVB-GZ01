# TRVB-GZ-04：平动动力学与物理状态残差失配归因

本分支保存完整的 GZ-04 复现审计包及其逐片校验信息。研究结论为 **NO-GO：停止当前冻结 PX4 状态估计接口的 Gazebo 迁移路线**。GZ-01 至 GZ-03 的文件和负面结果保留；本轮没有重建 RR、修改控制器或启动原 132 次正式实验。

完整归档包含 781 个清单文件、13 份新 ULog、物理作用力证据、代码、辨识数据、图表、中文报告及先前阶段归档。

- 归档大小：1,162,716,210 字节
- SHA-256：`4ff85da547bc0986d5f1854c0005ccf92a0291f57522019967359248dfa20cf1`
- 分片：1,551 个；每片最多 750,000 字节，最后一片 216,210 字节
- 分片 Git blob SHA、编号、路径与长度：`parts_manifest.json`
- 交付完整性结果：`Delivery_Validation.json`

## 恢复和核验

在仓库根目录运行：

```sh
sh TRVB_GZ_04/restore_archive.sh
```

也可以手动执行：

```sh
cat TRVB_GZ_04/archive_parts/*/part-*.bin > TRVB_GZ_04_Final_Audit.zip
sha256sum -c TRVB_GZ_04/Final_Audit.zip.sha256
unzip -t TRVB_GZ_04_Final_Audit.zip
```

中文研究报告位于恢复后的归档 `reports/TRVB_GZ_04_Report_CN.pdf`（10 页）。归档校验通过只证明交付文件完整；研究准入结论仍为 NO-GO。
