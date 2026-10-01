# Hospital 第三方来源

此处 LICENSE / NOTICE 逐字复制自当前 AWS Hospital 包，仅保留该包原有声明。
`simulation/hospital` 保存 AWS Hospital 的单层 world、该 world 实际引用的 AWS 模型及原 LICENSE/NOTICE。来源为既有仿真 bundle 中的 AWS Hospital World（bundle 记录 revision `7161eb8`）。

未复制 Fuel 独立模型；`simulation/hospital/fuel_models.txt` 从 world 的 model URI 与 AWS models 目录差集提取，共 43 项。下载接口的 OpenRobotics owner 来源于 AWS 原 setup/fuel utility。逐模型版本及许可仍须核实，不将 AWS 声明自动扩展到这些模型；`scripts/fetch_hospital_assets.sh --list` 可离线检查依赖，`--fetch` 当前拒绝下载。
