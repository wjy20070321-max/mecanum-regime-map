# mecanum-regime-map

**控制器工作区间地图（Regime Map）生成工具**。

给定一组控制器和一组工况参数，自动跑完实验网格，标出每个控制器在哪些区域可用、哪些区域会出现不确定行为，最后输出区间地图和迁移区域审计图。适合做控制器选型前的快速摸底。

## 能做什么

- 从 JSON 配置读取冻结的实验协议（种子、显著性水平、工况网格）
- 批量运行确认性实验与鲁棒性扫描
- 生成工作区间地图、迁移区域审计图
- 内置完整性测试，防止配置和协议被误改

## 快速开始

```bash
pip install -r requirements-lock.txt
python tests/smoke_test.py
python tests/test_protocol_config.py

python src/confirmatory_analysis.py
python src/confirmatory_maps.py
```

## 目录

```
src/            核心脚本（实验、分析、绘图、配置校验）
experiments/    冻结协议配置（JSON）
tests/          完整性测试
requirements*.txt
```

## 说明

- 实验配置中的 `evidence_label` 为 `SIMULATED`，所有结果均为仿真。
- 协议版本号写在配置里，改动配置会导致完整性测试失败——这是故意的。
- 默认参数用于演示，不代表实测平台。

## License

MIT
