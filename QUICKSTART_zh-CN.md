# Muon-MACE 中文快速开始

本仓库保留 MACE 0.3.15 原有的训练、预处理和评估入口，并加入论文实际使用的
`SafeMuonWithAuxAdam` 与五臂选择协议；它不是另起炉灶的训练框架。

## 安装与检查

```bash
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
mace_muon_protocol describe --json
python -m pytest -q
python tools/verify_paper_results.py
python examples/cpu_tiny/run_example.py --output-dir outputs/cpu_tiny
```

Muon 固定为 KellerJordan/Muon commit
`6399c658d3c4a3356ba823fa6664b10e23871068`；程序不会自动改用
`torch.optim.Muon`。

## 五臂选择

```bash
mace_muon_protocol select --input /path/to/selector-cache \
  --mode combined_80_20 --seed 123 --target-size 49000 \
  --output-dir outputs/combined_80_20
```

模式为 `random_within_pool`、`representative_100_0`、`residual_0_100`、
`combined_80_20`、`combined_50_50`。输出含索引、输入/输出哈希和 manifest。
论文实现固定 seed 123、label-aware 300k pool 和 49k target；当前命令会拒绝
把其他 seed/target 伪装成论文复现。

精确重建依赖六个派生 cache，合计 207,573,905 bytes。它们以版本化 release
附件发布：`https://github.com/ShiQiaoL/Muon-MACE/releases/download/v0.1.0/muon-mace-selector-cache-v0.1.0.zip`。
ZIP 的 SHA-256 为
`7aea8e19c79c13955957eee48d35f2fc18701cfc81b792a6fbe40c17ae638bf7`；源数据 DOI
`10.17863/CAM.107498` 的权利元数据为 MIT。仓库同时附五组最终索引供核验。
CPU tiny example 只验证程序行为，不是论文数值实验。
