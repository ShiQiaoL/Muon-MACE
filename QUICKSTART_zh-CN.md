# Muon-MACE 中文使用说明

本仓库按 MACE 原生路径组织：YAML 配置 → 训练 → 评估 → ASE。
代码、配置和文档放 GitHub；数据、结果表和缓存放
[Hugging Face](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data)。
模型权重的发布目标是独立的 Hugging Face 模型仓库，不提交到 GitHub；
本次发布不包含论文模型权重。

## 安装与真实训练

使用 Python 3.11；mace-torch 与本项目共用 mace 命名空间，
不要在同一环境同时安装。

~~~bash
git clone https://github.com/ShiQiaoL/Muon-MACE.git
cd Muon-MACE
python -m pip install -r requirements-cpu.txt
python -m pip install --no-deps -e .
python examples/cpu_training/run.py --output-dir outputs/cpu_training
~~~

示例生成解析 Lennard-Jones 能量／力标签，执行 MACE 两阶段训练、
断点续训、命令行评估、ASE 加载和力的有限差分检验。
模型为 cpu_h2_stagetwo.model，验证结果为 metrics.json。
这是软件测试，不是论文精度；每次使用空输出目录。

GPU 用户先安装适合设备的 PyTorch，再执行：

~~~bash
python -m pip install -e ".[muon]"
~~~

用自己的数据时直接使用 mace_run_train --config；
[训练文档](docs/TRAINING.md)说明输入和参数。
CPU 示例与论文 200-epoch 配置放在不同目录。

## 下载数据与复核

~~~bash
mace_muon_download --artifact paper --output-dir outputs/paper-artifacts
mace_muon_download --artifact selector --output-dir outputs/selector-cache
python tools/verify_paper_results.py --data-root outputs/paper-artifacts
python tools/verify_selector_realization.py --input outputs/selector-cache \
  --reference-dir outputs/paper-artifacts/data/selected_indices
python figures/fig4_off24_selection_49k/plot.py --data-root outputs/paper-artifacts
~~~

从 0.2.1 起，下载器逐文件获取数据，不再下载压缩包。
它固定 Hugging Face 提交和 manifest 哈希，并核验每个文件的大小及 SHA-256；
已验证的本地文件直接复用，不覆盖冲突文件。

Hugging Face 上按[选择器](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/selection)、
[结果表](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/results)、
[图表数据](https://huggingface.co/datasets/shiqiao123/Muon-MACE-data/tree/main/figures)
分目录展示，共 52 个数据文件；中英文 README、字段字典、文件目录表说明用途、单位和来源。
也可以直接用 Git 获取原生目录：

~~~bash
git lfs install
git clone https://huggingface.co/datasets/shiqiao123/Muon-MACE-data
cd Muon-MACE-data
git lfs pull
~~~

原生目录用于浏览和独立分析；上面的复现命令使用下载器提供的历史路径。
两种目录的对应关系见[复现文档](docs/REPRODUCIBILITY.md)。

五臂比较使用同一 seed-123、label-aware pool；
teacher checkpoint 的历史身份仍无法恢复，缓存可以复现选择结果。

## 测试与来源

~~~bash
python -m pytest -q
python examples/cpu_optimizer_smoke.py
~~~

前者包含 hybrid 和 AdamW 的真实训练测试，后者验证论文的八个矩阵
和实际参数分组。保留的是实际研究快照，不直接替换为最新版 MACE。
[上游差异](docs/UPSTREAM.md)与[模型发布状态](docs/MODELS.md)分别说明边界。
