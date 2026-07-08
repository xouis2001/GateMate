# GateMate

GateMate 是一个早期原型项目，用来探索流式细胞术（FACS / flow cytometry）自动画门和客观阈值分析的可行性。它最初的目标是把 FCS 文件读取、单细胞门、GMM 聚类、Optuna 参数寻优、荧光阈值计算和结果报告串成一个可交互的小工具。

> Project status: archived prototype. This repository is shared as a personal learning record and research-tool experiment, not as a finished product.

## 为什么做这个项目

手动画门依赖经验，也很难在不同样本之间保持完全一致。这个项目尝试把部分流程自动化：用 FSC/SSC 信号辅助识别主要细胞群，用 FSC-A/FSC-H 或 FSC-W 过滤双联体，再对荧光通道进行阈值分析和组间比较。

项目最后没有发展成稳定工具，但它记录了我第一次尝试把生物实验分析问题拆成数据读取、算法、可视化和应用界面的过程。

## 当前功能

- Streamlit Web 界面：按步骤上传 FCS 文件、选择通道、配置分析并查看结果。
- CLI 入口：可通过命令行批量分析一个 FCS 文件夹。
- FCS 数据读取：基于 `fcsparser` 读取事件矩阵和通道信息。
- 自动画门探索：包含 GMM、Mahalanobis 距离、单细胞门和碎片过滤等尝试。
- 荧光阈值分析：支持 percentile、FPR、mean+SD、GMM 等阈值思路。
- 报告输出：生成文字报告、CSV 汇总和若干诊断图。
- 测试雏形：`tests/` 中保留了核心算法函数的单元测试。

## 快速开始

建议使用 Python 3.10-3.12，并在虚拟环境中运行。当前依赖中的部分科学计算包在 Windows + Python 3.13 上可能需要源码编译，因此不建议直接使用 Python 3.13：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

启动 Web 界面：

```powershell
streamlit run app.py
```

使用 CLI 分析一个 FCS 文件夹：

```powershell
python main.py -i "C:\path\to\fcs_files"
```

常用 CLI 参数示例：

```powershell
python main.py -i "C:\data" --trials 100
python main.py -i "C:\data" -o "C:\results" --debug
python main.py -i "C:\data" --control "C:\data\unstained"
```

## 配置

主要配置在 `config.yaml`：

- `core_settings.n_trials`：Optuna 寻优次数，越大越慢。
- `core_settings.mahal_confidence`：Mahalanobis 距离门的置信度。
- `singlet_gate.enabled`：是否启用单细胞门。
- `channel_patterns`：不同仪器通道名的匹配规则。
- `fluorescence.marker_map`：荧光通道到 marker 名称的映射。
- `control`：对照样本和阈值方法相关配置。

如果程序提示找不到 FSC/SSC 或荧光通道，通常需要先根据仪器导出的通道名更新 `config.yaml`。

## 输出文件

默认结果会写入输出目录，常见文件包括：

- `analysis_report.txt`：文字分析报告
- `gating_summary.csv`：样本画门汇总
- `fluorescence_detail.csv`：荧光通道详情
- `group_comparison.csv`：组间比较结果
- `threshold_sensitivity.csv`：阈值敏感性扫描数据
- `gating_run.log`：运行日志
- `*.png`：画门、荧光面板和诊断图

这些文件通常由本地运行生成，不建议直接提交到 GitHub。

## 测试

安装依赖后运行：

```powershell
pytest -q
```

如果测试在导入阶段失败，优先确认 `requirements.txt` 中的依赖是否已经安装，尤其是 `optuna`、`scikit-learn`、`fcsparser` 和 `streamlit`。

## 已知限制

- 这是早期原型，不保证在所有 FCS 文件、仪器通道命名或实验设计上稳定工作。
- 自动画门结果对参数、通道质量、补偿矩阵和对照样本非常敏感。
- 不同流式平台的 FSC/SSC、Height、Width、Area 命名差异需要手动配置。
- 当前 UI 和 CLI 仍有明显实验性质，错误处理和用户引导不完整。
- 部分算法选择只是探索性实现，不代表最优或被充分验证的流式分析流程。

## 免责声明

GateMate 不是临床、诊断或监管用途工具。自动画门和阈值结果仅可作为研究分析辅助，不能替代专业人员对原始数据、实验设计、补偿、对照和生物学结论的复核。

## License

This project is released under the MIT License. See `LICENSE` for details.
