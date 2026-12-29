# 基于机器学习的共享单车租赁需求预测与影响因素分析

2026 秋《基于 Python 的问题解析》期末项目

- 姓名：**李泽涵**
- 学号：**2026101559**
- GitHub：**https://github.com/mjts0217/RUCISBD-python-final-2026101559**

## 研究问题

利用 UCI Bike Sharing 数据集的时间与气象特征，预测 Washington D.C. Capital Bikeshare 的小时租赁量。比较岭回归、随机森林、直方图梯度提升树（HistGradientBoosting），探究小时、工作日、天气等变量与需求的统计关系。本研究预测的是给定当小时气象条件下的需求，非已验证的提前一小时实际天气预报任务。

## 目录

```text
bike_sharing_project/
├── main.py                     # 完整实验、绘图、验证与异常处理
├── report.py                   # 将正式论文 Word 导出为同名 PDF（需 LibreOffice）
├── verify.py                   # 独立校验数据、日期边界、保存的预测与指标
├── requirements.txt            # 实测依赖版本
├── README.md
├── data/
│   ├── hour.csv                # 官方原始小时数据（未修改）
│   ├── uci_original.zip         # 官方完整压缩包
│   ├── Readme.txt              # 官方说明
│   └── README.md               # 数据引用、许可、SHA-256
├── figures/                    # 9 幅英文标注实测图表
├── results/                    # 数据审计、EDA、CV、测试预测和误差分析 CSV/JSON
├── run.log                     # 实际执行日志
├── 李泽涵2026101559期末大作业.docx  # 本人修改后正式论文（可编辑）
└── 李泽涵2026101559期末大作业.pdf   # 正式提交版（由 Word 导出）
```

## 环境及一键复现

实测 Python 3.12.16，numpy 2.3.5、pandas 2.2.3、scikit-learn 1.8.0、matplotlib 3.10.8；其他依赖见 requirements.txt。普通 CPU 即可。

1. 下载仓库或解压 ZIP，在项目根目录打开终端。请不要在 ZIP 内直接运行。
2. 建议建虚拟环境（Windows 可以从 PowerShell 执行）：

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --jobs 2
python verify.py
```

低内存电脑可用 `python main.py --jobs 1`。Linux/macOS 可设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`，避免嵌套多线程。数据默认使用内置原始 CSV；执行过程无须联网。可加 `--data path/to/hour.csv` 指定新文件，但若数据与原始数据不同，报告中的原始数据专属说明和文字需要同步更新。运行覆盖 figures/ 和 results/ 对应文件。

3. 如需重新导出正式论文 PDF（当前 ZIP 已包含 Word 和 PDF 两个版本）：
- 推荐直接用 Microsoft Word 或 WPS 打开 `李泽涵2026101559期末大作业.docx`，检查中文字体及最终页数，然后导出为同名 PDF。
- 如已安装 LibreOffice 且 `soffice` 或 `libreoffice` 在 PATH 中，也可执行：

```bash
python report.py
```

该程序只导出已编辑的 Word 文件，不重新排版、不改变论文内容，也不重新训练模型；如果重新修改模型或数据，请同步检查和更新论文中的结果。初始实验原始代码、CSV、各折结果及图表均保留。

## 评估方案与防泄露说明

- 原文件 17,379 行 × 17 列。生成 timestamp、排序、校验范围、缺失、重复、总量恒等式。缺失时间戳不等于缺失单元格；不凭空补 0，不跨缺失小时插值。
- 2012-08-07 按日期切分：训练 13,891 条，测试 3,488 条。采用训练日期上的 3 折扩展窗口验证，完整日不跨训练/验证。
- 12 个可解释时间和气象特征；不使用 casual、registered、instant 或目标衍生列。Ridge 的独热编码与标准化封装 Pipeline，在每一折重新拟合；树模型使用原始 0/1、序数编码和归一化气象值。
- 每种模型搜索 4 个配置，CV 平均 RMSE 最小者为该算法最佳；在全部训练数据重拟合，最优算法由 CV 决定，后做测试。测试分数不反馈至调参。保留训练均值参考。
- MAE、RMSE 均越小越好，R² 越大越好。预测值保留原始连续输出，不做事后裁剪。
- 随机种子 42；直方图梯度提升禁用随机内部早停。并发与软件/硬件差异可能造成末位浮动。

## 实测结果

| 调参后模型                | 训练期 CV RMSE | 测试 MAE | 测试 RMSE | 测试 R²  |
| -------------------- | -----------:| ------:| -------:| ------:|
| Ridge                | 110.74      | 98.90  | 133.87  | 0.6314 |
| Random Forest        | 81.23       | 44.82  | 69.57   | 0.9005 |
| HistGradientBoosting | 79.46       | 42.80  | 65.33   | 0.9122 |

CV 选中梯度提升树，但调参前该模型的测试 RMSE 为 64.83，低于调参后的 65.33。不能根据测试集逆向重新选参；这说明验证提升不保证未来窗口同步改善。结果详见 results/model_metrics.csv 和 results/grid_search.csv。

## 结果文件说明

- data_audit.json：行数、时间边界、原始数据哈希及审计；
- cv_folds.csv：每折相互隔离的日期边界；
- train_summary.csv / train_correlations.csv / hourly_means.csv / weather_summary.csv / temp_summary.csv：训练期 EDA；
- grid_search.csv：每种候选参数、三折 RMSE、均值、标准差、基准及最优标记；
- model_metrics.csv / selection.json：基准与调参后模型成绩、选中算法及参数；
- test_predictions.csv：每个测试时刻真值及三个调参模型预测；
- hourly_errors.csv / weather_errors.csv：CV 选中模型的分组误差；
- permutation_importance.csv：测试集置换重要性（描述性，不再用于调参）。
- verification.txt：原始数据、时间划分、预测真值、调参结果和三种模型测试指标的独立检查结果。

## GitHub 与提交

项目仓库地址：https://github.com/mjts0217/RUCISBD-python-final-2026101559 。将本目录中的项目文件上传到该仓库（不必上传虚拟环境），确认老师拥有访问权限。身份及仓库信息已统一填写；按作业要求仅将 `李泽涵2026101559期末大作业.pdf` 发送至 2025104250@ruc.edu.cn；ZIP 是项目备份与 GitHub 上传材料，不是邮件附件。截止 2026-12-30 23:59（课程通知为准）。

## 引用及许可

数据来源：Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894 （CC BY 4.0）。
Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. Progress in Artificial Intelligence, 2, 113–127. (Online first: 2013). https://doi.org/10.1007/s13748-013-0040-3
项目依据 scikit-learn 用户指南实现：https://scikit-learn.org/stable/
