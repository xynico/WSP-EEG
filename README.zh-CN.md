# WSP-EEG 第一版

[全部 86 份被试结果](reference/participants.csv) · [九库汇总](reference/summary.csv) · [写权重的指令和方式](study/GENERATION.md) · [独立生成实验](study/results/regeneration.csv)

所有编号均为库内编号。Wang、Dong 只取编号前 10 人，EEGMMIDB 取前 9 人，其余六库覆盖所选任务的全部被试。董库三条重复测试窗在计分前排除。12JFPM 原划分是已有开发结果上的探索性比较。

## 复现步骤

在仓库根目录运行。第一行只依赖 Python 标准库，用逐人数据重算主表。后续命令从原始数据运行，需 Python 3.11、curl 和数 GB 空间。请先查看 [来源与数据说明](README.md)。

~~~bash
python check.py
conda create -n wsp-eeg python=3.11 -y
conda activate wsp-eeg
python -m pip install -r requirements.txt
python study/replay.py --prepare --original
python check.py --raw
~~~

reference 存放冻结的结果，study/results 存放可重建的结果。全流程会覆盖工作表。复算沿用留存的 GPT 数字矩阵，能离线解码。每类校准 3 次，SSVEP、MI 和 P300 分别采用谐波、功率差和时域对比。baseline 是对应任务基线，identity 保留白化后的通道，eig3 是等增益前三个方向，scaled 用取整卡片按绝对特征值加权，random 是 16 次随机对照的平均，swap 是其他人空间层的平均准确率，wsp 为本人空间层，similarity 是与解析空间度量的余弦相似度。

更多协议见 [SSVEP](study/ssvep/README.md)、[运动想象](study/mi/README.md)、[P300](study/erp/README.md)。原始数据许可由各来源独立规定。本项目仅供离线研究。
