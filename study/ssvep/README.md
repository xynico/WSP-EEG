# 公开 SSVEP 数据准备与复核

下表记录数据准备阶段的试次数。评估时会对所有测试窗再次与校准窗进行逐字节比较。Dong2023 的 S02 目标 24 和 S03 目标 5、34 在区块 4 与区块 1 的整段原始波形完全相同（目标编号从 1 开始）。features.py 从所有方法中统一排除这三条测试窗，实际测试为 397 次。S02 和 S03 保留 39、38 个测试类别的召回率，其他参与者保留 40 个。每次判别仍在 40 个候选中进行。原始文件、预处理后的 NPZ、校准摘要和权重未改动。

每套数据按原始被试编号从小到大取样。每名被试保留所有正式试次，每次只取一个 1 秒窗。校准为按原始记录顺序每类最早 3 次，测试为其余试次。三套研究的人群、刺激方式、采集设备和类别数均有差异，适合分开报告。

| 数据 | 被试编号 | 类别 | 每人有效试次 | 校准 | 测试 | 通道数 | 采样率 |
|---|---|---:|---:|---:|---:|---:|---:|
| Wang2016 | S01–S10 | 40 | 240 | 120 | 120 | 8 | 250 Hz |
| Dong2023 | S01–S10 | 40 | 160 | 120 | 40 | 8 | 250 Hz |
| MAMEM3 | S01–S11 | 5 | 125 | 15 | 110 | 4 | 128 Hz |

每个 prepared/数据集/Sxx.npz 含原始通道量纲下去均值并重采样的 x，维度依次为试次、通道、时间。y 从零开始，freqs[y] 给出该试次的目标频率。cal 为一维布尔掩码，True 表示校准。channels 是按输出顺序排列的通道名。source_trial、source_start、source_fs 分别给出原始试次标识、窗首在原始记录中的零基索引和原始采样率。输出 fs 固定为 256 Hz。manifest 逐人提供原始下载链接、上游校验值、文件 SHA-256、输出 SHA-256 和每类试次数。

统一窗首为刺激起点加 135 ms，在原采样率上四舍五入到最近的采样点。先截取 1 秒原始信号，再分别对每个试次每个通道去均值，调用 SciPy resample_poly，padtype 为 line，仅用窗内信息做边缘延拓。每窗输出 256 点。上采样不会增加原始带宽。预处理脚本不做解码或基于结果的试次筛选。

## Wang2016

来源为 [Wang 等的原论文](https://doi.org/10.1109/TNSRE.2016.2627556) 和 [MOABB 的 Zenodo 镜像](https://zenodo.org/records/14865172)，后者标注 CC BY 4.0。原库 35 人，前 8 人有使用经验，当前按编号取样，经验分布与全库有差异。

按照镜像 Readme.txt 读取 data，维度为 64×1500×40×6。每段有 0.5 秒刺激前记录，原始窗口用索引 159 至 408，共 250 点。采用 64-channels.loc 的第 54、55、56、57、58、61、62、63 导，依次为 PO5、PO3、POz、PO4、PO6、O1、Oz、O2。第 1–3 块校准，第 4–6 块测试。[MOABB 的类别表](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/ssvep_wang.py) 按每组 8 个目标排列，零基标签 k 的频率为 8 + (k mod 8) + 0.2 × floor(k / 8) Hz。

## Dong2023

来源为 [Dong 与 Tian 的原论文](https://doi.org/10.26599/BSA.2023.9050020) 及 [Zenodo 镜像](https://zenodo.org/records/18847318)，镜像标注 CC BY-NC 4.0。该库为青少年被试的半干电极记录。eegdata 的尺寸为 8×1250×40×4。原始窗口同样取索引 159 至 408，第 1–3 块校准，第 4 块测试。

镜像网页和 [MOABB 代码](https://github.com/NeuroTechX/moabb/blob/develop/moabb/datasets/ssvep_dong2023.py) 将第 4、5 导记为 PO7、PO8。随数据发布的 [8-channels.mat](https://zenodo.org/records/18847318/files/8-channels.mat?download=1) 中 chanlocs.labels 与 urchan 对应 PO5、PO6。此处采用原始通道表，原始第 4、2、1、3、5、7、6、8 导依次记为 PO5、PO3、POz、PO4、PO6、O1、Oz、O2，实际电极位置仍有命名歧义。目标顺序按 MOABB 的事件表，零基标签 k 的频率为 8 + 0.2 × k Hz。

## MAMEM III

来源为 [Georgiadis 等的 MAMEM SSVEP Database v1.0.0](https://doi.org/10.13026/C29591)，使用 [PhysioNet 的实验三](https://physionet.org/content/mssvepdb/1.0.0/) ，标注 ODC-By 1.0。该库推荐引文为 [Oikonomou 等，2016](https://arxiv.org/abs/1602.00904) 和 [Pollard 等，2026](https://doi.org/10.1038/s44360-026-00096-z)。

纳入每名被试 a 至 e 五个正式会话的 i、ii 两半，分别有 12 和 13 个试次。排除独立适应记录 x。Emotiv EPOC 有 14 导，按 .hea 标签选取后部 P7、O1、O2、P8，按头文件的基线和增益换算为微伏。逐个 .dat 校验记录长度和所选通道的首样本、数字校验和。读取 .win 的开始与结束标注，核对频率一致、持续 640 点。窗首为每个开始标注加 17 点，取 128 点。

标签依次为 6.66、7.5、8.57、10、12 Hz。FREQUENCIES3.txt 的正式序列第 3 个值为 9.57，与实验频率表及各记录对应 .win 的 8.57 不符。采用实际 .win 的逐试次标注。测试各类数量为 17、22、27、22、22，类别不均衡。由于每类取最早三次，部分测试试次可能早于其他类别的第三次校准，适合作为离线分析。S03 的校准数据中 O1 和 O2 各有 1 个恒定窗，整段多通道仍有信号，按既定规则保留。

## 在项目根目录复算

```powershell
.\work\cpu\python.exe -B outputs/study/ssvep/prepare.py Wang2016 1 2 3 4 5 6 7 8 9 10
.\work\cpu\python.exe -B outputs/study/ssvep/prepare.py Dong2023 1 2 3 4 5 6 7 8 9 10
.\work\cpu\python.exe -B outputs/study/ssvep/prepare.py MAMEM3 1 2 3 4 5 6 7 8 9 10 11
```

脚本使用 work/ssvep 缓存。原始文件缺失或与上游校验值不符时重新下载。验证 Zenodo 原始文件的 MD5 及 PhysioNet 记录的 SHA-256 后，逐人写入标准化文件与来源清单。重复制备会重写对应输出。
