# 空间矩阵的生成记录

主实验由当前 GPT 会话和并行的同型号会话直接写出带符号的整数。写入步骤没有调用数值求解器、用代码生成权重或用测试成绩挑选矩阵。特征计算、白化、按组 Frobenius 归一化和执行由本地程序完成。同行复核应使用保留的权重。生成式输出可能随提示、会话和采样而变化。未设置可供重放的采样种子或温度。

## 主要实验

- 12JFPM 原始实验与四轮换组沿用 12JFPM/v3/cards*.txt 和 personal*.txt。v3 在已获知前两版测试表现后开发，校准块内部轮流验证以确定谐波增益和渐变窗。查看对应 plan.md 和 lock_*.json。
- 新增数据的输入按数据类型保存在 ssvep_cards.txt、mi_cards.txt、erp_cards.txt。每位记录列出编号、通道和每组矩阵的下三角，数值乘 100 后取整。初批各套 S01 到 S03 由主会话填写 initial.txt。其后首批数据的协议扩展到了 76 份新增记录，新增 SSVEP、MI 各由一个并行会话写入 extra_ssvep.txt、extra_mi.txt，新增 P300 由主会话写入 extra_erp.txt。
- 每行开头为唯一记录编号，其余为行优先、组优先的整数。每组 3×C，一到两组。SSVEP 先第一带，再其余四带共享的矩阵。MI 依次为 8–12 和 12–30 Hz。P300 为一组。
- 主实验的指令要点为读取通道名和每张小矩阵，直接写三行。对诱发电位，第一行保留共同变化最强的通道及其符号，后两行补充较弱的方向。MI 关注左右手方差差值较强的方向，正负均可。各行允许不同增益。SSVEP 和 P300 的摘要对迹归一，MI 的差值按 Frobenius 范数归一。
- 这些是任务说明的归纳。原会话中包含此前的研究上下文，分批提示没有设置为独立同分布抽样。直接写入的矩阵与解析的 Eig3、Scaled3 分别计分。Scaled3、方向交换与重新生成均为主结果之后补做的分析。

## 12JFPM 独立重复

三个新会话不继承主对话，各自读取同一份校准卡片。以下是独立重复使用的指令，输出名分别为 repeat_A.txt、repeat_B.txt、repeat_C.txt。任何再次生成均应单独存档，避免覆盖留存矩阵。

> You are an independent GPT weight writer in an EEG experiment. Read ONLY the calibration cards in outputs/12JFPM/v3/cards.txt in this workspace, using PowerShell Get-Content. No other inputs or files, models or numerical solvers. For each anonymous participant S1 to S10 there are two calibration summaries, each an 8 by 8 symmetric trace-normalized harmonic second moment of whitened EEG templates, shown as its lower triangle multiplied by 100 and rounded. For each, directly write a signed three-row spatial filter, emphasizing the strongest coherent pattern in the first row and complementary directions in the remaining rows. Preserve relative gains. Write integers of absolute value at most 12. The entries must come from you directly, without using any computation tools to derive them. Save to outputs/study/repeat_A.txt as 60 plain rows of 8 integers each, no labels, ordered by participant, group, row, exactly as read. Only use tools to read specified file, write the coefficients, and check dimensions. Return after finishing.
