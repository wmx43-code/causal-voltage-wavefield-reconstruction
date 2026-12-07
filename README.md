# V8 真黑箱因果全网电压波场重构

**English summary.** Code and manuscript sources for "Causal Black-Box Voltage
Wavefield Reconstruction From Sparse PMUs Under Unknown Sources and Uncertain
Topology". The archived release, data, and the package that reproduces the
manuscript's numbers (`V8_reproduction.zip`, with an English README that maps
every table and figure to its files) are on Zenodo:
[doi:10.5281/zenodo.24918241](https://doi.org/10.5281/zenodo.24918241)
(all versions; resolves to the latest).
This repository holds the original V8 receiver package (`engine/`,
`replay.py`), the manuscript sources (`paper/`), and the scripts added for the
submitted version (`experiments_review18/`). All results are simulation-based.
The documentation below is in Chinese.

**License.** Code: MIT (`LICENSE`). Manuscript sources, documentation, and
data/result files: CC BY 4.0 (`LICENSE-CC-BY-4.0.md`).

主输出是每个已到达时刻、每个母线的电压幅值变化（pu）。每次调用同时返回候选源、候选线路、条件区间、量测外层和冲突标记。当前窗口为 48 个故障前样本和 128 个逐帧样本，采样间隔为 20 ms。论文和结果按这个边界解释。

## 在独立目录运行

将 V8_code.zip 和 V8_data.zip 解压至同一空目录，合并两个压缩包的 engine 文件夹。运行环境是 64 位 Windows、Python 3 和 NumPy，原运行版本见环境清单。两个本地计算库为 Windows x64 DLL，C 源码在 engine/native。直接运行归档版无需安装电力系统仿真器。发布包的 Git 源码和实验数据分别归档，数据包内含响应库。

~~~powershell
python engine/audit_zero_dae.py
python replay.py --grid IEEE39
python replay.py --grid WECC --all --sweep
~~~

第一条命令核对规格、输入策略、静态审计规则和反向测试。第二条复算一个事件；第三条复算指定网的全部原生及五档扫频记录，追加确认队列只含原生档。打印隐藏站整段 SSE 和逐帧输出摘要是否完全相同。不同 BLAS 或编译器可能产生舍入差异；程序另外核对 SSE 数值。原生档直接使用保存的相量。其余四档只缩放同一实测噪声样本的幅值分量。每条数据独立使用自己的 48 帧基线。

## 输入和评分

- engine/public 中每个网仅保存名义复导纳、运行点、母线和线路标识、安装映射、二端口印章、名义负荷、公开设备类型与铭牌容量。混合站可有两类设备。
- assets/development 中仅含已安装站的开发录波。assets 中各测试队列下的 packets 仅含网络名、故障前电压和电流、逐帧电压和电流。truth 在单独目录。replay.py 先得到整段逐帧预测，再打开真值评分。
- 每个事件有 128 行，隐藏站由公共母线序号排除直接安装电压 PMU 的母线得到。间接推算得到的邻站仍按隐藏站计分。点和范围都是相对于故障前的电压变化。
- 主实现由 engine/online.py 的 OnlineWindow 提供形状、数值和窗口长度检查。每个事件创建一个独立窗口并逐帧调用 step。engine/runtime.py 加载响应库，engine/core 中的推断模块不打开数据文件。
- assets/cases.csv 给出每条记录的逐帧 SHA-256 与积分平方误差。assets/scoring、assets/baseline_scores 和 results 给出主试验以及外部对照的数值。候选数组中的线路 0 代表未切，后续列依次对应 edge_id。点值摘要覆盖点、源和线路集合，区间另有覆盖和宽度评分。
- 输出中的 lo、hi 是经过模型误差余量扩大后的条件区间。outerlo、outerhi 是依赖量测误差和负荷假设的外层。conflict 标记冲突时，所给点采用回退规则。首窗最大噪声和留站开发误差都不是未来误差的确定上界。
- 按共同激励 seed 聚合两个动作后再作主比较。新队列、既有回放、修复后追加确认各自统计。运行点与故障母线可以重复，记录总数不能当作独立母线数。

## 重建公开端口库

在解压目录运行 python rebuild_banks.py IEEE39 即可把该网的分组端口库重新拟合到单独的 rebuilt 目录。拟合只读取公开文件和该网的开发站录波。未通过独立终端替换检验的设备保持组参数。bank 的 calibration.json 含每一项开发文件摘要、候选参数、评分与 eta。

## 参考模型和现场边界

GRU-SHRED 使用开发集隐藏真值。V7 使用给定源址、固定拓扑和整段时间窗。DAE-KF 和 Oracle-DAE 使用名义机网内部模型，仅作为外部基线运行。protocol 保存本机研究工作区中的实验驱动版本，涉及旧工程、仿真配置与外部软件的数据生成或白箱基线再训练，需要恢复原研究依赖。这与使用归档包复算 V8 逐帧预测是两个复现范围。

paper 包含可编译的 IEEEtran 稿件（TPWRS 投稿版，共 10 页，无补充材料）及其全部图片，执行 pdflatex manuscript.tex 两遍。原版 V7 与 V8 在技术访问权、源址设定、时序、样本及结论上均有区别。现场传输网实测和含通讯延迟的硬实时仍须另行验证。

## 投稿版追加实验（experiments_review18）

这一目录是 TPWRS 投稿版新增分析的脚本和结果。脚本通过 `sys.path` 引用本机运行时目录 `F:/claude1/tmp/review4/runtime`，在其他机器上运行前要改成本地路径。训练缓存 `lc_cache`（约 380 MB）未归档，可由脚本重新生成。

- 学习曲线（论文 Table III）：`learning_curve.py` 训练 Ridge-VI 和 GRU-VI，`tabulate_learning_curve.py` 汇总；结果在 `learning_curve/` 和 `learning_curve_summary.csv`。`strong_baselines_summary.csv` 是 48 条标签的对照。
- 常数敏感性（论文 Table VI）：`constant_sensitivity.py` 逐个改动常数重放开发队列，`tabulate_sensitivity.py` 汇总；逐条结果在 `sensitivity/`，汇总在 `sensitivity_est_summary.csv` 和 `sensitivity_dec_summary.csv`。
- 图 3 重绘与噪声半径：`fig3_redraw.py`、`fig3d_radius_delays.py`、`prefix_radius_sensitivity.py`。
- 图 1、3、4 版面重绘（只改版面，数据不变）：`fig_layout_redraw.py`。图 1 按阅读顺序重新编号并标时间单位，图 3(c) 挪开数字标签，图 4 加 18 ms 回退截止线。
- 运行点偏移队列上的标签基线：`shift_baselines.py`、`shift_ridge_only.py`、`diag_shift.py`、`diag_shift2.py`、`tabulate_shift.py`，结果在 `shift_ridge_only/` 和 `shift_ridge_only_summary.csv`。这组结果没有写进论文：名义与偏移记录来自不同激励，每格只有 4–8 个事件，比较受事件组成影响。
- `tabulate_*.py` 中写出 `supp_*.tex` 的部分对应已撤回的技术报告，论文不再使用这些表。
