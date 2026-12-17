# CT-KV Stage 1 + 2 + 3 全量端到端实验

给本地 AI 的任务是完成 **BBH 全部 27 个配置和 NLP-LR 全部 21 个已纳入报告的任务**，逐任务及分 benchmark 输出准确率、缓存大小、准备时间和测试时间。不要停在 Boolean 或 pilot。原始输入固定在 `e540d188b9fa2370bc9f695ecf6a049971acf357`。本文件是实验计划，尚无全量组合的实测结果。

## 1. 直接执行

在仓库根目录拉取 `main` 后，用原实验的 Linux 环境运行 [run.py](../../context-tuning/scripts/stage123/run.py)。**全量入口是 `all`**，会自动先跑 smoke、再覆盖全部任务的第一个 seed，最后补齐其余种子并生成报告。

```bash
git pull --ff-only
python context-tuning/scripts/stage123/run.py plan
CUDA_VISIBLE_DEVICES=0 python context-tuning/scripts/stage123/run.py all
```

- `plan` 只需 Python 3.10+、NumPy、SciPy 和 scikit-learn。它重放原始示例选择并检查冻结的题号、示例顺序与五组规模，不加载 GPU 模型。
- `all` 还需要支持 BF16 的 CUDA 设备、匹配硬件的 PyTorch、Transformers 4.47.1、Accelerate 及下文的本地数据。脚本仅读取本地权重。若缓存未自动命中，把 `BBH_SNAPSHOT` 和 `GPT2_SNAPSHOT` 设为各自 Hugging Face snapshot 的绝对目录，BBH 目录名必须是下文的 revision。NLP-LR 需要 `context-tuning/metaicl-data/data/<task>/<task>_16_87_test.jsonl`。若缺失，在 `context-tuning/` 目录运行 `hf download allenai/metaicl-data --repo-type dataset --local-dir metaicl-data`。
- 可用 `smoke`、`first` 分别停在四项预检或全任务首个 seed。两套环境分开时分别追加 `--suite bbh` 和 `--suite nlplr`，跑完后在同一输出目录运行 `python context-tuning/scripts/stage123/run.py report` 重建总表。完整 `all` 已包含汇总。全量运行或汇总缺项会返回非零退出码。
- 默认输出到 `results/ctkv_stage123/`。独占同一块 GPU 串行计时。每条轨迹原子写入。中断或修复环境后重复原命令即可续跑。脚本会核对已完成的轨迹。更换代码、输入或硬件时，使用新的 `--out` 目录，分开保留各轮结果。不要覆盖历史实验。
- 先看 `REPORT.md`，再看 `bbh/` 和 `nlplr/` 下的 `coverage.json`、`failures.json`、`per_seed.csv`、`per_task.csv`、`summary.csv` 和 `paired.csv`。原始记录在 `raw/`，计划与环境保存在 `plan.json` 和 `environment.json`。只有同一任务同一 seed 五行齐全才进入对比。两套都标为 Complete 后才能引用为全量结果。

先在 Boolean、Penguins、financial_phrasebank、ai2_arc 各跑 seed 1000 的五行。随后先覆盖两套 benchmark 所有任务的第一个 seed，再补齐其余种子。短跑仅检查对齐、计时与显存，不按准确率挑选方法。某任务失败要保留原因，继续独立任务并重试。未补齐不得称为全量。

## 2. 固定五组对照

| 组名 | 示范选择 | 实际保留的 demo KV | BBH 更新步 | NLP-LR 更新步 |
|---|---|---:|---:|---:|
| baseline | A 随机 | 100% | 16 | 200 |
| s1 | D 代表性筛选 | 100% | 16 | 200 |
| s12 | D | 50% | 16 | 200 |
| s13 | D | 100% | 8 | 50 |
| **s123** | **D** | **50%** | **8** | **50** |

主比较固定为 **s123 − baseline**。再报 s1−baseline、s12−s1、s13−s1、s123−s12、s123−s13。最后两项分别隔离压缩后的少步更新和少步更新下的压缩效果。五组不能单独识别所有三阶交互。所有组都更新 K 和 V，使用原始 answer loss。

每个 task × seed 只训练三条轨迹。A 全缓存读终点，D 全缓存、D 剪枝分别读中间和终点。保持 16/200 步余弦学习率计划，在第 8/50 次 optimizer.step 后复制独立快照，继续到终点。不要缩短 scheduler 或把 half-delta 当作 8 步。快照、评测不得改变训练 RNG、缓存或模型状态。三个训练顺序随 seed 轮换。

## 3. 数据与实现

- **BBH** 用 Llama 3 8B Instruct，revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`，BF16、SDPA。使用 [27 个任务文件](../../results/ctkv_bbh27_head_selection/data/bbh) 和 [kit manifest](../../results/ctkv_bbh_k_only_half_delta_quick/kit/data/manifest.json) 的 50 条 support、原始 test_ids、prompt、生成上限和评分器。不要给每个任务强凑 200 题。每轮共 5,157 题。27 个配置均跑 1000–1002，Boolean 单独补至 1019。每个任务 10-shot。汇总时每个配置等权，另外保留 Boolean 20-seed 结果。
- **NLP-LR** 用 GPT-2 Large，12 个分类、9 个选择题任务，每个 16-shot、种子 1000–1009。复用 [冻结任务](../../results/ctkv_refinement/nlplr_jobs.jsonl) 和 [共同题号](../../results/ctkv_refinement/common_test_ids.json)，共 10,096 题。保持 1,024 token 限制和既有有效示例过滤。按最低候选答案平均 token NLL 判分。每任务报告 accuracy，分类另报 macro-F1。沿用 [环境及数据准备](../../context-tuning/README.md)。
- **Stage 1** 按 [refine.py](../../context-tuning/refinement/refine.py) 的 Selector，A 走原随机抽样及展示顺序，D 在 32 组候选里匹配 support pool。Boolean 和 NLP-LR 核对 [原示例及顺序](../../results/ctkv_refinement/selection.jsonl)。其余 BBH 用同一算法扩展。固定真假、是非或有效性标签用 classification，局部选项字母、数字和生成序列按单组 open 处理。禁止从测试题选示例。
- **Stage 2** 在完整 prefill 后、第一次更新前做一次 answer_attention 物理剪枝。预测每条 demo 答案时屏蔽自身，在层、头、答案预测位置取均值，各 demo 等权。全局保留得分最高的 max(1, floor(0.5 × N)) 个 demo 位置，平分按原顺序，保留所有指令。所有层 K/V 同一索引并按原序紧凑存储。同步裁剪 owner，leave-one-out 仍遮住整条示例。后续 position_ids 从原始前缀长度开始。不能只 mask 或减少整条示例。
- **BBH 实现** 复用 [kit 的 fit 和 decode](../../results/ctkv_bbh_k_only_half_delta_quick/kit/bbh_eval/ctkv.py) 及 [27 配置数据适配](../../results/ctkv_bbh27_head_selection/bbh27_run.py)。用 full/1.0 或 answer_attention/0.5，train_scope=kv，microbatch=2，Adam，dropout 0.10，optimizer seed 0，lr 0.001，clip 1。原 kit 的 worker.load_inputs 只接受两项，完整 27 项用 manifest 的 spec 和 benchmark_rows 读入。
- **NLP-LR 实现** 复用 [Stage 3 训练](../../context-tuning/stage3_nlplr.py) 和 [Stage 2 的 answer_attention](../../context-tuning/stage2_nlplr.py)。对每层 K/V 沿 token 维 index_select，重新计算压缩后的 demo 起始边界，但在训练和评测保留原 position offset。AdamW、weight decay 0、lr 0.001、clip 1、full batch、dropout 0.05、optimizer seed 0。用原始完整前缀长度确定有效训练样本及共同题号，避免剪枝额外引入样本。

## 4. 计时与验收

1. 预热后在计时边界同步 CUDA。记录从 support 选择到可用缓存的 ready_s = 示例选择 + 示例编码 + prefill + 剪枝打分与搬移 + 更新。另报 adapt_s（从 prefill 开始）、eval_s（相同已编码测试题）和 ready_s + eval_s。排除加载模型、调试、快照及中间评测。不能直接把步数比写成加速比。
2. cache_mib 按可复用 K 和 V 张量的实际字节数除以 2^20。指令保留，实际存储降幅未必 50%。训练峰值显存单列。每条记录保存示例 ID、题号、答案、预测、正确性、训练步、保留位置、硬件和各项开销。
3. 验证同一 task/seed 五组的题号和 gold 完全一致，D 各组示例顺序完全一致，物理压缩后的 KV 长度正确且非空，训练无 NaN。预期 BBH 294 条轨迹、490 个端点、94,355 条预测，NLP-LR 630 条轨迹、1,050 个端点、504,800 条预测。共 **924 条轨迹、1,540 个端点、599,155 条预测**，不含预热。
4. 准确率先按 seed 平均再按任务等权。时间和大小逐任务报中位数，配对节省率 = 1 − 新/旧，配对加速比 = 旧/新。每个任务内同时重采样 seed 和共同题号 5,000 次，共用各方法抽样索引，报配对差值 95% 区间。系统指标按 seed 配对。两套 benchmark 分开汇总。区间跨零时说明不确定性，不能用不同配置各自最好的数字拼接三项提升。

## 5. 给报告的交付

输出逐 seed、逐任务、逐 benchmark 的 CSV、配对差值与区间、覆盖检查、失败清单和 REPORT.md。报告首页放两张五行表，附每个任务的 baseline 与 s123 对照、改对/改错数、存储降幅、适应及准备加速比。正文分别回答准确率是否提升、缓存是否实际缩小、计入选择和剪枝后是否仍更快。保留负结果和任务间差异。历史分数仅用于排错，所有主结果必须来自本轮同一环境的测量。

