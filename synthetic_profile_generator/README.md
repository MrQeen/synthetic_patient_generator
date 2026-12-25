# Synthetic PSCI profiles and role prompts

Generate a fictional patient with post-stroke cognitive impairment (PSCI) and two English prompts for a rehabilitation conversation. Give `patient.txt` to the model playing the patient and `therapist.txt` to the model playing the therapist. Both prompts use the same case and scenario. Generating the files runs locally and requires no API key, participant data or companion repository.

## Generate a prompt pair

From this directory, use Python 3.10 or later. This example generates one case with moderate cognitive impairment (MoCA 20; `cognition.overall=mild` is the VCI status and covers the mild and moderate levels) and a personal narrative for an everyday-functioning check-in.

```bash
python -m pip install -r requirements.txt
python synthetic.py --mode query --where cognition.overall=mild --n 1 --seed 42 --with-persona --out output/example_profiles.json --role-prompts-dir output/check_in
```

The prompts are saved as `output/check_in/syn_0001/patient.txt` and `output/check_in/syn_0001/therapist.txt`. You can inspect the matching [patient prompt](examples/check_in_general/syn_0001/patient.txt), [therapist prompt](examples/check_in_general/syn_0001/therapist.txt) and [manifest](examples/check_in_general/manifest.json) in the bundled example. Set `--n 10` and choose fresh output paths to generate ten pairs. Omitting `--with-persona` keeps the nine free-text slots empty and still produces both prompts.

To use the **same patients in another scenario**, render the saved batch again. This command also accepts an individual profile JSON or a directory of individual profiles. Directory input reads top-level JSON files only.

```bash
python render_prompts.py --input output/example_profiles.json --scenario smart_goal_s5 --out-dir output/smart_goal
```

| Scenario | Activity | Maximum dialogue rounds in the manifest |
| --- | --- | ---: |
| `check_in_general` (default) | One-to-one check-in about everyday functioning at home | 10 |
| `smart_goal_s5` | Plan a personal SMART goal for the coming week | 12 |

## How the dictionary becomes a prompt

The [clinical/SP dictionary](prompt_assets/clinical_sp_dictionary.json) maps a **field path and raw value** to an English phrase. For example, `6_communication.word_finding_or_repair = occasional` gives “Occasionally pauses for a word or rephrases a point, mostly in longer explanations.” The [profile layout](prompt_assets/profile_layout.json) places this phrase in the patient's communication section. The therapist can discover it in conversation.

| Profile section | Patient | Therapist |
| --- | --- | --- |
| 3.1–3.3 · Basic information, stroke course and cognitive assessment | Included | Included |
| 3.4–3.7 · Daily life, associated difficulties, the patient's own view and communication | Included | Withheld |

The [dictionary coverage check](render_prompts.py) verifies all **106 phrases across 32 categorical fields**. Each entry contains the English phrase for one field and value.

The [score templates](engine/prompt_scales.py) distinguish NIHSS at stroke onset, current mRS and MoCA at screening. Empty narrative slots and fields used only to control sampling are omitted. With `--with-persona`, the nine narrative slots enter their assigned sections. Additional persona details such as daily routines are available in the case JSON. The [patient template](prompt_assets/patient_template.txt), [therapist template](prompt_assets/therapist_template.txt) and [scenario files](prompt_assets/scenarios/) supply the role instructions and activity. An unknown value for a dictionary field raises an error naming the field and value.

## Consistency checks and reproducibility

Gate 1 applies 15 groups of rules to each generated profile. The [project overview](../README.md#profile-consistency-update-2026-12-25) describes the changes to daily activities, language, attention and physical assistance. These are modelling assumptions for synthetic cases. In particular, mRS 0 is excluded, and major VCI requires mRS ≥ 3 under the combined rules.

The evidence bank and generator still report `v2.0.1`. Pin the **Git commit** as well as the seed, population mode, quota or query and settings when reproducing a run. Changing the sampling rules can change the profiles drawn with an old seed. Given a saved batch, the same scenario and the same assets, the offline role renderer produces identical prompt files.

Use `--role-prompts-dir` for role prompts. The older `--emit-prompts-dir` writes instructions for constructing a persona.

The case JSON contains an ID, its sampling stratum, seven clinical blocks and optional personal narrative details. Batch files also record sampling settings, including the seed. Each prompt export includes a `manifest.json` with the case and scenario IDs, activity category, mode, maximum rounds and the SHA-256 hashes of both role texts. These hashes cover the UTF-8 file bytes with LF line endings. Identical exports may be rerun in place. Use a separate directory for a different batch or scenario because case IDs restart in each batch.

```bash
python render_prompts.py --check-dictionary
python -m unittest discover -s tests -v
```

The tests run on synthetic fixtures. The optional comparison with archived source files runs when that archive is available. Generating prompts does not require the archive. These prompts are research materials for simulated conversations. They have not been validated for clinical decision-making.

## 中文生成器说明

生成器和证据库的版本号均为 `v2.0.1`。2026-12-25 的修订调整了抽样和一致性检查。复现实验时请同时记录 Git 提交号、种子、人群模式和配额或查询条件，保存原始 JSON。相同种子在不同提交中可能生成不同档案。

- **Stage 1** 由 `synthetic.py` 读取 `evidence_bank.yaml`，按[五层结构](docs/PSCI_two_stage_pipeline_diagram_v2_20261205.svg)生成七个板块的数值和分类字段，保留空白叙事字段。所有抽样模式都会执行 Gate 1。Gate 2 仅在指定比对文件时运行。
- **Stage 2** 由 `instantiate_persona.py` 读取 `persona_exemplars.yaml`，可填充个人经历和日常习惯，执行 `P2.1` 至 `P2.7` 检查。生成完整译文与第 3.8 节时，使用[仓库根目录的离线示例](../README.md#worked-example)。

这些规则用于合成档案的内部一致性检查，尚需临床专家审阅。

## 边界

- 模块内只存文献数值、TYB 汇总值（组均值、标准差、百分比，人数不足 5 的格子不用）和专家先验，不存真实参与者的编号、逐人记录或原话。
- 尚无直接分层实证值的参数一律标为 `Tier 4 (expert_prior, expert_review_required: true)`。`evidence_bank.yaml` 载入时会自检：Tier 4 缺少该标记、专家先验冒充 Tier 1–3、Tier 1–2 来源缺 DOI/URL/PMID，都会直接报错。
- 不修改 `patient_simulator/` 下任何文件；`--export-simulator-dir` 指向 `patient_simulator/` 内部时拒绝执行。
- `--check-against` 只在命令行显式给出路径时运行，只读打开工作簿，只输出聚合计数，输出 JSON 也不记录该路径。
- 模型中没有淡漠（Apathy）：板块 5 只有抑郁、焦虑、疲劳、睡眠障碍四项，板块 6 也不含淡漠。

## 目录

```
synthetic_profile_generator/
├── synthetic.py                    # Stage 1 CLI 主入口：natural / quota / query，另有 --diagnostics、--write-ledger、可选 --with-persona
├── instantiate_persona.py          # Stage 2 CLI 主入口：将 Stage 1 骨架实例化为含个人习惯与锚点事件的完整档案与模拟器草稿
├── evidence_bank.yaml              # Stage 1 循证参数库（Tier 1-4、来源，不混入微观生活习惯）
├── persona_exemplars.yaml          # Stage 2 行为机制与风格范本库（仅静态个人习惯，严格排除课程进度/Today 状态/负向策略清单）
├── presets/                        # quota_2x3x2_moca_strata.yaml、quota_3x2_backbone.yaml、quota_diverse_10.yaml
├── engine/
│   ├── distributions.py            # TruncatedNormal、LogNormalFromIQR、Bernoulli/Categorical、OR logit 偏移、Gaussian Copula
│   ├── dag_sampler.py              # 五层 DAG 正向与条件抽样、证据库读取、配额/查询解析
│   ├── validators.py               # Gate 1 临床硬规则；Gate 2 非同一性排重
│   ├── persona_instantiator.py     # Stage 2 范本检索、确定性模板/LLM 实例化、P2.1-P2.7 一致性校验
│   ├── exporters.py                # 病例 JSON、英文病例卡、simulator 草稿和单独的证据溯源表
│   └── diagnostics.py              # 蒙特卡洛分布核验
├── output/
│   ├── profile/                    # Stage 1 纯循证骨架产出（10 例分层示范及病例卡）
│   └── persona/                    # Stage 2 实例化产出（10 例含个人习惯的档案、病例卡、simulator 草稿与 LLM 提示词包）
├── docs/
│   ├── evidence_extraction_ledger.md                  # 由 evidence_bank.yaml 自动生成的参数溯源总表
│   └── PSCI_two_stage_pipeline_diagram_v2_20261205.svg # 两阶段解耦架构 PPT 可编辑逻辑图（v2）
└── tests/                          # test_synthetic.py、test_v2_evidence.py、test_diagnostics_v2.py、test_profile_output.py、test_persona_stage2.py
```

依赖：Python 3.10+、PyYAML。`openpyxl` 只在 `--check-against` 时延迟导入。

## 用法

在本目录下运行：

```bash
# 自然抽样
python synthetic.py --mode natural --n 20 --seed 1 --out out/natural.json

# 3×2 配额（每格精确 n 份），同时导出审阅卡与 simulator 草稿
python synthetic.py --mode quota --quota-file presets/quota_3x2_backbone.yaml \
    --out out/quota.json --out-md out/quota_review.md --export-simulator-dir out/simulator_drafts

# 条件查询：锁定任意字段，其余按条件分布补全
python synthetic.py --mode query --n 5 --where stroke.phase=chronic stroke.severity=moderate \
    cognition.overall=major_vci cognition.domains.executive=severe --out out/query.json

# 本机排重（只读，只打印计数）
python synthetic.py --mode quota --quota-file presets/quota_3x2_backbone.yaml --out out/q.json \
    --check-against "../Output/participants_profile/participants_profile.xlsx"

# 5,000 次蒙特卡洛核验、重建溯源表、跑测试
python synthetic.py --diagnostics 5000 --seed 20261205 --report out/monte_carlo.md
python synthetic.py --write-ledger docs/evidence_extraction_ledger.md
python -m unittest discover -s tests -v

# Stage 2：为 Stage 1 批次填充个人习惯、在用办法与锚点事件，并导出模拟器草稿与 LLM 提示词包
python instantiate_persona.py --in output/profile/batches/quota_seed2026120510.json \
    --out-dir output/persona --out-md output/persona/review_cards_persona_quota_seed2026120510.md \
    --export-simulator-dir output/persona/simulator_drafts --emit-prompts-dir output/persona/llm_prompts

# 或一步执行 Stage 1 + Stage 2（默认关闭 --with-persona 以保持 Stage 1 纯净）
python synthetic.py --mode quota --quota-file presets/quota_diverse_10.yaml --with-persona \
    --out out/combo.json --out-md out/combo.md --export-simulator-dir out/combo_sim
```

其他参数：`--population-mode clinical_spectrum|rehab_eligible`（默认 rehab_eligible），`--w-tyb 0..1`（rehab_eligible 的 TYB 权重，默认 0.5），`--evidence-bank` 换用另一份证据库。

### 条件写法

`--where` 和配额文件的 `where` 用同一套字段名。板块前缀可写全名（`3_cognition`）或简写：`basic`、`stroke`、`cognition`、`daily`、`emotion`、`communication`、`self`。常用别名：`stroke.severity`（NIHSS 分级）、`stroke.mrs`、`stroke.hemisphere`、`stroke.strategic`（关键部位）、`cognition.overall`（可写 `mild`/`major`）、`cognition.pathway`（重度 VCI 的路径，列表中含该值即匹配）、`cognition.moca`、`cognition.executive`（等同 `cognition.domains.executive`）。

- 单值或多值：`stroke.hemisphere=left_hemisphere|right_hemisphere`
- 数值范围：`basic.age>=60 basic.age<=70`、`cognition.moca<=20`
- 拼错的字段或取值、`stroke.phase=acute`、超出人群资格的锁定（如 rehab_eligible 下 `cognition.verbal_language=severe`）会立即报错。

配额文件格式见 `presets/quota_2x3x2_moca_strata.yaml`，每个格子写 `id`、`n` 和 `where`，也可在文件顶部给 `population_mode`、`seed`、`w_tyb`。

### 12 格配额（2026-12-18 起）

`presets/quota_2x3x2_moca_strata.yaml` 是卒中组（2）× MoCA 层（3）× 分期（2）共 12 格、每格 10 例的配额，也是 `profile_translator/tools/generate_profiles.py` 的默认分层。

- 卒中组：`mild_stroke` 为发病时 NIHSS 0–4；`modsev_stroke` 为 NIHSS ≥ 5，每格固定 7 例 NIHSS 5–15 加 3 例 NIHSS ≥ 16（同一个 `id` 写两行）。
- MoCA 层：`moca22_25` 和 `moca18_21` 属于 mild_vci，用单侧锁 `cognition.moca: '>=22'` / `'<=21'` 分开；`moca12_17` 属于 major_vci，预设显式锁定 `cognition.moca` ≥ 12，因此 `clinical_spectrum` 模式也保留 12 分下限。各层按筛查分数划分，仅用于抽样。
- 档案里写明的总体认知水平 `3_cognition.impairment_level` 与三层对应：22–25 为 mild，18–21 为 moderate，12–17（`major_vci`）为 major。这是本研究自己的定义，不是 MoCA 发布方的分级，也不是 VICCCS-2 的诊断分级；moderate 仍沿用 `mild_vci` 的日常功能规则。可用 `--where cognition.level=moderate` 锁定。
- 切点的临床依据（含 DOI）写在该文件开头的注释里。原来的 3×2 设计仍可用 `presets/quota_3x2_backbone.yaml`。

```bash
python synthetic.py --mode quota --quota-file presets/quota_2x3x2_moca_strata.yaml --out out/quota_moca_strata.json
```

## 五层架构

| 层 | 内容 | 实现 |
|---|---|---|
| Layer 1 | 证据库与统计原语；配额/查询规格 | `evidence_bank.yaml`、`distributions.py`、`synthetic.py` |
| Layer 2 | 主干：1 基本信息与认知储备 → 2 卒中严重度与病程（Axis A）→ 3 认知（Axis B，VICCCS） | `dag_sampler.py` `_block1-3` |
| 交叉路由 | 主干 1→4、2→5、3→6；上横线 2(mRS, 病程)+3(认知状态)→4；下交叉线 2(病灶)→6(失语)、3(认知负担)→5(情绪)；5(疲劳)→6(谈话耐力) | `_block4-6` 的父节点 |
| Layer 3 | 4 日常功能、5 情绪与伴随症状（四维 Gaussian Copula）、6 交流 | `_block4-6` |
| Layer 4 | 7 自我认知：由 4+5+6 及 3(执行、整体 VCI)、2(右半球) 汇总 | `_block7` |
| Layer 5 | Gate 1 临床一致性（局部重抽）→ Gate 2 非同一性（整份重抽）→ 输出 | `validators.py`、`generate()` |

要点：

- **统计原语**：均值±标准差用截断正态（逆 CDF 精确抽样，不用均匀分布）；中位数(Q1, Q3) 用对数正态，`mu = ln(median)`、`sigma = (ln q3 − ln q1)/(2×0.67449)`；只有总体率和 OR 时用 `logit(p) = logit(p0) + Σ ln(OR_k)·x_k`。
- **边际保持**：文献患病率是人群平均值，而 OR 项并未以该人群为中心。对 Major VCI 和四项情绪症状，抽样器启动时用固定内部种子做 3,000 次正向抽样，二分求一个截距修正 δ，使人群平均概率等于文献基线。校准信息属于内部抽样记录。
- **条件抽样**：配额和查询都是精确的拒绝抽样。被锁定且有父节点的分类变量，以 P(锁定值 | 父节点) 的概率接受，否则从 Layer 2 重新抽，因此未锁定的 [1] 和 [2] 子字段服从锁定条件下的后验（测试 `test_locked_backbone_conditions_upstream` 验证：锁定 Major VCI 后复发比例和年龄均上升）。被锁定的根节点直接从截断分布抽。
- **卒中严重度与认知严重度的关联**（1.2.0）：重度 VCI 对卒中严重度的 OR 为中度 2.4（Tier 4）、重度 5.9（Tier 2，由 OXVASC 1 年痴呆 34.4% vs 8.2% 换算，Pendlebury 2019；切点与本规格不同，属近似）。新增 `strategic_location`（左额颞、左丘脑、右顶叶，Weaver 2021；只用于缺血性卒中，因为 Weaver 2021 合并的是缺血性卒中队列；各病灶类型下的出现率与 OR 3.0 为 Tier 4）。轻度卒中（NIHSS 0–4）后出现重度 VCI 必须至少有一条路径：复发、皮质下小血管病、关键部位梗死、认知储备低（年龄 ≥ 75 或教育 ≤ 6 年，阈值 Tier 4）；四条都没有时 P(重度 VCI) = 0，截距校准时这些抽样计 0。最终接受样本中的比例还会受到人群资格与 Gate 1 的影响。每份档案的 `3_cognition.major_vci_pathway` 列出重度 VCI 的全部路径（轻度 VCI 为 `not_applicable`）。重度卒中 × 轻度 VCI 不设硬条件（OXVASC 中约三分之二的重度卒中 1 年内未发展为痴呆）。

### Gate 1 如何处理冲突

[抽样器](engine/dag_sampler.py)先限制候选值，再由[校验器](engine/validators.py)检查完整档案。发现冲突时，程序按规则重抽相关模块及下游字段，或直接重抽整份档案。局部重抽上限为 50 次。

| 规则 | 合成档案的约束 |
|---|---|
| G1.1–G1.6 | 检查病灶与体征、VCI 与日常功能、MoCA 与认知域、交流表现及返岗条件，并排除急性期。 |
| G1.7 | 按人群模式检查资格。`rehab_eligible` 要求 MoCA ≥ 12、mRS ≤ 4，失语和语言域受损至多为中度。具体语言、年龄等条件见 `evidence_bank.yaml` 的 `population_modes`。 |
| G1.8 | 检查发病年龄、主要照护者、独居与协助需求。 |
| **G1.9** | 检查卒中表型、mRS、体征及购物能力。mRS ≤ 2 时，理财、用药、预约和购物四项认知性工具性日常生活活动（IADL）均不能由他人代办。`needs_reminders` 与 `done_by_others` 分开编码。 |
| G1.10–G1.11 | `over_worried` 要有抑郁或焦虑表现。轻型卒中与重度 VCI 并存时须满足至少一条模型路径。 |
| **G1.12** | 记忆、执行或注意任一域重度受损时，四项 IADL 均不能标为独立。记忆中度受损时，预约和用药不能标为独立。视空间重度受损时，购物须由他人代办。轻度 VCI 的理财和用药不能由他人代办。 |
| **G1.13** | 语言域中度及以上受损时，模型要求左半球病灶、至少轻度失语、需要放慢或重复，以及至少偶尔出现找词困难或表达修正。 |
| **G1.14** | 注意重度受损时，排除 `full_session` 的谈话耐力和 `stable` 的话题维持。 |
| **G1.15** | 本模型排除 mRS 0。首发轻型卒中档案不能同时设为 `moderate_assist` 或 `dependent_physical`。 |

**对查询的影响**

G1.2 要求重度 VCI 档案至少有理财或用药一项由他人代办。结合 G1.9 后，`major_vci` 只能与 mRS ≥ 3 同时出现。这一关系由生成规则决定，不能据此推断真实患者中的关联。程序会提前拒绝 `stroke.mrs=0` 以及 `cognition.overall=major` 与 `"stroke.mrs<=2"` 这类明确冲突的条件。多值条件仍可保留相容选项。

**MoCA 抽样**

程序先根据五个认知域、教育年限和有界噪声计算分数。初次抽样结果落在对应 VCI 分数带之外时，程序一起重抽认知域组合与噪声，减少分数在 17 和 25 的堆积。`mild_vci` 的分数带为 18–25，`major_vci` 为 8–17。`rehab_eligible` 的 12 分下限在 G1.7 单独执行，低于下限时重抽整份档案。`clinical_spectrum` 自然抽样允许 8–11 分，12 格配额则另有分层下限。

**诊断方法**

`--diagnostics 5000` 默认对两种人群模式各检查 5,000 份档案。mRS 的抽样前参考分布按 G1.15 排除 0 分，并在可用范围内重新归一化。请分别查看抽样过程中触发重抽的次数与最终保留档案中的违规数。

### Gate 2

`visit == 1` 且 `role == SS` 的真实行，若性别相同、年龄差 ≤ 1 岁，且教育年限或 MoCA 相同，判为 Too Close，整份丢弃并在同一配额格重抽。

## 输出

- 批次 JSON 在 `run` 中保留种子、模式、人群和配额等设置，在 `profiles` 中保存病例。每份病例含 ID、分层、七个临床板块，以及可选的个人习惯和叙事内容。
- `--out-md` 导出英文病例卡，按板块列出字段和值。启用个人叙事时，病例卡也包含已填充的叙事。
- `--export-simulator-dir`：与 `patient_simulator/construct_ins/cases/*.json` 结构一致的草稿（`patient_information()` 可直接读取，测试中已验证）；`scenario` 留空，`patient_role_notes` 为结构化草稿，需人工审阅后再手动放入 `cases/`。

## 证据等级

Tier 1 系统综述/荟萃分析/多队列合并值；Tier 2 指南、统计报告、单队列、法规，或由 Tier 1–2 数值算术推导（写明推导，仍需专家审阅）；Tier 3 TYB 本地汇总；Tier 4 专家先验。逐条清单见 `docs/evidence_extraction_ledger.md`。

## 已知局限

- 各参数的证据等级以 `evidence_bank.yaml` 中的具体条目为准。mRS 抽样结合基础概率表和适用人群的分层资料，随后按人群资格、生活支持和 G1.15 限制候选分数。原资料中的比例不能直接解释为最终合成样本的比例。
- OXVASC 的痴呆率来自全体卒中队列，而本生成器只抽 PSCI 患者，两者的抽样条件不同。`clinical_spectrum` 下的模拟比例应以当前提交及对应诊断结果为准。
- Major VCI 的基线 0.208 由 AHA/ASA 2023 的两个比例推算；复发的 OR 4.5 由 Pendlebury 2009 报告的比例推算，原文没有报告这个 OR。
- 返岗率来自 Edwards 2018 的青年卒中综述，只用于法定退休年龄（新加坡 2026-07-01 起为 64 岁，再雇佣年龄 69 岁）以下的人。
- 合成样本只含 PSCI 患者（至少一域受损），所以各认知域受损比例高于 STROKOG 的全体卒中值；失语总比例低于 Flowers 2016 的急性期/康复期值，因为只有左半球且语言域受损者才会出现失语。
- Hackett 2014、Knapp 2020、Cumming 2016、Hasan 2021、Edwards 2018、Pendlebury 2009、Pendlebury 2019、Weaver 2021、Flowers 2016、Venketasubramanian 2024 的数值于 2026-12-05 经 PubMed 摘要核对；正式发表前应读全文。
