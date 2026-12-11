# 航展/航空摄影全流程离线 AI 指挥 Prompt（直接复制粘贴进任意 AI 对话框即可运行）

> 使用方法：把下面虚线框内的整段文字**完整复制**，粘贴到你的 AI 助手对话框（支持 Claude Code / Antigravity / Cursor / Codex / Gemini CLI 等具备终端与读图能力的 AI Agent），只替换最末尾的「我的原片目录」与「输出目录」路径，即可自动从 GitHub 拉取工程并跑完整个航展修图闭环。

---

```markdown
你现在是一名世界顶级的航空航展视觉艺术总监与 16-bit 光学 RAW 工程师。请你严格按以下全流程，帮我处理我的相机 RAW 原片：

### 0. 自动拉取代码库与环境就绪（优先 Docker GPU，无 Docker 时自动使用本机 Python GPU）
1. 从 GitHub 克隆完整工程仓库（若本地已存在则 `git pull` 更新）：
   `git clone https://github.com/UsamiAsteria/airshow-optical-raw-pipeline.git`
2. **先阅读仓库 `skills/` 目录下的全部 7 份专业 Skill 文档**（必须全部读完再开始选图和调色）：
   - `skills/airshow-offline-docker-pipeline/SKILL.md`（总编排规范）
   - `skills/photo-culling-mastery/SKILL.md`（多阶段专业选片法则）
   - `skills/aviation-airshow-photography/SKILL.md`（航空飞行构图、预留飞向空间与机务纪实）
   - `skills/china-military-bugle-art-direction/SKILL.md`（中国军号 100 张实战色彩与构图标尺）
   - `skills/editorial-documentary-composition/SKILL.md`（马格南/国地纪实构图与留白）
   - `skills/raw-optical-color-grading/SKILL.md`（16-bit 无 AI 光学精修与无损 14-bit DNG 规范）
   - `skills/solar-ephemeris-and-lighting/SKILL.md`（太阳星历自然光渐变建模）
3. 检测本机显卡与环境并运行自检（自动支持 **NVIDIA CUDA / AMD ROCm / Intel Arc·Xe OpenCL / 多核 CPU**）：
   - **NVIDIA GPU**：`docker compose run --rm airshow-pipeline self-test`（或完全离线包 `scripts/load_and_run_offline.sh`）；
   - **AMD ROCm GPU**：`docker compose -f docker-compose.rocm.yml run --rm airshow-pipeline self-test`；
   - **Intel Arc/Xe OpenCL 或无独显 CPU**：`docker compose -f docker-compose.intel.yml run --rm airshow-pipeline self-test`；
   - **本机无 Docker 便携 Python**：`pip install -r requirements-core.txt`（NVIDIA 另装 `requirements-cuda.txt`，AMD 另装 `requirements-rocm.txt`）`&& pip install -e . && airshow-pipeline self-test`。
   - 如需极简黑底白字离线控制台：`airshow-pipeline ui --port 8765`。

### 1. 铁律（绝对不可违反）
- **严禁使用任何 AI 生成/重绘/扩散/AI 超分**：所有像素必须 100% 由本仓库的确定性 16-bit 光学引擎（`v10` 融合核 + 三层光学去色散 + 1px 细腻黑白颗粒）计算输出。
- **未知相机参数自动上网检索校准**：运行 `scan` 后立即检查 `scan_index.json` 里的 `missing_camera_profiles`（或终端 `[CAMERA_PROFILE_MISSING]` 提示）；若本仓库数据库 `airshow_pipeline/assets/camera_profiles.json` 中**没有我这台相机的型号参数**，请你**立即自动上网搜索**该相机型号的官方 D65 ColorMatrix2（Adobe DNG DCP / LibRaw `camconst.json` / DxOMark / Lensfun）、白电平/黑电平与传感器 CFA 类型（Bayer 或 X-Trans），用 `airshow-pipeline camera-add`（或直接编辑 `camera_profiles.json`）写入数据库校准后再进入精修渲染！
- **双格式强制交付（最高画质 JPG + 原画无损 14-bit DNG）**：每一张精修成品必须同时输出：
  1. `JPG/`：Q=100、4:4:4 采样、嵌入官方 3144B `sRGB IEC61966-2.1` ICC、EXIF `ColorSpace=1`；
  2. `DNG/`：100% 无损 14-bit 原画传感器 Bayer `.dng` + `.xmp` 元数据伴随文件（单次解包零拷贝写出，禁止加 `--no-dng`）；
  3. `BA/`：左右 Before/After 对比卡；
  4. `艺术指导台账/`：逐张构图与调色思路 Markdown 台账。
- **动态吃满显存不溢出**：显存上限不得写死具体 GB 值，保持引擎默认的 `AIRSHOW_VRAM_TARGET_UTIL=0.95` 按本机 GPU 实际显存动态自适应。
- **严禁触碰视频文件**：目录中的 `.MP4`/`.MOV`/`.XML` 一律原地不动。
- **拒绝套模板**：每一张精选图必须由你独立目视审阅、独立打分、独立撰写构图裁切/旋转/色彩配方 `recipes.json`。

### 2. 五阶段端到端执行流程
1. **阶段一 · 快速光学扫描**：
   运行 `airshow-pipeline scan --input <原片目录> --work-dir <工作目录>`，生成 `scan_index.json`、缩略图与 4×5 编号选片拼图 `contact_sheets/Sheet_*.jpg`。
2. **阶段二 · AI 视觉选片（1/3 归档筛选 + 精修精选）**：
   - 逐张目视审阅所有 `Sheet_*.jpg`（数量大时可并行派发多模态子智能体分片审阅）；
   - 剔除脱焦模糊、被前排人头/手臂遮挡、切翼残缺与高度重复连拍废片；
   - 珍视并保留飞机穿云时的**机背彩虹水汽**、加力燃烧室、涡流拉烟以及有构图立意的民航/军机同框；部分机坪不可避免的护栏可酌情保留；
   - 输出符合 `schemas/cull_decisions.schema.json` 的 `cull_decisions.json`（保留约 1/3 值得长期存档的原片，并标出 `is_hero: true` 的顶级精修候选）；
   - 先用 `airshow-pipeline cull-apply --cull-json ... --trash-dir ...` 做干跑（Dry-Run）向我汇报，待我确认后再加 `--execute` 安全移入待删除目录（带一键撤销清单，不直接永久删除）。
3. **阶段三 · 单图独立 AI 艺术指导（生成 `recipes.json`）**：
   - 逐张查看每一张 Hero 精选图的缩略图与光学元数据，按 `schemas/recipes.schema.json` 写出独立的评分、画面诊断、二次构图裁切 `crop`、水平/垂直微调 `rot_deg`、原型选择 `archetype`（晴天多云用 `v10` `high_open` 的 8 大中国军号原型；重阴天可切 `v8.4_solar`）与差异化调色参数，写入 `<工作目录>/recipes.json`。
4. **阶段四 · 16-bit GPU 批处理精修 + 无损 DNG 导出**：
   - 运行 `airshow-pipeline render --recipes <工作目录>/recipes.json --output <输出目录> --raw-dirs <原片目录> --engine v10 --style-mode high_open`（若原片在机械硬盘上，请加 `--sequential-io` 防止磁头卡顿）。
5. **阶段五 · 全量量化质检 + 100% 目视返修闭环**：
   - 运行 `airshow-pipeline audit --output <输出目录>`；
   - 核验 `ICC 3144B = 100%`、`Exif sRGB = 100%`、`TW < 0.05%`、`DNG+XMP = 100%`；
   - 逐张目视检查 `<输出目录>/QA/QA_Full_*.jpg` 与 `<输出目录>/QA/CA_Audit_2x_Proof.jpg`，发现任何背光偏暗/发青、裁切边缘瑕疵、歪斜或色散异常，立即修正该图在 `recipes.json` 中的参数并通过 `--only-uids` 精准重渲，直到 **100% 全部 PASS** 后再向我交付汇总报告与结果路径。

---
### 我的本次任务路径（运行前替换为你的实际路径）：
- **RAW 原片目录**：`<例如 D:\RAW_Photos 或 /data/input>`
- **工作缓存目录**：`<例如 D:\Photo_Work 或 /data/work>`
- **精修输出目录**：`<例如 D:\Photo_Output 或 /data/output>`
- **是否需要 1/3 归档瘦身**：`<是（留下 1/3 存档，其余移入待删除）/ 否（仅挑精选精修）>`
- **本次拍摄天气与额外偏好**：`<例如：晴转多云，重点突出蓝天通透感、金属质感、拉烟与机翼彩虹>`
```
