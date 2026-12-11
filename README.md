# Airshow Optical RAW Pipeline (`v10`)

**100% 确定性 16-bit 多卡光学航展修图全流程（零 AI 生成） · 融合 GPU 核 10× 极速优化 · NVIDIA CUDA / AMD ROCm / Intel Arc·Xe OpenCL / CPU 全平台支持 · 超轻量化 Docker 离线打包 · 1px 细腻黑白颗粒 · 三层光学去色散 · 原画无损 14-bit DNG + Q100 sRGB-ICC · 动态相机参数库 + AI 自动上网补全 · 黑底白字极简离线控制台**

---

## 核心特性

1. **100% 确定性 16-bit 光学管线 + 10× 融合核加速（`v10`，零 AI 生成）**
   - **单次读盘零拷贝管线**：RAW 原片仅读盘并 `raw.unpack()` 一次 -> 14-bit Bayer 阵列直接送入 GPU 5×5 Malvar-He-Cutler 方向去马赛克（~8ms，取代 2,888ms CPU LibRaw AHD）-> 同一份内存中的 Bayer 数据直接无损写出 14-bit 原始 `.dng`（消除第二次读盘与解包）；
   - **全阶段融合 Mega-Kernels（`cuda_fused_ops.py`）**：将 220+ 零碎 GPU 内核与 >75 GB/张 的显存往返流量融合为 7 个高吞吐融合核，同时移除全部 cuBLAS / cuRAND / SciPy 依赖！
   - **1px 细腻黑白胶片颗粒（零斑块/零涂抹）**：无噪声污染的平滑结构门控 + 单次轻 NLM + 4–14px 斑块抚平 + 1px 纯黑白高频细节还原 + 11px 鲜艳漆面保护环（100% 保住螺丝红防松漆、八一红星、彩烟与航行灯）。
2. **三层确定性光学去色散根治（`CA-Fix`）**
   - Layer 1：修正 Sony `0x7035` 蓝通道倍率符号（`1 + cab_lut`）；
   - Layer 2：单次 16-bit 融合 2-迭代验证高斯牛顿亚像素 Auto-CA（零二次插值模糊）；
   - Layer 3：CIE Lab 强阶跃边缘去紫/绿边。
3. **全厂商 GPU 加速 + 动态 ~95% 显存自适应（不固化具体 GB）**
   - **NVIDIA CUDA**（`Dockerfile` + `docker-compose.yml`）：`cupy-cuda12x` 10× 融合核，动态读取 `memGetInfo()` 吃满任意 6 GB–80 GB+ 显存且不溢出；
   - **AMD ROCm**（`Dockerfile.rocm` + `docker-compose.rocm.yml`）：`cupy-rocm-6-0` 通过 HIPRTC 原生编译同一套 10× 融合核；
   - **Intel Arc / Iris Xe / UHD OpenCL & 多核 CPU**（`Dockerfile.intel` + `docker-compose.intel.yml`）：自动启用 OpenCV OpenCL T-API（`cv2.UMat`）加速，无独显时无缝降级多核 SIMD CPU。
4. **大幅瘦身 Docker 镜像体积（-80% ~ -93%）**
   - NVIDIA CUDA 镜像弃用 3.2 GB `nvidia/cuda` 底座，改用 `python:3.12-slim-bookworm` + 精简 NVRTC/Runtime 轮子（剔除 450MB `cublas`、80MB `curand`、135MB `scipy`、`bm3d`、`tifffile`、`piexif`）-> 整包仅 **~1.1 GB**（`zstd` 离线归档 ~420 MB）；
   - Intel OpenCL / 通用 CPU 镜像仅 **~350 MB**（`zstd` 离线归档 ~135 MB）！
5. **可扩展相机参数库 + 未知相机 AI 自动上网检索校准**
   - 内置 `airshow_pipeline/assets/camera_profiles.json`（预置 Sony A7R6 / A7R5 / A1 / A9III / A7M4、Canon R5 / R3 / R1、Nikon Z8 / Z9 / Z6III、Fujifilm X-H2S/X-T5（自动识别 6×6 X-Trans 传感器）、OM-1、Leica Q3/SL3/M11）；
   - `scan` 阶段自动检测未知相机并输出 `missing_camera_profiles` 与 `[CAMERA_PROFILE_MISSING]` 警报；内置 Skill 与 Prompt 明确指示：**若数据库中无对方相机型号，AI 助手会自动上网检索该相机官方 D65 ColorMatrix2 / 黑白电平 / 镜头参数，并用 `airshow-pipeline camera-add` 写入后再精修！**
6. **双格式强制交付（JPG + 无损 14-bit DNG） + 黑底白字极简离线 Web UI**
   - 默认同步输出 `JPG/`（Q=100 4:4:4 + 官方 3144B `sRGB IEC61966-2.1` ICC + EXIF ColorSpace=1）、`DNG/`（100% 无损 14-bit 原画 Bayer `.dng` + `.xmp`）、`BA/`（对比卡）、`艺术指导台账/`。

---

## 快速开始

### 方式一：给任意 AI 助手直接粘贴运行（推荐）
直接复制 [`prompts/COPY_PASTE_PROMPT_CN.md`](prompts/COPY_PASTE_PROMPT_CN.md)（或 [`COPY_PASTE_PROMPT_EN.md`](prompts/COPY_PASTE_PROMPT_EN.md)）粘贴进 Claude / Antigravity / Cursor / Codex / Gemini 对话框，填写你的原片路径即可自动从 GitHub 拉取仓库、检查相机库并跑完全流程。

### 方式二：多显卡 Docker 一键启动（含黑底白字离线控制台 `http://localhost:8765`）
```bash
git clone https://github.com/UsamiAsteria/airshow-optical-raw-pipeline.git
cd airshow-optical-raw-pipeline

# 1) NVIDIA GPU (CUDA 12.x 超精简 ~1.1GB):
RAW_INPUT_DIR=/path/raw WORK_DIR=/path/work OUTPUT_DIR=/path/out docker compose up --build -d

# 2) AMD GPU (ROCm 6.x):
RAW_INPUT_DIR=/path/raw WORK_DIR=/path/work OUTPUT_DIR=/path/out docker compose -f docker-compose.rocm.yml up --build -d

# 3) Intel Arc / Iris Xe OpenCL 或 通用多核 CPU (~350MB):
RAW_INPUT_DIR=/path/raw WORK_DIR=/path/work OUTPUT_DIR=/path/out docker compose -f docker-compose.intel.yml up --build -d
```

### 方式三：100% 物理断网离线打包与部署
```bash
# 在有网构建机按显卡导出高压缩离线镜像包 (vendor: cuda | rocm | intel):
bash scripts/build_offline_bundle.sh cuda --with-wheelhouse
# Windows PowerShell:
.\scripts\build_offline_bundle.ps1 -Vendor cuda -WithWheelhouse

# 拷贝到断网主机零联网加载启动:
bash scripts/load_and_run_offline.sh dist/airshow-optical-pipeline-v10-cuda-linux-amd64.tar.zst /path/raw /path/work /path/out 8765 cuda
```

### 方式四：无 Docker 本机便携 Python 运行（Windows / Linux）
```bash
# NVIDIA: pip install -r requirements-cuda.txt
# AMD   : pip install -r requirements-rocm.txt
# Intel OpenCL / CPU: pip install -r requirements-core.txt
pip install -e .
airshow-pipeline self-test
airshow-pipeline camera-list
airshow-pipeline ui --host 127.0.0.1 --port 8765 --data-dir D:\Photo_Data
```

---

## 目录结构
```text
Airshow_Pipeline_Docker/
├── Dockerfile / docker-compose.yml            # NVIDIA CUDA 12.x 超精简镜像 (~1.1GB)
├── Dockerfile.rocm / docker-compose.rocm.yml  # AMD ROCm 6.x HIPRTC 融合核镜像
├── Dockerfile.intel / docker-compose.intel.yml# Intel Arc/Xe OpenCL + CPU 超精简镜像 (~350MB)
├── requirements-core.txt / -cuda.txt / -rocm.txt
├── airshow_pipeline/
│   ├── cli.py                  # scan / cull-auto / cull-apply / cull-undo / auto-route / render / audit / ui / camera-list / camera-add / self-test
│   ├── scanner.py              # 多线程 RAW 扫描 + 连拍聚类 + 4x5 拼图 + 未知相机自动探测
│   ├── auto_router.py          # 零 AI 确定性 1/3 筛选 & 中国军号经验原型自动路由
│   ├── culler.py               # 安全移入待删除目录（默认 Dry-Run + 一键撤销，不碰视频）
│   ├── renderer.py             # 单次读盘零拷贝 Bayer->GPU 融合渲染 + 无损 14-bit DNG + BA + 台账
│   ├── qa_auditor.py           # 量化色散 / ICC 3144B / EXIF sRGB / 高光裁剪审计 + 200% 验证图
│   ├── assets/
│   │   ├── sRGB_IEC61966-2.1.icc  # 官方 3144B sRGB ICC（Linux/Windows 比特级一致）
│   │   └── camera_profiles.json   # 可扩展多品牌相机 D65 色彩矩阵与传感器参数库
│   ├── engine/
│   │   ├── cuda_fused_ops.py      # 10x 融合 GPU Mega-Kernels (CUDA & ROCm 通用)
│   │   ├── device_backend.py      # NVIDIA / AMD ROCm / Intel OpenCL / CPU 统一后端
│   │   ├── camera_db.py           # 相机参数库查询、注册与 [CAMERA_PROFILE_MISSING] 告警
│   │   └── ...                    # v10 / v8.4 Solar / 3层去色散 / 单次解包 DNG
│   └── webui/                  # 零 CDN 纯黑底白字极简 FastAPI 控制台 + 200% 色散放大镜
├── skills/                     # 全部 7 份航空摄影与总控编排 Skill
├── prompts/                    # 直接复制到 AI 对话框的中文 / 英文完整 Prompt
├── schemas/                    # recipes.json & cull_decisions.json 规范与示例
└── scripts/                    # 多卡离线镜像打包、断网加载、分享 ZIP 打包、GitHub URL 替换
```
