# Diligram OCR API

统一的多国身份证识别与日语文档解析后端仓库，自包含对外协议层（OpenAI / Anthropic 兼容）、预处理与版面拼接流水线，以及底层 vLLM 推理加速补丁与 DSpark 草稿模型实现。

> 模型权重与 `.env` 配置保留在本地磁盘，不纳入本仓库管理。
> 完整接口规范见 [docs/API_v1.md](docs/API_v1.md)。

## 仓库结构

```text
diligram-ocr-api/
├── app.py                                # FastAPI 统一入口（/chat/completions, /v1/messages, /v1/models, /healthz）
├── config.py                             # 环境变量配置与模型路由
├── schemas.py                            # 请求校验、page_range 解析、OpenAI/Claude 响应与 SSE 封装
├── docs/
│   └── API_v1.md                         # 对外接口文档 v1
├── inference/                            # 底层推理与加速层
│   ├── bootstrap/sitecustomize.py        # vLLM 启动前钩子（启用 GDN 静态图捕获）
│   ├── vllm_patches/gdn_static_capture/  # vLLM GDN 静态图捕获补丁（非侵入式 overlay）
│   ├── specdec/dspark/                   # DSpark 小词表草稿模型实现与训练/词表构建脚本
│   └── start_vllm.sh                     # 统一启动脚本（支持 standard / fast 挡位与 DSpark 投机解码）
├── pipelines/
│   ├── base.py                           # 底层 vLLM 同步/流式客户端
│   ├── id_card/                          # 身份证完整逻辑（whole_card 几何校正 + common 提示词 + runner）
│   └── ja_doc/                           # 日语文档完整逻辑（内置 minicpmvocr SDK + PDF 裁剪 + 按页流式）
├── scripts/
│   └── start_api.sh                      # 统一 API 服务启动脚本
└── tests/
    └── test_api.py                       # 协议与边界条件单元测试
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

真实推理模式下，日语文档版面检测与 PDF 渲染还需安装 `PyYAML`、`PyMuPDF`、`paddlex`、`opencv-contrib-python`、`shapely`、`beautifulsoup4`。

### 2. Mock 模式（无需 GPU，直接供前端/Agent 联调）

```bash
DILIGRAM_MOCK_MODE=1 DILIGRAM_API_KEYS=sk-test uvicorn app:app --host 0.0.0.0 --port 8080
```

### 3. 真实 GPU 模式

1. 复制 `.env.example` 为 `.env`，填入本地模型权重路径与 API Key：
   ```bash
   cp .env.example .env
   ```
2. 启动底层 vLLM 推理服务（支持 `standard` 普通模式与 `fast` GDN+DSpark 加速模式）：
   ```bash
   bash inference/start_vllm.sh id_card standard 0 8001
   bash inference/start_vllm.sh id_card fast     0 8011
   bash inference/start_vllm.sh ja_doc  standard 1 8002
   ```
3. 启动统一 API 服务：
   ```bash
   bash scripts/start_api.sh
   ```

## 运行单元测试

```bash
pytest -q
```

## 开源许可说明

- `pipelines/ja_doc/minicpmvocr` 来自 [OpenBMB/MiniCPM-OCR](https://github.com/OpenBMB/MiniCPM-OCR)（Apache-2.0 License，详见 `pipelines/ja_doc/MINICPM_OCR_LICENSE`）。
