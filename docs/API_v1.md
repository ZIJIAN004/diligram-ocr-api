# Diligram OCR API v1（草案）

> 状态：草案。域名和路径前缀待定，文中用 `{OPENAI_BASE}`、`{ANTHROPIC_BASE}` 占位。

## 概览

| 模型名 | 能力 | 支持输入（Base64） | 输出 |
|---|---|---|---|
| `diligram-ocr-id-card-v1` | 多国身份证识别 | 图片（JPEG / PNG / WebP） | 模型原始输出（当前默认 JSON 字符串） |
| `diligram-ocr-ja-doc-v1` | 日语文档解析 | 图片（JPEG / PNG / WebP）、PDF | Markdown（表格为内嵌 HTML） |

| 接口 | 协议格式 | 支持的模型 |
|---|---|---|
| 接口一 `POST {OPENAI_BASE}/chat/completions` | OpenAI Chat Completions 兼容 | 两个模型 |
| 接口二 `POST {ANTHROPIC_BASE}/v1/messages` | Anthropic Messages 兼容 | 两个模型 |

---

## 接口一：文档与证件识别（OpenAI 兼容）

### 1. 说明

上传一张图片或一份 PDF（Base64），通过 `model` 字段选择身份证识别或日语文档解析。请求和响应格式兼容 OpenAI Chat Completions，支持非流式与 SSE 流式返回。

### 2. 请求行

```
POST {OPENAI_BASE}/chat/completions
```

### 3. 请求头

| 请求头 | 必填 | 值 |
|---|---|---|
| `Authorization` | 是 | `Bearer <API_KEY>` |
| `Content-Type` | 是 | `application/json` |

### 4. 请求体字段

**标准字段：**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `model` | string | 是 | 无 | `diligram-ocr-id-card-v1` 或 `diligram-ocr-ja-doc-v1` |
| `messages` | array | 是 | 无 | 1 条 `role: "user"` 消息，`content` 中放 1 张图片或 1 份 PDF（PDF 仅 `diligram-ocr-ja-doc-v1` 支持）；可额外附带 1 个 `{"type": "text", "text": "..."}` 自定义提示词（**仅身份证模型生效**，不传则使用服务端默认提示词） |
| `stream` | boolean | 否 | `false` | 是否使用 SSE 流式返回。传图片时可选 `false` / `true`；**传 PDF 时必填 `true`** |
| `max_tokens` | integer | 否 | `512` | 仅身份证模型使用，最大生成长度 |

**扩展字段**（放在请求体顶层；使用 OpenAI Python SDK 时通过 `extra_body` 传入）：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `speed_tier` | string | 否 | `"standard"` | 速度挡位：`"standard"`（标准）或 `"fast"`（极速） |
| `skip_preprocess` | boolean | 否 | `false` | 是否跳过预处理（**仅图片输入生效**，传 PDF 时设为 `true` 返回 `400`）。身份证模型跳过证件检测/校正；日语文档模型跳过版面检测，直接识别整张输入图 |
| `page_range` | string | 否 | 全部页 | 仅 PDF 输入生效，指定解析页码范围（1 起始），如 `"1-5,8"` |

> 输入限制：单次请求体最大 20 MB，PDF 最多 50 页（超限返回 `413`）。

完整请求体 JSON 格式：

```json
// 图片请求（JPEG / PNG / WebP）
{
  "model": "diligram-ocr-id-card-v1",
  "stream": false,
  "max_tokens": 512,
  "speed_tier": "standard",
  "skip_preprocess": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": { "url": "data:image/jpeg;base64,<BASE64>" }
        },
        {
          "type": "text",
          "text": "可选：自定义提示词，不传则使用服务端默认提示词"
        }
      ]
    }
  ]
}

// PDF 请求（仅 diligram-ocr-ja-doc-v1，必须 stream: true）
{
  "model": "diligram-ocr-ja-doc-v1",
  "stream": true,
  "speed_tier": "fast",
  "page_range": "1-5,8",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "file",
          "file": {
            "filename": "doc.pdf",
            "file_data": "data:application/pdf;base64,<BASE64>"
          }
        }
      ]
    }
  ]
}
```

### 5. 请求示例

**curl**

```bash
# 图片（同步）
IMG=$(base64 -w0 card.jpg)
curl {OPENAI_BASE}/chat/completions \
  -H "Authorization: Bearer $DILIGRAM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "diligram-ocr-id-card-v1",
    "messages": [{"role": "user", "content": [
      {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'"$IMG"'"}}
    ]}]
  }'

# PDF（必须开启 stream: true）
PDF=$(base64 -w0 約款.pdf)
curl -N {OPENAI_BASE}/chat/completions \
  -H "Authorization: Bearer $DILIGRAM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "diligram-ocr-ja-doc-v1",
    "stream": true,
    "messages": [{"role": "user", "content": [
      {"type": "file", "file": {"filename": "約款.pdf", "file_data": "data:application/pdf;base64,'"$PDF"'"}}
    ]}]
  }'
```

**Python**（`pip install openai`）

```python
import base64, os
from openai import OpenAI

client = OpenAI(base_url="{OPENAI_BASE}", api_key=os.environ["DILIGRAM_API_KEY"])

# 1. 图片（同步）
def recognize_image(model, path, mime="image/jpeg"):
    with open(path, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{img}"}}
        ]}],
    )
    return resp.choices[0].message.content

print(recognize_image("diligram-ocr-id-card-v1", "card.jpg"))
print(recognize_image("diligram-ocr-ja-doc-v1", "page.png", "image/png"))

# 2. PDF（流式）
with open("約款.pdf", "rb") as f:
    pdf_b64 = base64.b64encode(f.read()).decode()

stream = client.chat.completions.create(
    model="diligram-ocr-ja-doc-v1",
    stream=True,
    extra_body={"speed_tier": "fast", "page_range": "1-5"},
    messages=[{"role": "user", "content": [
        {"type": "file", "file": {"filename": "約款.pdf", "file_data": f"data:application/pdf;base64,{pdf_b64}"}}
    ]}],
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

**Node.js**（`npm install openai`）

```javascript
import fs from "node:fs";
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "{OPENAI_BASE}", apiKey: process.env.DILIGRAM_API_KEY });

// 1. 图片（同步）
async function recognizeImage(model, path, mime = "image/jpeg") {
  const img = fs.readFileSync(path).toString("base64");
  const resp = await client.chat.completions.create({
    model,
    messages: [{ role: "user", content: [
      { type: "image_url", image_url: { url: `data:${mime};base64,${img}` } },
    ]}],
  });
  return resp.choices[0].message.content;
}

console.log(await recognizeImage("diligram-ocr-id-card-v1", "card.jpg"));

// 2. PDF（流式）
const pdf = fs.readFileSync("約款.pdf").toString("base64");
const stream = await client.chat.completions.create({
  model: "diligram-ocr-ja-doc-v1",
  stream: true,
  messages: [{ role: "user", content: [
    { type: "file", file: { filename: "約款.pdf", file_data: `data:application/pdf;base64,${pdf}` } },
  ]}],
});
for await (const chunk of stream) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
```

### 6. 响应字段

**响应头：** 所有响应（含流式与错误响应）均返回 `X-Request-Id`，用于日志追踪与问题排查。

**非流式（`stream: false`，`Content-Type: application/json`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 请求 ID |
| `object` | string | 固定为 `chat.completion` |
| `created` | integer | Unix 时间戳（秒） |
| `model` | string | 模型名 |
| `choices` | array | 结果数组，本服务固定只有 1 个元素，取 `choices[0]` |
| `choices[0].message.content` | string | 身份证模型：原样返回模型输出字符串（当前默认 JSON 字符串，服务端不做字段校验或补齐，调用方自行后处理）；日语文档模型：整页 Markdown（表格以 HTML 内嵌） |
| `choices[0].finish_reason` | string | `stop` 表示正常结束，`length` 表示被截断 |
| `usage.prompt_tokens` / `completion_tokens` / `total_tokens` | integer | token 用量；日语文档模型为所有识别区域的用量之和 |

**流式（`stream: true`，`Content-Type: text/event-stream`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` / `created` / `model` | string / integer | 同非流式 |
| `object` | string | 固定为 `chat.completion.chunk` |
| `choices[0].delta.content` | string | 增量输出文本。身份证模型逐 token 推送；日语文档模型按页（或区域顺序）推送 Markdown 片段 |
| `choices[0].finish_reason` | string\|null | 进行中为 `null`，最后一个内容块为 `stop` 或 `length` |
| `usage` | object | 结束前最后一条数据块（`choices: []`）默认附带整次请求的 token 用量，结构同非流式 |
| 结束标记 | — | 最后一行发送 `data: [DONE]` |

### 7. 响应示例

**非流式 — 身份证（示例为当前权重输出样例，不作为接口固定 Schema）**

```json
{
  "id": "chatcmpl-8f3a1c",
  "object": "chat.completion",
  "created": 1765440000,
  "model": "diligram-ocr-id-card-v1",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "{\"card_access_number\":null,\"date_of_birth\":\"1998-06-05\",\"date_of_expiry\":\"2034-02-05\",\"date_of_issue\":\"2024-02-06\",\"document_number\":\"IX8260819\",\"document_type\":\"identity_card\",\"gender\":\"M\",\"given_name\":\"Ardit\",\"issuing_authority\":null,\"issuing_country\":\"ALB\",\"nationality\":null,\"personal_identification_number\":\"J64943229C\",\"place_of_birth\":null,\"printed_initials\":null,\"second_surname\":null,\"surname\":\"Qerimi\"}"
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 412, "completion_tokens": 138, "total_tokens": 550}
}
```

**非流式 — 日语文档（单页图片）**

```json
{
  "id": "chatcmpl-2b9e7d",
  "object": "chat.completion",
  "created": 1765440000,
  "model": "diligram-ocr-ja-doc-v1",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "# 碧洋総合自動車保険　普通保険約款\n\n2026年10月1日以降始期契約用\n\n第1条（用語の定義）\n\nこの約款において、次の用語の意味は、それぞれ次の定義によります。\n\n<table><tr><td>用語</td><td>意義</td></tr><tr><td>保険契約者</td><td>この保険契約を締結し、保険料を払い込む義務を負う団体をいいます。</td></tr></table>"
    },
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 9820, "completion_tokens": 1430, "total_tokens": 11250}
}
```

**流式 — 日语文档（PDF，按页推送）**

```text
data: {"id":"chatcmpl-9a1c3e","object":"chat.completion.chunk","created":1765440000,"model":"diligram-ocr-ja-doc-v1","choices":[{"index":0,"delta":{"role":"assistant","content":"# 碧洋総合自動車保険　普通保険約款\n\n2026年10月1日以降始期契約用\n\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-9a1c3e","object":"chat.completion.chunk","created":1765440000,"model":"diligram-ocr-ja-doc-v1","choices":[{"index":0,"delta":{"content":"第1条（用語の定義）\n\n<table><tr><td>用語</td><td>意義</td></tr></table>\n\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-9a1c3e","object":"chat.completion.chunk","created":1765440000,"model":"diligram-ocr-ja-doc-v1","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-9a1c3e","object":"chat.completion.chunk","created":1765440000,"model":"diligram-ocr-ja-doc-v1","choices":[],"usage":{"prompt_tokens":9820,"completion_tokens":1430,"total_tokens":11250}}

data: [DONE]
```

### 8. 错误码

```json
{"error": {"type": "invalid_request_error", "code": "invalid_request", "message": "..."}}
```

| HTTP 状态码 | code | 触发场景 |
|---|---|---|
| 400 | `invalid_request` | 请求格式错误，如缺少文件、不支持的 MIME 类型、传 PDF 时未设置 `stream: true`、传 PDF 时设置 `skip_preprocess: true`，或 `speed_tier` / `page_range` 取值非法 |
| 401 | `invalid_api_key` | 缺少 key 或 key 无效 |
| 404 | `model_not_found` | 模型名不存在，或该模型不支持当前文件类型（如身份证模型不支持 PDF） |
| 413 | `payload_too_large` | 请求体超过 20 MB，或 PDF 超过 50 页 |
| 429 | `rate_limited` | 超过限流 |
| 500 | `internal_error` | 服务端内部错误 |

**流式中途报错：** SSE 连接建立（HTTP 200）后若解析中途失败，服务端推送一条错误事件后立即关闭连接：

```text
data: {"error": {"type": "server_error", "code": "internal_error", "message": "..."}}
```

---

## 接口二：文档与证件识别（Claude 兼容）

### 1. 说明

功能与接口一相同，请求和响应格式兼容 Anthropic Messages API，支持非流式与 SSE 流式返回。

### 2. 请求行

```
POST {ANTHROPIC_BASE}/v1/messages
```

### 3. 请求头

| 请求头 | 必填 | 值 |
|---|---|---|
| `x-api-key` | 是 | `<API_KEY>` |
| `anthropic-version` | 是 | `2023-06-01` |
| `Content-Type` | 是 | `application/json` |

### 4. 请求体字段

**标准字段：**

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `model` | string | 是 | 无 | `diligram-ocr-id-card-v1` 或 `diligram-ocr-ja-doc-v1` |
| `max_tokens` | integer | 是 | 无 | Anthropic 协议要求必填。身份证模型建议 `512`；日语文档模型不使用此值，填任意正整数即可 |
| `messages` | array | 是 | 无 | 1 条 `role: "user"` 消息，`content` 中放 1 张图片或 1 份 PDF；可额外附带 1 个 `{"type": "text", "text": "..."}` 自定义提示词（**仅身份证模型生效**，不传则使用服务端默认提示词） |
| `stream` | boolean | 否 | `false` | 是否使用 SSE 流式返回。传图片时可选 `false` / `true`；**传 PDF 时必填 `true`** |

**扩展字段**（放在请求体顶层；使用 Anthropic Python SDK 时通过 `extra_body` 传入）：

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|---|---|---|---|---|
| `speed_tier` | string | 否 | `"standard"` | 速度挡位：`"standard"`（标准）或 `"fast"`（极速） |
| `skip_preprocess` | boolean | 否 | `false` | 是否跳过预处理（**仅图片输入生效**，传 PDF 时设为 `true` 返回 `400`）。身份证模型跳过证件检测/校正；日语文档模型跳过版面检测，直接识别整张输入图 |
| `page_range` | string | 否 | 全部页 | 仅 PDF 输入生效，指定解析页码范围（1 起始），如 `"1-5,8"` |

> 输入限制：单次请求体最大 20 MB，PDF 最多 50 页（超限返回 `413`）。

完整请求体 JSON 格式：

```json
// 图片请求（JPEG / PNG / WebP）
{
  "model": "diligram-ocr-id-card-v1",
  "max_tokens": 512,
  "stream": false,
  "speed_tier": "standard",
  "skip_preprocess": false,
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image",
          "source": {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": "<BASE64>"
          }
        },
        {
          "type": "text",
          "text": "可选：自定义提示词，不传则使用服务端默认提示词"
        }
      ]
    }
  ]
}

// PDF 请求（仅 diligram-ocr-ja-doc-v1，必须 stream: true）
{
  "model": "diligram-ocr-ja-doc-v1",
  "max_tokens": 4096,
  "stream": true,
  "speed_tier": "fast",
  "page_range": "1-5,8",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "document",
          "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "<BASE64>"
          }
        }
      ]
    }
  ]
}
```

### 5. 请求示例

**curl**

```bash
# 图片（同步）
IMG=$(base64 -w0 card.jpg)
curl {ANTHROPIC_BASE}/v1/messages \
  -H "x-api-key: $DILIGRAM_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "diligram-ocr-id-card-v1",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": [
      {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "'"$IMG"'"}}
    ]}]
  }'

# PDF（必须开启 stream: true）
PDF=$(base64 -w0 約款.pdf)
curl -N {ANTHROPIC_BASE}/v1/messages \
  -H "x-api-key: $DILIGRAM_API_KEY" \
  -H "anthropic-version: 2023-06-01" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "diligram-ocr-ja-doc-v1",
    "max_tokens": 4096,
    "stream": true,
    "messages": [{"role": "user", "content": [
      {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "'"$PDF"'"}}
    ]}]
  }'
```

**Python**（`pip install anthropic`）

```python
import base64, os
from anthropic import Anthropic

client = Anthropic(base_url="{ANTHROPIC_BASE}", api_key=os.environ["DILIGRAM_API_KEY"])

# 1. 图片（同步）
def recognize_image(model, path, mime="image/jpeg"):
    with open(path, "rb") as f:
        img = base64.b64encode(f.read()).decode()
    resp = client.messages.create(
        model=model,
        max_tokens=512,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": mime, "data": img}}
        ]}],
    )
    return resp.content[0].text

print(recognize_image("diligram-ocr-id-card-v1", "card.jpg"))

# 2. PDF（流式）
with open("約款.pdf", "rb") as f:
    pdf_b64 = base64.b64encode(f.read()).decode()

with client.messages.stream(
    model="diligram-ocr-ja-doc-v1",
    max_tokens=4096,
    extra_body={"speed_tier": "fast", "page_range": "1-5"},
    messages=[{"role": "user", "content": [
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_b64}}
    ]}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

**Node.js**（`npm install @anthropic-ai/sdk`）

```javascript
import fs from "node:fs";
import Anthropic from "@anthropic-ai/sdk";

const client = new Anthropic({ baseURL: "{ANTHROPIC_BASE}", apiKey: process.env.DILIGRAM_API_KEY });

// 1. 图片（同步）
async function recognizeImage(model, path, mime = "image/jpeg") {
  const img = fs.readFileSync(path).toString("base64");
  const resp = await client.messages.create({
    model,
    max_tokens: 512,
    messages: [{ role: "user", content: [
      { type: "image", source: { type: "base64", media_type: mime, data: img } },
    ]}],
  });
  return resp.content[0].text;
}

console.log(await recognizeImage("diligram-ocr-id-card-v1", "card.jpg"));

// 2. PDF（流式）
const pdf = fs.readFileSync("約款.pdf").toString("base64");
const stream = client.messages.stream({
  model: "diligram-ocr-ja-doc-v1",
  max_tokens: 4096,
  messages: [{ role: "user", content: [
    { type: "document", source: { type: "base64", media_type: "application/pdf", data: pdf } },
  ]}],
});
stream.on("text", (text) => process.stdout.write(text));
await stream.finalMessage();
```

### 6. 响应字段

**响应头：** 所有响应（含流式与错误响应）均返回 `X-Request-Id`，用于日志追踪与问题排查。

**非流式（`stream: false`，`Content-Type: application/json`）：**

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | string | 请求 ID |
| `type` | string | 固定为 `message` |
| `role` | string | 固定为 `assistant` |
| `model` | string | 模型名 |
| `content` | array | 内容块数组，本服务固定只有 1 个元素，取 `content[0]` |
| `content[0].text` | string | 内容同接口一的 `choices[0].message.content` |
| `stop_reason` | string | `end_turn` 表示正常结束，`max_tokens` 表示被截断 |
| `usage.input_tokens` / `output_tokens` | integer | token 用量 |

**流式（`stream: true`，`Content-Type: text/event-stream`）：**

按 Anthropic 标准 SSE 事件依次推送：`message_start` → `content_block_start` → 多个 `content_block_delta`（`delta.type: "text_delta"`，增量文本在 `delta.text`）→ `content_block_stop` → `message_delta`（含 `stop_reason` 与 `usage`）→ `message_stop`。

### 7. 响应示例

**非流式（身份证样例）**

```json
{
  "id": "msg_8f3a1c",
  "type": "message",
  "role": "assistant",
  "model": "diligram-ocr-id-card-v1",
  "content": [{"type": "text", "text": "{\"card_access_number\":null,\"date_of_birth\":\"1998-06-05\", ... ,\"surname\":\"Qerimi\"}"}],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 412, "output_tokens": 138}
}
```

日语文档模型的响应结构相同，`content[0].text` 中为整页 Markdown。

**流式（PDF，按页推送）**

```text
event: message_start
data: {"type":"message_start","message":{"id":"msg_9a1c3e","type":"message","role":"assistant","model":"diligram-ocr-ja-doc-v1","content":[],"stop_reason":null,"usage":{"input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"# 碧洋総合自動車保険　普通保険約款\n\n2026年10月1日以降始期契約用\n\n"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"第1条（用語の定義）\n\n<table><tr><td>用語</td><td>意義</td></tr></table>\n\n"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1430}}

event: message_stop
data: {"type":"message_stop"}
```

### 8. 错误码

触发场景同接口一，按 Anthropic 的错误结构返回：

```json
{"type": "error", "error": {"type": "invalid_request_error", "message": "..."}}
```

**流式中途报错：** SSE 连接建立后若解析中途失败，服务端推送一条 `error` 事件后立即关闭连接：

```text
event: error
data: {"type":"error","error":{"type":"api_error","message":"..."}}
```
