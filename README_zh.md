# RAGAnything IT Robot（中文文档）

一个面向技术文档的“读-抽-存-答”系统：自动解析 PDF/图片/表格/公式，构建轻量知识图谱并检索增强，再结合本地或云端大模型进行问答。支持多模态增强（图像/表格/公式）及本地 OpenAI 兼容服务（Ollama/LM Studio/vLLM 等）。

- 核心组件：MinerU/Docling（解析）+ LightRAG（检索/知识图谱）+ 任意 OpenAI 兼容 LLM/VLM + Sentence-Transformers 向量
- 典型场景：技术论文解析、产品手册问答、运维文档检索、图表/公式理解

---

## 功能特性

- 文档解析：PDF 与常见图片格式自动抽取文本、图片、表格、公式（MinerU 2.x；可选 Docling）
- 多模态处理：对图片/表格/公式生成结构化描述并入库，问答可利用多模态上下文
- 轻量知识图谱：实体/关系抽取与合并，构建“文本块-实体-关系”有向图
- 多后端 LLM：本地 Ollama/LM Studio 或云端 OpenAI 兼容服务（通过 base_url 与 api_key 配置）
- 向量检索：默认 BAAI/bge-m3，可 GPU/CPU 运行
- 缓存与断点续跑：解析缓存/LLM 响应缓存/文档状态管理

---

## 环境准备

### 先决条件

- Python 3.10/3.11
- Windows（推荐）或 Linux/Mac（亦可）
- 可选 GPU（NVIDIA CUDA 兼容）以加速嵌入/推理
- 本地 OpenAI 兼容服务（至少其一）：
  - Ollama（默认端口 11434）：支持文本与部分多模态（如 llava）
  - LM Studio（默认端口 1234）：文本为主
  - 或任意 OpenAI 兼容推理服务（vLLM 等）

### 用户级安装（Windows 无管理员）

```powershell
# 1) 创建并激活虚拟环境
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) 升级 pip 并安装依赖
python -m pip install -U pip
pip install -r requirements.txt
```

可选（GPU 加速）：确认已安装匹配 CUDA 的 torch/torchvision（requirements 已锁定版本，如需更换请自行评估 CUDA 版本）。

### 启动本地模型服务（二选一或同时）

- Ollama（推荐，含多模态）
  ```powershell
  # 安装后运行服务
  ollama serve

  # 拉取模型（示例）
  ollama pull qwen2.5:7b-instruct
  ollama pull llava:13b

  # 服务默认地址
  # http://localhost:11434/v1
  ```
- LM Studio（文本）
  - 安装并启动 LM Studio
  - 下载并加载模型（如 Qwen2-7B-Instruct、Llama-3.1-8B-Instruct）
  - 打开 Developer -> Enable local server（默认 http://localhost:1234/v1）

---

## 配置文件

项目启动时会读取根目录 config.yaml（不存在则使用默认值）。你也可以在启动交互提示中覆盖 api_key/base_url。

一个面向“本地 Ollama”的示例：

```yaml
# config.yaml
api_key: sk-local
base_url: http://localhost:11434/v1   # Ollama 默认端口

working_dir: ./rag_storage
parser: mineru
parse_method: auto

# 多模态处理开关
enable_image_processing: true
enable_table_processing: true
enable_equation_processing: true

# 嵌入模型（可改为 cuda）
embedding:
  model_name: BAAI/bge-m3
  device: cpu

# 文本 LLM（模型名需与服务一致）
llm:
  model_name: qwen2.5:7b-instruct

# 视觉模型（如未拉取可留默认并自动降级为文本）
vm:
  model_name: llava:13b

output_dir: ./output
```

若使用 LM Studio，请改为：
```yaml
api_key: sk-local
base_url: http://localhost:1234/v1
llm:
  model_name: Qwen2-7B-Instruct   # 以 LM Studio 界面显示为准
vm:
  model_name: ""                  # 没有多模态则置空（自动降级）
```

若使用云端 OpenAI 兼容服务（如官方 OpenAI/Azure OpenAI/vLLM），请设置对应的 base_url/api_key/model_name。

> 提示：
> - 模型名必须与实际服务返回一致，否则会报 model_not_found 或空响应。
> - 多模态必须选择支持图像的模型（如 llava:13b）；不支持时系统会降级为纯文本处理。

---

## 启动与使用

### 1) 运行主程序

```powershell
python .\main.py
```

首次启动会提示输入：
- OpenAI API Key（可回车使用 config.yaml/默认）
- OpenAI API Base URL（可回车使用 config.yaml/默认）

菜单说明：
1. 处理单个文档（默认 ./docs/unilip.pdf）
2. 处理文件夹（默认 ./docs）
3. 启动对话（混合检索）
4. 设置（调整输出目录等）
5. 退出

建议流程：
- 先执行 1 或 2 进行文档解析与入库（重复解析会命中缓存/自动跳过）
- 再执行 3 开始问答

### 2) 多模态问答（程序内部）

- 文档处理中：图片/表格/公式会被独立加工为“多模态块”，并生成说明文本入库
- 问答阶段：系统会在检索上下文中解析图片路径并尝试多模态增强（若已配置 VLM）

---

## RAGAnything 的工作原理（简述）

1. 文档解析（Parser）
   - 使用 MinerU（默认）或 Docling 将 PDF/图片/Office/文本解析为内容列表（文本块、图片、表格、公式等）
   - 解析结果与文件 mtime 共同作为 cache key 持久化，二次运行可直接复用

2. 内容分离与上下文（Separation & Context）
   - 将纯文本与多模态条目分离
   - 在多模态处理时，根据页/邻近块抽取上下文，辅助模型生成更精确的描述

3. 文本入库（Text -> LightRAG）
   - 将文本块写入 LightRAG 文本存储与向量库
   - 基于配置的嵌入模型（默认 BAAI/bge-m3）进行编码

4. 多模态入库（Image/Table/Equation/Generic）
   - 为图片/表格/公式生成结构化描述（模板化 JSON -> 自适应解析）
   - 写入文本块存储与向量库，并为主要实体写入实体库
   - 触发 LLM 进行实体/关系抽取并合并到知识图谱（GraphML）

5. 检索与问答（Retrieval-Augmented Generation）
   - 支持 local/global/hybrid/mix 等模式检索
   - 结合检索上下文调用 LLM/VLM 生成答案
   - 可选“VLM enhanced”路径：将检索到的图片以 base64 方式注入 OpenAI 消息格式进行多模态推理

6. 缓存与状态
   - 解析缓存（parse_cache）、LLM 响应缓存（llm_response_cache）、文档状态（doc_status）
   - 断点续跑与重复文档跳过

---

## 常见问题（FAQ）

- OpenAI API Connection Error / 连接失败
  - 检查服务是否已启动、端口和 base_url 是否正确
  - Ollama: http://localhost:11434/v1/models
  - LM Studio: http://localhost:1234/v1/models
  - Windows 防火墙是否阻止本地访问

- 模型名不匹配 / model_not_found
  - 用命令或 UI 查看实际模型名：
    - Ollama: `ollama list`
    - LM Studio: 模型卡标题
  - 在 config.yaml 中保持完全一致（含大小写/冒号/后缀）

- 多模态返回空或“Missing required fields”
  - 使用支持图像的模型（如 `llava:13b`）
  - 确认 vision_model_func 走的是支持 image_url 的 OpenAI 兼容接口

- LLM output format error（抽取阶段日志告警）
  - 为结构化抽取时模型输出不完全匹配模板的提示，通常不影响最终问答
  - 可换更强/指令对齐更好的模型减轻该告警

- 速度/显存问题
  - 使用 GGUF 量化（llama.cpp/ollama 生态）以降低资源消耗
  - 嵌入设为 device=cpu 亦可运行但更慢

---

## 进阶：自定义模型与嵌入

- 修改 LLM/VLM
  - 文件：`bot/bot.py`
  - 函数：`llm_model_func` 与 `vision_model_func`
  - 默认通过 `lightrag.llm.openai.openai_complete_if_cache` 调用 OpenAI 兼容接口，传入 `base_url/api_key/model`

- 修改嵌入模型
  - 文件：`bot/bot.py`
  - 函数：`embedding_func`
  - 默认 `BAAI/bge-m3`，可改为任意 Sentence-Transformers 模型，并切换 `device: cuda/cpu`

---

## 示例配置

- 本地 Ollama（文本+视觉）
  ```yaml
  api_key: sk-local
  base_url: http://localhost:11434/v1
  embedding:
    model_name: BAAI/bge-m3
    device: cpu
  llm:
    model_name: qwen2.5:7b-instruct
  vm:
    model_name: llava:13b
  ```

- LM Studio（仅文本）
  ```yaml
  api_key: sk-local
  base_url: http://localhost:1234/v1
  llm:
    model_name: Qwen2-7B-Instruct
  vm:
    model_name: ""
  ```

---

## 目录结构（简略）

```
RAGAnythingITRobot/
├─ main.py                # 交互式入口（处理/聊天/设置）
├─ bot/
│  └─ bot.py              # 适配 LLM/VLM/Embedding 的封装
├─ raganything/           # 解析、入库、检索、批处理与多模态处理
│  ├─ raganything.py
│  ├─ parser.py
│  ├─ processor.py
│  ├─ query.py
│  ├─ modalprocessors.py
│  ├─ config.py
│  ├─ batch*.py
│  └─ prompt.py
├─ docs/                  # 示例文档（如 unilip.pdf）
├─ output/                # 导出的中间与结果
└─ rag_storage/           # LightRAG 工作区（自动创建）
```

---

## 致谢

- [MinerU 2.x] 文档解析
- [LightRAG] 轻量知识图谱与检索
- [Sentence-Transformers] 文本向量化
- 开源 LLM/VLM 社区（Ollama、LM Studio 等）