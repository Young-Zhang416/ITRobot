# RAGAnything IT Robot

A “read–extract–store–answer” system for technical documents. It parses PDFs/images/tables/equations, builds a lightweight knowledge graph with retrieval augmentation, and answers questions using local or cloud LLMs. Supports multimodal enhancement (images/tables/equations) and OpenAI-compatible local servers (Ollama/LM Studio/vLLM).

- Core stack: MinerU/Docling (parsing) + LightRAG (retrieval/graph) + any OpenAI-compatible LLM/VLM + Sentence-Transformers embeddings
- Use cases: paper reading, product manuals Q&A, ops docs search, chart/equation understanding

---

## Features

- Document parsing: Extracts text, images, tables, and equations from PDFs and common image formats (MinerU 2.x; optional Docling)
- Multimodal processing: Generates structured descriptions for images/tables/equations and stores them; Q&A can leverage multimodal context
- Lightweight knowledge graph: Entity/relation extraction and merge to build a directed “chunk–entity–relation” graph
- Multiple LLM backends: Local (Ollama/LM Studio) or any OpenAI-compatible server (via base_url/api_key)
- Vector retrieval: Uses BAAI/bge-m3 by default, runs on GPU/CPU
- Caching & resumable runs: Parse cache / LLM response cache / document status tracking

---

## How It Works (High-Level)

1. Parsing (Parser)
   - Use MinerU (default) or Docling to turn PDFs/images/office/text into content blocks (text, images, tables, equations)
   - Persist cache keyed by file path + mtime to avoid re-parsing

2. Separation & Context
   - Separate pure text and multimodal items
   - For multimodal items, extract nearby context (by page/window) to improve model descriptions

3. Text Ingestion (Text -> LightRAG)
   - Store text chunks in LightRAG and encode with the embedding model (default BAAI/bge-m3)

4. Multimodal Ingestion (Image/Table/Equation/Generic)
   - Generate structured descriptions (templated JSON → robust parsing)
   - Store into text/vector stores; extract entities and relations to the knowledge graph (GraphML)

5. Retrieval-Augmented Generation
   - Retrieval modes: local/global/hybrid/mix
   - Compose retrieved contexts and call LLM/VLM to answer
   - Optional VLM enhancement: inject image as base64 “image_url” in OpenAI message format

6. Cache & Status
   - parse_cache, llm_response_cache, doc_status
   - Resumable processing and duplicate document skipping

---

## Environment Setup

### Prerequisites

- Python 3.10/3.11
- Windows (recommended in this doc) or Linux/macOS
- Optional CUDA-capable GPU for acceleration
- One OpenAI-compatible local server (at least one of):
  - Ollama (default port 11434): text + some multimodal (e.g., llava)
  - LM Studio (default port 1234): primarily text
  - Any other OpenAI-compatible runtime (e.g., vLLM)

### Install Dependencies

Windows PowerShell (no admin needed):

```powershell
# 1) Create and activate venv
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Upgrade pip and install deps
python -m pip install -U pip
pip install -r requirements.txt
```

Optional (GPU): ensure torch/torchvision match your CUDA version if you want GPU-accelerated embeddings/inference.

### Start Local Model Service (choose one or more)

- Ollama (recommended; supports multimodal)
  ```powershell
  ollama serve

  # Pull models (examples)
  ollama pull qwen2.5:7b-instruct
  ollama pull llava:13b

  # Default server base URL
  # http://localhost:11434/v1
  ```

- LM Studio (text)
  - Install and launch LM Studio
  - Download and load a chat model (e.g., Qwen2-7B-Instruct, Llama-3.1-8B-Instruct)
  - Enable local server under Developer (default http://localhost:1234/v1)

---

## Configuration File

On startup, the app reads config.yaml from the repo root. If missing, defaults are used. You can also override api_key/base_url at runtime prompts.

Example for local Ollama:

```yaml
api_key: sk-local
base_url: http://localhost:11434/v1   # Ollama default

working_dir: ./rag_storage
parser: mineru
parse_method: auto

# multimodal toggles
enable_image_processing: true
enable_table_processing: true
enable_equation_processing: true

# embeddings (you can switch to cuda)
embedding:
  model_name: BAAI/bge-m3
  device: cpu

# text LLM (must match server model name)
llm:
  model_name: qwen2.5:7b-instruct

# vision model (if not available, system degrades to text-only)
vm:
  model_name: llava:13b

output_dir: ./output
```

For LM Studio:

```yaml
api_key: sk-local
base_url: http://localhost:1234/v1
llm:
  model_name: Qwen2-7B-Instruct  # as displayed by LM Studio
vm:
  model_name: ""                 # empty to disable multimodal (fallback to text)
```

For cloud OpenAI-compatible services (OpenAI/Azure OpenAI/vLLM), set the appropriate base_url/api_key/model_name accordingly.

Optional: enable Baidu Qianfan Knowledge Base for text Q&A:

```yaml
qianfan:
  enabled: false        # set true to enable
  model: ERNIE-4.0-8K
  kb_id: ""            # your KB ID
  ak: ""               # or set env QIANFAN_AK
  sk: ""               # or set env QIANFAN_SK
```

When enabled, text Q&A prefers “Qianfan + KB retrieval”; vision still uses your OpenAI-compatible backend.

---

## Running

```powershell
python .\main.py
```

First run prompts:
- OpenAI API Key (press Enter to use config/default)
- OpenAI API Base URL (press Enter to use config/default)

Menu:
1) Process a single document (default ./docs/unilip.pdf)
2) Process a folder (batch)
3) Start chatting
4) Settings
5) Exit

Suggested flow:
- Run 1 or 2 to parse and ingest documents (cached; repeated runs are fast)
- Then run 3 for Q&A

### Multimodal Q&A

- During processing, images/tables/equations are turned into separate multimodal items and described
- During Q&A, the system leverages these descriptions and can route to a vision model if configured

---

## Advanced: Customize Models and Embeddings

- LLM/VLM
  - File: bot/bot.py
  - Functions: llm_model_func and vision_model_func
  - Default calls lightrag.llm.openai.openai_complete_if_cache with base_url/api_key/model

- Embeddings
  - File: bot/bot.py
  - Function: embedding_func
  - Default BAAI/bge-m3; switch to any Sentence-Transformers model and device: cuda/cpu

---

## Troubleshooting

- OpenAI API Connection Error / cannot connect
  - Ensure server is running and base_url/port are correct
  - Ollama: http://localhost:11434/v1/models
  - LM Studio: http://localhost:1234/v1/models
  - Check Windows Firewall

- model_not_found or empty responses
  - Verify model names exactly:
    - Ollama: `ollama list`
    - LM Studio: model card title
  - Keep names identical in config.yaml (case/colon/suffix matter)

- Multimodal “Missing required fields”
  - Use an image-capable model (e.g., llava:13b)
  - Ensure vision_model_func is hitting an OpenAI-compatible API that supports image_url

- LLM output format warnings (entity/relation extraction)
  - These are structure validation warnings and usually don’t block Q&A
  - Using stronger instruction-following models helps reduce them

- Performance/VRAM
  - Prefer GGUF quantized models (llama.cpp/ollama ecosystem)
  - Embeddings can run on CPU if needed (slower)

---

## Example Configurations

- Local Ollama (text + vision)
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

- LM Studio (text only)
  ```yaml
  api_key: sk-local
  base_url: http://localhost:1234/v1
  llm:
    model_name: Qwen2-7B-Instruct
  vm:
    model_name: ""
  ```

- Qianfan KB enabled (text Q&A enhanced by KB)
  ```yaml
  qianfan:
    enabled: true
    model: ERNIE-4.0-8K
    kb_id: "<YOUR_KB_ID>"
    ak: "<AK>"
    sk: "<SK>"
  ```

---

## Project Structure (Brief)

```
RAGAnythingITRobot/
├─ main.py                # Interactive entry (process/chat/settings)
├─ bot/
│  └─ bot.py              # Backend adapter for LLM/VLM/Embeddings (+ Qianfan KB)
├─ raganything/           # parsing, ingestion, retrieval, batch & multimodal
│  ├─ raganything.py
│  ├─ parser.py
│  ├─ processor.py
│  ├─ query.py
│  ├─ modalprocessors.py
│  ├─ config.py
│  ├─ batch*.py
│  └─ prompt.py
├─ docs/                  # sample docs (e.g., unilip.pdf)
├─ output/                # outputs & artifacts
└─ rag_storage/           # LightRAG workspace (auto-created)
```

---

## Acknowledgements

- MinerU 2.x for document parsing
- LightRAG for lightweight knowledge graph and retrieval
- Sentence-Transformers for text embeddings
- Open-source LLM/VLM community (Ollama, LM Studio, etc.)