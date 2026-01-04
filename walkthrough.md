# Codebase RAG System - Walkthrough

## What Was Built

A complete local RAG (Retrieval-Augmented Generation) system for large TypeScript/Node.js/Next.js codebases optimized for LLM consumption.

## Project Structure

```
u:\foldersim\New folder\codebase-rag\
├── src/
│   ├── parser/           # TypeScript parsing and chunking
│   │   ├── typescript_parser.py
│   │   ├── extractor.py
│   │   └── chunker.py    # optimized with sliding window checks
│   ├── embeddings/       # Embedding generation
│   │   ├── codebert.py   # CPU-optimized
│   │   └── cache.py
│   ├── storage/          # Data persistence
│   │   ├── chroma_store.py
│   │   └── graph_store.py
│   ├── graph/            # Dependency analysis
│   │   └── dependency_analyzer.py
│   ├── query/            # Search functionality
│   │   ├── search_engine.py
│   │   └── ranker.py
│   ├── output/           # LLM output generation
│   │   ├── formatter.py
│   │   └── exporter.py
│   ├── config.py
│   └── cli.py            # Features real-time live dashboard
├── config.yaml
├── requirements.txt
└── README.md
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Advanced CLI** | Futuristic live dashboard with real-time stats and progress bars |
| **Semantic Search** | CodeBERT embeddings for natural language code search |
| **Symbol Indexing** | Functions, classes, interfaces, types, React components |
| **Dependency Graph** | Track imports/exports with NetworkX |
| **LLM-Ready Output** | Markdown with file paths, line numbers, dependencies |
| **Smart Chunking** | Optimized windowing ensures 0% - 100% progress without loops |
| **Incremental Updates** | Hash-based cache skips unchanged files |

## CLI Commands

```bash
# Index a codebase (now with live UI)
python -m src.cli index /path/to/codebase

# Search for code
python -m src.cli search "user authentication"

# Generate LLM context file
python -m src.cli query "change database logic" -o context.md

# Analyze dependencies
python -m src.cli deps src/auth/login.ts

# View statistics
python -m src.cli stats
```

## Performance Notes

- **Indexing Speed**: Parsing ~3500 files takes ~20s. Chunking takes <5s. Embedding depends on CPU (approx 10-20 mins for full codebase).
- **Memory**: Optimized to use batch processing (default batch=8).
- **Fixes**: Fixed a critical bug where small files caused infinite chunk generation.

## Usage with NVIDIA API

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="$NVIDIA_API_KEY"
)

with open("context.md") as f:
    context = f.read()

completion = client.chat.completions.create(
    model="qwen/qwen2.5-coder-32b-instruct",
    messages=[
        {"role": "user", "content": f"{context}\n\nBased on this code..."}
    ]
)
```
