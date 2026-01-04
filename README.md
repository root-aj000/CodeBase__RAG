# Codebase RAG

Advanced RAG (Retrieval-Augmented Generation) system for large TypeScript/JavaScript codebases.

Designed for codebases with 4000+ files where manual code review is impractical. This tool uses semantic search powered by CodeBERT embeddings to find relevant code and generates LLM-ready context files.

## Features

- **Semantic Code Search** - Natural language queries to find relevant code
- **Function/Class Indexing** - Each symbol indexed with rich metadata
- **Dependency Graph** - Track import/export relationships
- **LLM-Ready Output** - Generate markdown/JSON context files for LLM consumption
- **Incremental Updates** - Embedding cache for fast re-indexing
- **CPU Optimized** - Works without GPU

## Installation

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
.\venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Index your codebase

```bash
python -m src.cli index /path/to/your/codebase
```

This will:
- Parse all `.ts`, `.tsx`, `.js`, `.jsx` files
- Extract functions, classes, interfaces, components
- Generate CodeBERT embeddings
- Build dependency graph
- Store in ChromaDB

### 2. Search for code

```bash
python -m src.cli search "user authentication flow"
```

### 3. Generate LLM context file

```bash
python -m src.cli query "change the database connection logic" --output context.md
```

This creates a markdown file with:
- Relevant code blocks with file paths and line numbers
- Dependency information
- Instructions for the LLM

### 4. Analyze dependencies

```bash
python -m src.cli deps src/auth/login.ts
```

## CLI Commands

| Command | Description |
|---------|-------------|
| `index <path>` | Index a codebase for searching |
| `search <query>` | Search for relevant code |
| `query <query>` | Generate LLM context file |
| `deps <file>` | Show file dependencies |
| `stats` | Show indexing statistics |
| `clear` | Clear all indexed data |

## Configuration

Edit `config.yaml` to customize behavior:

```yaml
codebase:
  extensions: [".ts", ".tsx", ".js", ".jsx"]
  exclude_dirs: ["node_modules", ".git", "dist"]

embeddings:
  model_name: "microsoft/codebert-base"
  batch_size: 8
  device: "cpu"

search:
  top_k: 10
  min_score: 0.3
  include_dependencies: true

output:
  max_context_tokens: 8000
  include_deps_graph: true
```

## Output Format

The generated context file includes:

```markdown
# Code Context for: "your query"

## Summary
Found X relevant code sections across Y files.

## Relevant Code

### 1. `src/auth/login.ts` (Lines 15-45)
**Symbol**: `handleLogin` (function)

\`\`\`typescript
export async function handleLogin(credentials: Credentials): Promise<User> {
  // Full function code here
}
\`\`\`

## Dependencies

### `src/auth/login.ts`
**Imports from:**
- `src/auth/jwt.ts`
- `src/db/users.ts`

**Imported by:**
- `src/pages/auth/login.tsx`
```

## Performance Notes

- **First indexing**: 30-60 minutes for 4000+ files on CPU
- **Subsequent updates**: Much faster due to embedding cache
- **Memory**: Recommended 8GB+ RAM for large codebases
- **Storage**: ~500MB for 4000 file codebase

## How It Works

1. **Parsing**: Uses tree-sitter for accurate TypeScript/JavaScript AST parsing
2. **Chunking**: Intelligent chunking at function/class boundaries
3. **Embedding**: CodeBERT generates semantic embeddings
4. **Storage**: ChromaDB for vector storage, NetworkX for dependency graph
5. **Search**: Hybrid search combining semantic similarity and keyword matching
6. **Ranking**: Multi-signal ranking with query intent detection
7. **Output**: Optimized formatting for LLM context windows

## Using with NVIDIA API

After generating the context file, you can use it with NVIDIA's API:

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="$NVIDIA_API_KEY"
)

# Read the generated context
with open("context.md") as f:
    context = f.read()

completion = client.chat.completions.create(
    model="qwen/qwen2.5-coder-32b-instruct",
    messages=[
        {"role": "system", "content": "You are a helpful coding assistant."},
        {"role": "user", "content": f"{context}\n\nBased on this code, please..."}
    ],
    temperature=0.2,
    max_tokens=4096,
)

print(completion.choices[0].message.content)
```

## License

MIT


python -m src.cli index "U:\foldersim\sim"