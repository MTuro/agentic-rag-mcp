# agentic-rag-mcp

An educational software engineering assistant for learning local LLM inference,
manual and graph-based agent loops, retrieval-augmented generation (RAG), and
Model Context Protocol (MCP). The application uses local models and requires no
paid APIs.

## Current capabilities

The CLI uses Qwen through Ollama and dynamically discovers six read-only tools
through MCP: `list_files`, `read_file`, `search_code`, `git_status`, `git_diff`,
and `search_docs`. The model decides which tools to call and when to answer.
Tool calls and observations appear in the terminal so their evidence is visible.

Documentation search uses MiniLM embeddings, local ChromaDB storage, and a
separate Ollama call to generate an answer from retrieved passages. Retrieval
runs when the model selects `search_docs`; ordinary requests do not automatically
trigger it. The retrieval and grounded-answer commands also work independently.

The CLI and FastAPI endpoint use LangGraph by default. The graph schedules a
Qwen decision node and an MCP execution node. Both engines share the same
prompts, tools, and safeguards. Use `main.py --engine manual` to compare the
original Python loop. Python callers can still use `agent.run_agent`,
`agent.run_agent_async`, or `agent.run_agent_with_result` for the manual engine.

## Setup and execution

Run commands from the repository root. Install Python, create a repository-local
`.venv` if needed, and install Ollama. Use the virtual environment's interpreter
directly; activating it is optional.

### Linux / fish

If `.venv` does not exist, create it with `python3 -m venv .venv`. Install the
project dependencies:

```sh
./.venv/bin/python -m pip install -r requirements.txt
```

Check the available Ollama models and download the default if it is missing:

```sh
ollama list
ollama pull qwen3:8b
```

Ollama must be running. If needed, start `ollama serve` in a separate terminal.
Then launch the agent:

```sh
./.venv/bin/python main.py
```

At `You:`, enter `Read README.md and explain what this project does.` Check for
`[tool call] read_file` and its `[observation]` before the final answer. Tool
selection comes from the model, so inspect the trace to verify what it used.
Run the command again for another question. The MCP server starts automatically.

For documentation questions, index the Markdown first:

```sh
./.venv/bin/python -m rag.ingest documents
./.venv/bin/python main.py
```

Ask `What does the documentation say about retrieval?` and check for a
`search_docs` call. This indexes only Markdown under `documents/`, not the root
README or `docs/milestones.md`. Update the evidence in `documents/` and re-run
ingestion after changing it. Ingestion replaces matching chunk IDs but does not
delete obsolete chunks when files disappear or become shorter.

Inspect retrieval or grounded generation separately:

```sh
./.venv/bin/python -m rag.query "How does retrieval work?"
./.venv/bin/python -m rag.answer "How does retrieval work?"
```

### Windows / PowerShell

If needed, create `.venv` with `py -3.12 -m venv .venv`. Use the environment's
Windows interpreter for installation and execution:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m rag.ingest documents
.\.venv\Scripts\python.exe main.py
```

The Ollama requirements are the same. Ingestion is required for documentation
search, not for ordinary file inspection.

### HTTP chat

With Ollama running, start the local HTTP server:

```sh
./.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

On Windows, use `.\.venv\Scripts\python.exe` with the same arguments.
In a browser, open [the interactive API docs](http://127.0.0.1:8000/docs)
and select **Try it out** under **POST /chat**. Opening `/chat` directly
sends a GET request and returns HTTP 405. From a terminal, run:

```sh
curl -sS http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  --data '{"message":"Read README.md and explain what this project does."}'
```

Send a non-blank string `message`. Example response:

```json
{
  "answer": "This project is an educational software engineering assistant.",
  "tools_used": ["read_file"]
}
```

`tools_used` lists each successfully used tool once, in order of first success.
A direct answer returns an empty list. Invalid requests return HTTP 422, and
fatal agent failures return HTTP 500. Each request starts a fresh agent run.

### Models and storage

The conversational model defaults to `qwen3:8b`; `OLLAMA_MODEL` overrides it.
The separate embedding model is `sentence-transformers/all-MiniLM-L6-v2`.
Inference and ChromaDB storage run locally, but dependency installation, model
downloads, and MiniLM cache checks can access the internet. Normal execution is
not necessarily offline. The persistent index is in Git-ignored `chroma_db/`.

## Architecture and tool safety

```text
User -> CLI or FastAPI -> LangGraph or manual loop -> Qwen through Ollama
                               ^
                               | tool decision and observation
                               v
                          MCP client -> MCP server -> Python tool
```

The MCP client discovers tool names, descriptions, and schemas from the server.
Thin server adapters reuse the Python implementations. MCP transports tool calls;
the manual agent loop manages decisions, state, observations, and termination.

For `search_docs`, evidence flows through:

```text
Markdown -> chunks -> MiniLM embeddings -> ChromaDB
Question -> MiniLM embedding -> ChromaDB candidates
                                 |
                                 v
                         Optional Cross-Encoder
                                 |
                                 v
                 Top-K evidence -> grounded context -> Ollama answer
```

MiniLM creates search vectors; Qwen generates text. No retrieved chunks produces
an insufficient-context result without calling Ollama. Retrieved context does
not guarantee model accuracy, so inspect the evidence and tool trace.

| Tool | Purpose |
| --- | --- |
| `list_files(path)` | List entries within the configured project root |
| `read_file(path)` | Read a project file |
| `search_code(query)` | Find exact text without embeddings |
| `git_status()` | Inspect working-tree state |
| `git_diff(staged=False)` | Inspect unstaged or staged changes |
| `search_docs(query)` | Answer from indexed documentation |

File access is confined to the configured project root (`PROJECT_ROOT` can
override the repository default). Git tools use fixed read-only commands.
The agent has no tools for editing files, deleting files, committing, pushing,
or executing arbitrary shell commands.

The default limit is five model decisions. Successful duplicate calls are
blocked, tool failures become observations, and observations are capped at
8,000 characters with a truncation marker. Connection and transport failures
remain fatal. The CLI prints traces to stderr and the final answer to stdout.

## Testing

Run the automated suite with the repository-local interpreter:

```sh
./.venv/bin/python -m pytest -v
```

On Windows, use `.\.venv\Scripts\python.exe -m pytest -v`.
Automated tests isolate Ollama with fakes or mocks. RAG integration tests use
fake encoders with temporary or ephemeral Chroma collections; MCP tests also
exercise real local server sessions. They do not require running model inference.

For a real model check, run the CLI and inspect its tool observations. For RAG,
index `documents/` first, then use `rag.query` and `rag.answer` as shown above.
Passing automated tests does not establish that local Ollama inference works.

## Agent evaluations

Unit tests check individual behaviors. Integration tests check components
working together, for example an agent calling a real MCP server with scripted
model decisions. Live evaluations measure the local model's tool choices and
answers through fresh MCP sessions.

Run from the repository root with Ollama running and `qwen3:8b` available.
Set `OLLAMA_MODEL` to select another installed model. Ingest the documents before
running the full suite or the docs case.
The evaluation CLI defaults to the manual engine. Both engines use the same
cases and grading checks.

Linux

```sh
./.venv/bin/python -m rag.ingest documents
./.venv/bin/python -m evals --engine manual
./.venv/bin/python -m evals --engine langgraph
./.venv/bin/python -m evals --engine langgraph --case docs
```

Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -m rag.ingest documents
.\.venv\Scripts\python.exe -m evals --engine manual
.\.venv\Scripts\python.exe -m evals --engine langgraph
.\.venv\Scripts\python.exe -m evals --engine langgraph --case docs
```

The case IDs are `direct`, `code`, `docs`, `git`, and `step-limit`. Each report
includes the answer or terminal error, steps used, ordered tool attempts,
observations, and checks. The docs case replays the actual `search_docs` query
at Top-3 and prints the retrieved excerpts and any supporting rank. The runner
returns exit status 0 when all selected cases pass and 1 when any fails.
Compare factual claims, file paths, and quotations with the displayed evidence
to catch unsupported claims beyond the automated checks.

## Optional Cross-Encoder re-ranking

By default `rag.query`, `rag.answer`, and `search_docs` use vector retrieval
with K=3. After indexing `documents/`, run the original query or enable the
Cross-Encoder with the existing sentence-transformers installation.

```sh
./.venv/bin/python -m rag.query "How does retrieval work?"
env RERANKER_ENABLED=true RERANKER_DEVICE=cpu \
  ./.venv/bin/python -m rag.query "How does retrieval work?"
```

On Windows, use `.\.venv\Scripts\python.exe` and set variables in PowerShell
with `$env:RERANKER_ENABLED = 'true'` and `$env:RERANKER_DEVICE = 'cpu'`.
The CLI, API, and bundled MCP client forward re-ranking settings when they
start the server. Set the variables in the MCP server environment when using
an external host.

| Setting | Default | Purpose |
| --- | --- | --- |
| `RERANKER_ENABLED` | `false` | Enable local Cross-Encoder scoring |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | English passage ranking checkpoint or local model path |
| `RERANKER_DEVICE` | `auto` | Choose CUDA if available, or set `cpu`, `cuda`, or `cuda:0` |
| `RERANKER_CANDIDATE_K` | `20` | Number of vector candidates, at least the final K |
| `RERANKER_TOP_K` | `5` | Final evidence count when enabled |
| `RERANKER_BATCH_SIZE` | `16` | Pairs per scoring batch |
| `RERANKER_MAX_LENGTH` | `512` | Token limit for each query-passage pair |
| `RERANKER_FALLBACK_ENABLED` | `true` | Return vector results on scoring failure |
| `RERANKER_REVISION` | Hub default | Pin the model revision for repeatable runs |

Use `--top-k` with either standalone RAG command to override the final count.
The re-ranker jointly scores the question and each candidate, sorts by
descending score, and preserves the original cosine distance, chunk ID and
metadata. The model runs on CPU and can use an NVIDIA GPU with a compatible
PyTorch CUDA build and driver. Its 22.7 million parameters take roughly 91 MB
as FP32 weights, plus inference memory that depends on batch size and input
length. First use downloads the weights unless they are already cached. Once
both models are cached, `HF_HUB_OFFLINE=1` prevents Hub lookups.
[Cross-Encoder model card](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

To demonstrate recovery, supply a model path that does not exist after
indexing the documents. Expect a `rerank_failure` log on stderr followed by
vector-ranked results on stdout. The example uses a Unix path. On Windows,
set `RERANKER_MODEL` to a missing absolute path with PowerShell.

```sh
env RERANKER_ENABLED=true RERANKER_DEVICE=cpu \
  RERANKER_MODEL=/tmp/agentic-rag-intentionally-missing-model \
  ./.venv/bin/python -m rag.query "How does retrieval work?"
```

## Retrieval evaluation and benchmarking

Both commands build a fresh temporary Chroma index from the dataset's corpus
path. They run independently of Ollama and leave the application index alone.
The pinned commands below reproduce the supplied CPU smoke experiment.

```sh
./.venv/bin/python -m pip install -r benchmarks/requirements.txt
./.venv/bin/python -m benchmarks.evaluate --top-k 3 \
  --embedding-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
./.venv/bin/python -m benchmarks.compare --embedding-device cpu --reranker-device cpu \
  --embedding-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --reranker-revision 233902d25c440f23af6f7d6e94d2946bac0bee0a --repeats 5
```

On Windows, use `.\.venv\Scripts\python.exe` and enter each command on one line.
Use `--dataset` for another labeled set and `--output` to keep runs in separate
directories. The JSON exports record the corpus fingerprint, data split, model
revisions, Chroma configuration, hardware, software, timestamp and Git state.
The comparison shares vector candidates across each pair, reports startup
time separately, and writes per-query differences and seven charts.

In the measured CPU smoke comparison with 20 requested candidates and K=5,
MRR went from 0.698 to 0.938 and nDCG@5 from 0.769 to 0.939. Recall@5 stayed at
1.000 and Precision@5 at 0.275. Three queries improved by nDCG, one regressed
and four were unchanged. For the query about when the agent runs retrieval,
a supporting passage dropped from rank 3 to rank 4. Warm P50 rose from
14.7 ms to 398.3 ms with one PyTorch CPU thread. All candidate settings
above nine ran on the same nine chunks. These ten fixture queries cover one
English document and lack independent review. Their results establish that
the measurement workflow runs.

- [Vector-only baseline](benchmarks/results/baseline.json)
- [Comparative report and plots](benchmarks/results/benchmark_report.md)
- [Per-query results](benchmarks/results/per_query_results.csv)
- [Advanced retrieval roadmap and metric conventions](docs/advanced-retrieval-roadmap.md)

## Learning roadmap

The checklist describes implemented scope, not verification of your environment.
Detailed historical explanations and additional protocol examples are in
[the milestone notes](docs/milestones.md).

- [x] 0–1: Local environment and Python-to-Ollama inference.
- [x] 2–3: Manual agent loop and generic tool schemas.
- [x] 4–6: Safe filesystem access, code search, and Git inspection.
- [x] 7–10: Documents, chunking, embeddings, ChromaDB, and standalone retrieval.
- [x] 11–12: Grounded answers and RAG as an agent tool.
- [x] 13: Tool-calling safeguards.
- [x] 14–16: MCP server, tool adapters, and standalone client.
- [x] 17: Agent tools through MCP.
- [x] 18: FastAPI interface.
- [x] 19: Agent behavior evaluations.
- [x] 20: LangGraph version for comparison with the manual loop.
