# canon-memory

面向陪伴与个人助理场景的**双轨长期记忆内核**。

- **状态轨 `fact`**：管会改口的当前结论（住哪、作息、忌口）。同一 `(subject, attribute, applies_when)` 写入新值时，旧值标为 `superseded`，不物理删除。
- **叙事轨 `note`**：管带原因、经过、情绪的经历。只追加，不覆盖。
- **因果边 `derived_from`**：状态可以指回它从哪段经历蒸馏出来。
- **横向边 `memory_link`**：只收 `follows`（经历顺承）和 `alongside`（并存状态）。
- **读取**：每轮先注入一段薄摘要，细节再靠 `memory_search` 按需检索。

对话循环用 LangGraph：模型只能通过记忆工具读写，不能直接改数据库。

---

## 安装

需要 Python 3.11+。

```bash
cd canon-memory
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
```

离线演示和单测不需要 API Key。接真模型聊天时，在 `.env` 里填入 `DASHSCOPE_API_KEY` 或 `OPENAI_API_KEY`。

---

## 常用命令

```bash
# 离线自动化测试
.venv/bin/pytest tests -q

# 免联网跑通「改口 + 记经历」
.venv/bin/python run.py --demo

# 查看当前库里的记忆投影
.venv/bin/python run.py --show

# 终端交互（需 API Key）
.venv/bin/python run.py

# 把尚未提炼的经历蒸馏成状态
.venv/bin/python run.py --consolidate
```

默认数据库是 `data/memory.db`。交互时可用 `/memory` 看长期记忆，`/clear` 只清空当前对话上下文。

---

## 目录

| 路径 | 作用 |
| --- | --- |
| `canon/` | 存储、写入裁决、投影、检索、蒸馏、关联边 |
| `loop/` | LangGraph 循环、工具、提示词、模型接入 |
| `run.py` | 命令行入口 |
| `tests/` | 离线单测 |
| `data/` | 本地 SQLite 与开发会话，不入库 |

---

## 环境变量

| 变量 | 默认 | 含义 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` | 无 | 聊天与向量共用 |
| `CANON_MODEL` / `DASHSCOPE_MODEL` | `qwen-plus` | 对话模型 |
| `CANON_EMBED_MODEL` | `text-embedding-v4` | 向量模型 |
| `CANON_EMBED_DIM` | `768` | 向量维度 |
| `CANON_DB_PATH` | `data/memory.db` | SQLite 路径 |
| `CANON_MODE` | `full` | `full` / `no_state` / `no_note` / `no_link` |
| `CANON_RETRIEVAL` | `dual` | `dual` / `lex` / `value` |

`CANON_MODE` 用来关掉某一轨或断边，方便对照实验；日常使用保持默认 `full` 即可。
