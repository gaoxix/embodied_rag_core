# Embodied RAG Core 目录逻辑与运行指南

本目录是 Embodied RAG 的最小可运行版本，只保留“语义森林构建 → 检索 → 问答”的核心链路。

## 目录结构与职责
- `rag/`：核心库
  - 图读取/写回（GML）
  - 节点嵌入生成（OpenAI embedding）
  - 语义检索与 LLM 层级检索
  - 空间关系抽取与层级簇构建
- `semantic_graphs/`：语义图数据存放目录
  - `direct_semantic_graph_*.gml`：离线原始图（输入）
  - `enhanced_semantic_graph_*.gml`：增强语义森林（输出/检索用）
- `generate_semantic_forest.py`：从原始图生成增强语义森林
- `run_retrieval.py`：加载增强图并做检索/问答
- `run_qa.py`：基于增强图的单次问答入口
- `test_api.py`：OpenAI API 连通性测试
- `requirements.txt`：最小依赖

## 逻辑链路（从数据到问答）
1) **准备离线场景图**
   - 放在 `semantic_graphs/` 下，命名为 `direct_semantic_graph_*.gml`。
   - 节点必须包含：`id`, `type`, `position`（x/y/z 坐标）。
   - 推荐包含：`label`, `summary`（用于更好的嵌入与回答）。

2) **生成增强语义森林**
   - `generate_semantic_forest.py` 读取 `direct_semantic_graph_*.gml`。
   - 通过 `rag/spatial_relationship_extractor.py`：
     - 根据空间距离进行聚类，生成层级簇节点（`type=cluster`）。
     - 添加空间关系边（north/east/…）和 `part_of` 结构边。
     - 调用 LLM 生成区域摘要（`name`/`summary`）。
   - 输出 `enhanced_semantic_graph_*.gml` 回写到 `semantic_graphs/`。

3) **检索与问答**
   - `run_retrieval.py` / `run_qa.py` 加载增强图。
   - 如增强图节点缺少 embedding，会自动调用 OpenAI embedding 生成并写回。
   - 检索支持两种模式：
     - `semantic`：向量相似度 + 层级/空间加权
     - `llm_hierarchical`：LLM 引导的层级遍历
   - 结果用于生成回答（`rag/llm.py`）。

## 如何运行

### 1) 安装依赖
```bash
pip install -r requirements.txt
```

### 2) 配置环境变量（可写入 `.env`）
```bash
export OPENAI_API_KEY=your_key
export OPENAI_EMBEDDING_MODEL=text-embedding-ada-002  # 可选
export OPENAI_BASE_URL=https://api.openai.com/v1       # 若使用私有端点则改为对应地址
```

### 3) 生成增强语义森林
```bash
python generate_semantic_forest.py --input semantic_graphs/direct_semantic_graph_xxx.gml
```
输出：`semantic_graphs/enhanced_semantic_graph_xxx.gml`

### 4) 检索/问答
交互式检索：
```bash
python run_retrieval.py --method semantic --query-type implicit
```

单次查询：
```bash
python run_retrieval.py --method semantic --query-type implicit \
  --query "Where can I drink coffee?" \
  --graph semantic_graphs/enhanced_semantic_graph_xxx.gml
```

单次问答：
```bash
python run_qa.py --graph semantic_graphs/enhanced_semantic_graph_xxx.gml \
  --method semantic --query-type implicit --query "Where can I sit and work?"
```

### 5) API 测试
```bash
python test_api.py
```

## 常见注意点
- `direct_semantic_graph_*.gml` 至少包含两个有效坐标的 `object` 节点，否则无法生成有意义的空间关系。
- 若不想联网生成 embedding，可以在 GML 中预先写入 `embedding` 字段（向量列表）。
- 参数可在 `rag/config.py` 调整（阈值、top_k、模型等）。
