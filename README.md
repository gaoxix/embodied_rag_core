# Embodied RAG (Minimal)

裁剪后的版本，只保留索引构建、检索与问答测试相关代码，无导航/仿真依赖。

## 目录
- `rag/`：核心库（图加载、嵌入生成、检索/问答、空间关系提取）
- `generate_semantic_forest.py`：从离线场景图生成增强语义森林（添加层级与空间关系）
- `run_retrieval.py`：加载增强图并进行离线检索/问答（交互或单次查询）
- `test_api.py`：OpenAI API 连通性自检
- `semantic_graphs/`：放置 `.gml` 场景图（自行提供）
- `requirements.txt`：最小依赖

## 快速开始
1) 安装依赖
```bash
pip install -r requirements.txt
```

2) 准备环境变量（可在 `.env` 中设置）
```bash
export OPENAI_API_KEY=your_key
export OPENAI_EMBEDDING_MODEL=text-embedding-ada-002  # 可选
export OPENAI_BASE_URL=https://api.openai.com/v1       # 若使用私有端点则改为对应地址
```

3) 生成增强语义森林（输入为离线 `direct_semantic_graph_*.gml`）
```bash
python generate_semantic_forest.py --input semantic_graphs/direct_semantic_graph_xxx.gml
```
输出 `enhanced_semantic_graph_*.gml` 写回 `semantic_graphs/`。

4) 问答/检索
```bash
# 交互式
python run_retrieval.py --method semantic --query-type implicit

# 单次查询
python run_retrieval.py --method semantic --query-type implicit \
  --query "Where can I drink coffee?" \
  --graph semantic_graphs/enhanced_semantic_graph_xxx.gml
```

5) API 测试
```bash
python test_api.py
```

## 说明
- 仅依赖 `networkx/openai/scikit-learn` 等轻量库，无 AirSim、导航或仿真代码。
- 检索支持语义和 LLM 层级两种模式（`--method semantic` 或 `--method llm_hierarchical`）。
- `rag/config.py` 中可调整检索、LLM 与空间关系参数。
