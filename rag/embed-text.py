import os

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


# 1. 加载模型：实际服务中只需初始化一次
# model = SentenceTransformer(
#     "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
#     device="cpu",
# )

# 示例中每条短文本相当于一个文档分块
documents = [
    ("doc-001", "PostgreSQL 是关系型数据库，支持事务和 SQL 查询。"),
    ("doc-002", "pgvector 是 PostgreSQL 的扩展，可存储向量并进行相似度检索。"),
    ("doc-003", "Redis 是内存数据库，常用于缓存和分布式锁。"),
    ("doc-004", "RAG 先检索知识库中的相关内容，再交给大模型生成回答。"),
]

# 2. 文档向量化：在数据库事务之外完成
# 1. 加载嵌入模型
embeddings = OllamaEmbeddings(
    model="qllama/bge-m3:q4_k_m",
    base_url="http://127.0.0.1:11434",  # 可省略，默认即为本地
);
vector_store = embeddings.embed_documents([content for _, content in documents])

question = "PostgreSQL 怎么实现向量搜索？"
query_vector = Vector(
    # model.encode(question, normalize_embeddings=True)
    embeddings.embed_query(question)
)

dsn = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@192.168.174.129:5432/postgres",
)

with psycopg.connect(dsn) as conn:
    # 3. 启用扩展并注册向量类型
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)

    # 4. 建表：同时保存原文和向量
    conn.execute("""
        CREATE TABLE IF NOT EXISTS rag_chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            embedding VECTOR(1024) NOT NULL
        )
    """)

    # 5. 写入；相同 ID 重复执行时更新原文和向量
    with conn.cursor() as cursor:
        cursor.executemany(
            """
            INSERT INTO rag_chunks (id, content, embedding)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding
            """,
            [
                (doc_id, content, Vector(embedding))
                for (doc_id, content), embedding
                in zip(documents, vector_store)
            ],
        )

    # 6. 检索最相似的两个分块
    results = conn.execute(
        """
        SELECT
            id,
            content,
            1 - (embedding <=> %s) AS similarity
        FROM rag_chunks
        ORDER BY embedding <=> %s
        LIMIT %s
        """,
        (query_vector, query_vector, 2),
    ).fetchall()

# with 正常退出时自动提交事务、关闭连接

print("问题：", question)
for doc_id, content, similarity in results:
    print(f"{doc_id} | 相似度={similarity:.4f} | {content}")

# 7. 将检索原文拼接成上下文，供后续调用大模型使用
context = "\n".join(content for _, content, _ in results)
prompt = f"""请根据参考资料回答问题。
如果参考资料不足，请明确说明。

参考资料：
{context}

问题：
{question}
"""

print("\n传给大模型的提示词：\n", prompt)