import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import BadZipFile, ZipFile
# import VectorStoreRetriever

from chromadb import PersistentClient
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from llm import deepseek


WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CHROMA_DIRECTORY = Path(__file__).resolve().parents[1] / "chroma_db"
CHROMA_COLLECTION = "cloud-supervisor"


def load_docx(file_path: Path) -> list[Document]:
    """加载 .docx 文档，不额外依赖 docx2txt 或 python-docx。"""
    try:
        with ZipFile(file_path) as docx_file:
            document_xml = docx_file.read("word/document.xml")
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"无法读取 Word 文件，文件可能已损坏: {file_path}") from exc

    root = ET.fromstring(document_xml)
    paragraphs = []
    paragraph_tag = f"{{{WORD_NAMESPACE}}}p"
    text_tag = f"{{{WORD_NAMESPACE}}}t"
    tab_tag = f"{{{WORD_NAMESPACE}}}tab"
    break_tags = {
        f"{{{WORD_NAMESPACE}}}br",
        f"{{{WORD_NAMESPACE}}}cr",
    }

    # 同时提取普通段落和表格单元格中的文字，并保留基本换行和制表符。
    for paragraph in root.iter(paragraph_tag):
        fragments = []
        for element in paragraph.iter():
            if element.tag == text_tag:
                fragments.append(element.text or "")
            elif element.tag == tab_tag:
                fragments.append("\t")
            elif element.tag in break_tags:
                fragments.append("\n")

        paragraph_text = "".join(fragments).strip()
        if paragraph_text:
            paragraphs.append(paragraph_text)

    content = "\n\n".join(paragraphs)
    if not content:
        raise ValueError(f"Word 文件中没有可提取的文本: {file_path}")

    return [Document(page_content=content, metadata={"source": str(file_path)})]


def load_documents(file_path: str | Path) -> list[Document]:
    """根据扩展名加载 PDF 或 Word 文档。"""
    print('加载文档:' + file_path)
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"文档不存在: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(path)).load()
    if suffix == ".docx":
        return load_docx(path)
    if suffix == ".doc":
        raise ValueError("暂不支持旧版 .doc 格式，请先在 Word 中另存为 .docx")

    raise ValueError(f"不支持的文件格式: {suffix or '无扩展名'}，目前支持 .pdf 和 .docx")


class VectorStore:
    def create(_self, splits: list[Document], embeddings: OllamaEmbeddings):
        # do nothing
        raise NotImplementedError("子类必须实现 create 方法")
    def retrieve(_self, question: str):
        raise NotImplementedError("子类必须实现 retrieve 方法")

class SQLLiteVectorStore(VectorStore):
    def create(_self, splits: list[Document], embeddings: OllamaEmbeddings):
        if not splits:
            raise ValueError("没有可入库的文本分块，无法重建向量库")

        # 持久化
        client = PersistentClient(path=str(CHROMA_DIRECTORY))
        try:
            client.delete_collection(name=CHROMA_COLLECTION)
        except NotFoundError:
            pass

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name=CHROMA_COLLECTION,
            client=client,
        )
        print("向量库构建成功")
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        print("SQLLite检索器创建成功")
        _self.vectorstore = vectorstore
        _self.retriever = retriever

    def init(_self, embeddings: OllamaEmbeddings):
        try:
            vectorstore = Chroma(
                collection_name=CHROMA_COLLECTION,
                embedding_function=embeddings,
                persist_directory=str(CHROMA_DIRECTORY),
                create_collection_if_not_exists=False,
            )
        except NotFoundError:
            raise ValueError(
                f"{CHROMA_DIRECTORY} 中找不到 collection {CHROMA_COLLECTION}，"
                "请指定文档并加上 --rebuild 先入库。"
            ) from None

        if not vectorstore.get(limit=1, include=[])['ids']:
            raise ValueError(
                f"{CHROMA_DIRECTORY} 中的 collection {CHROMA_COLLECTION} 没有向量，"
                "请指定文档并加上 --rebuild 先入库。"
            )

        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        print("SQLLite检索器创建成功")
        _self.vectorstore = vectorstore
        _self.retriever = retriever

    # 检索
    def retrieve(_self, question: str):
        retrieved_docs = _self.retriever.invoke(question)
        str = ''
        for doc in retrieved_docs:
            print(doc.page_content)
            print("---------------")
            str += doc.page_content + "\n"
        return str



def main(document_path: str, *, rebuild: bool = False) -> None:
    # 1. 加载嵌入模型
    embeddings = OllamaEmbeddings(
        model="qllama/bge-m3:q4_k_m",
        base_url="http://127.0.0.1:11434",  # 可省略，默认即为本地
    )

    start = time.time()
    # embeddings.embed_query("这是一个测试查询")
    print(f"单次查询嵌入耗时: {time.time() - start:.2f} 秒")

    # 2. 加载并切分文档
    docs = load_documents(document_path)
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", " "],
    )
    splits = text_splitter.split_documents(docs)
    print("文档切分完成，切分后的文档数量:", len(splits))

    if len(splits) > 100:
        print("切分后的文档数量过多，建议调整切分参数或减少文档数量")

    # 3. 构建向量库
    vectorstore = SQLLiteVectorStore()
    if rebuild:
        vectorstore.create(splits, embeddings)
    else:
        try:
            vectorstore.init(embeddings)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None

    # 4. 创建检索器
    # vectorstore.retrieve("用户详单接口的设计和实现")
    rag_doc = vectorstore.retrieve("相关人员类型")


    # 5.调用llm进行提问，提供知识参考
    question = "施工计划的相关人员类型有哪些？"
    prompt = f"""请根据参考资料回答问题。
                    如果参考资料不足，请明确说明。

                    参考资料：
                    {rag_doc}

                    问题：
                    {question}
                    """
    deepseek.chat(prompt)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将 PDF 或 Word 文档写入向量库")
    parser.add_argument(
        "document",
        nargs="?",
        default="../test.pdf",
        help="待处理的文档路径，支持 .pdf 和 .docx（默认: ./test.pdf）",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help=f"删除已有的 {CHROMA_COLLECTION} collection，并用指定文档重建",
    )
    args = parser.parse_args()
    main(args.document, rebuild=args.rebuild)
