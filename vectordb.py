from pymilvus import MilvusClient, utility
from dotenv import dotenv_values
from langchain.text_splitter import MarkdownHeaderTextSplitter
from rich import print
from langchain_community.document_loaders import PyPDFLoader
import pymupdf4llm

config = dotenv_values(".env")

vector_db_client = MilvusClient(
    uri=config.get("VECTOR_DB_URI"),
    db_name=config.get("VECTOR_DB_NAME")
)
collection_name = "knowchat"
vector_db_client.load_collection(collection_name)

def drop_collection(name=None):
    vector_db_client.drop_collection(
        collection_name=name,
    )

def create_collection(name=None):
    vector_db_client.create_collection(
        collection_name=name,
        dimension=3072,
        primary_field_name="id",
        auto_id=True,
        metric_type="L2",
        vector_field_name=f"{name}_embeddings",
    )
    

def insert_embeddings(collection_name:str, data:list):
    res = vector_db_client.insert(
        collection_name=collection_name,
        data=data
    )

def vector_search(collection_name:str,embedding:list):
    res = vector_db_client.search(
        collection_name=collection_name,
        anns_field=f"{collection_name}_embeddings",
        data=[embedding],
        limit=6,
        search_params={"metric_type":"L2"},
        output_fields=["id", "content"]
    )
    if len(res) == 0 or len(res[0]) == 0:
        return []
    return [hits.get("entity").get("content") for hits in res[0]]

def chunck_documents(path="knowledgebase.pdf"):
    data = pymupdf4llm.to_markdown(path)
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
    )
    return [{"content":chunk.page_content, "meta_data":chunk.metadata} for chunk in splitter.split_text(data)]