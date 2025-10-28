from pymilvus import MilvusClient, utility
from dotenv import dotenv_values
from pymilvus.exceptions import CollectionNotExistException

config = dotenv_values(".env")

vector_db_client = MilvusClient(
    uri=config.get("VECTOR_DB_URI"),
    db_name=config.get("VECTOR_DB_NAME")
)
collection_name = "knowchat"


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
    
