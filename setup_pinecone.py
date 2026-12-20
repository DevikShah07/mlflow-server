import os
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

pc = Pinecone(
    api_key=os.environ["PINECONE_API_KEY"]
)

index_name = "tracerag"

# Compatible with Pinecone SDK v10
existing_indexes = [
    index.name for index in pc.indexes.list()
]

print("Existing indexes:", existing_indexes)

if index_name not in existing_indexes:

    print("Creating Pinecone index...")

    pc.indexes.create_for_model(
        name=index_name,
        cloud="aws",
        region="us-east-1",
        embed={
            "model": "multilingual-e5-large",
            "field_map": {
                "text": "chunk_text"
            }
        }
    )

    print("Index created successfully!")

else:
    print("Index already exists!")

print(pc.indexes.describe(index_name))