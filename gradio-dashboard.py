import pandas as pd
import numpy as np
import gradio
from dotenv import load_dotenv


from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
import chromadb
import ollama


OLLAMA_EMBEDDING_MODEL = 'nomic-embed-text'


class VectorSearch:
    def __init__(self):
        self.client = chromadb.PersistentClient()
        self.desc_collection = self.client.get_or_create_collection(
            name="descriptions"
        )

    def vector_search(self, query, top_k=10) -> list[str]:
        """
        Perform a vector search for the given query on books description and then returns the
        isbn13 which is prefixed at the beginning of the description. 
        Ex format: "<isbn13> <description>"
        """
        response = ollama.embed(
            model=OLLAMA_EMBEDDING_MODEL,
            input=query
        )

        results = self.desc_collection.query(
            query_embeddings=[response["embeddings"][0]],
            n_results=top_k
        )

        return self._extract_isbn(results)

    def _extract_isbn(self, query_result: chromadb.QueryResult) -> list[str]:
        if not query_result['documents']:
            return []
        documents = query_result['documents'][0]
        return [doc.split(' ')[0] for doc in documents]


def main():
    books = pd.read_csv('books_with_sentiments.csv')
    books['large_thumbnail'] = books['thumbnail'] + "&fife=w800"
    books['large_thumbnail'] = np.where(
        books['large_thumbnail'].isna(),
        'missing_thumbnail.jpg',
        books['large_thumbnail']
    )

    vector_search = VectorSearch()
    recommmended_books_isbns = vector_search.vector_search(
        "example query", top_k=16)
    print(recommmended_books_isbns)


if __name__ == "__main__":
    main()
