from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
import os
from langchain_community.retrievers import BM25Retriever

# загрузка пдф
file_path = r"C:\Users\Lenovo\Desktop\RAG\RAG_инфа по распорядку и пр.pdf" #заменить позже
loader = PyPDFLoader(file_path)
docs = loader.load()

# разбиение текста на чанки
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
all_texts = []
for doc in docs:
    chunks = text_splitter.split_text(doc.page_content)
    all_texts.extend(chunks)

# создание эмбеддингов
hf_embeddings_model = HuggingFaceEmbeddings(model_name="cointegrated/LaBSE-en-ru", model_kwargs={"device": "cpu"})

# вбд
vector_db = Chroma.from_documents(  # vector_db = вся ВБД целиком
    documents=[Document(page_content=text) for text in all_texts],
    embedding=hf_embeddings_model,  # ✅ исправлено: hf_embeddings_model
    persist_directory="./chroma_db",  # сохраняется на диск
    collection_name="university_docs"  # название коллекции
)

# эмбеддинг для запроса и поиск
my_text = "сколько стипендия у иностранцев троечников?"
retriever = vector_db.as_retriever(search_kwargs={"k": 5})
retriever_results = vector_db.similarity_search_with_score(my_text, k=5)
# # дедупликация
# unique_contexts = []
# seen_texts = set()
# for d, score in retriever_results:
#     text = d.page_content.strip()
#     if text not in seen_texts:
#         unique_contexts.append((d, score))
#         seen_texts.add(text)

context = "\n\n".join(d.page_content for d, score in retriever_results)


# контекст
context = "\n\n".join(
    d.page_content if hasattr(d, 'page_content') else str(d)
    for d, score in retriever_results
)
print("Найденный контекст для запроса:")
print(context, "\n")  # ✅ исправлено: \n вместо /n

# Апи к ИИ
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key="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"  # ключ
)

completion = client.chat.completions.create(
    model="moonshotai/Kimi-K2-Instruct-0905",
    messages=[
        {
            "role": "system",
            "content": "ты - помощник Игорь. используй исключительно контекст для ответа."
        },
        {
            "role": "user",
            "content": f"используя следующий контекст, ответь на вопрос:\n\n{context}\n\nВопрос: {my_text}"
        }
    ],
)

print("Ответ модели:")
print(completion.choices[0].message.content)
