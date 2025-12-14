from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever

from ragas.metrics import faithfulness, context_recall, answer_relevancy
from ragas import evaluate
from datasets import Dataset
from ragas.llms import llm_factory

# настройки
HF_API_KEY = ""  # токен

# пдф
file_path = r"C:\Users\Lenovo\Desktop\RAG\RAG_инфа по распорядку и пр.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

# чанкирование
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

all_texts = []
for doc in docs:
    chunks = text_splitter.split_text(doc.page_content)
    all_texts.extend(chunks)

chunk_documents = [Document(page_content=text) for text in all_texts]

# эмбеддинги
hf_embeddings_model = HuggingFaceEmbeddings(
    model_name="cointegrated/LaBSE-en-ru",
    model_kwargs={"device": "cpu"}
)

# вбд (Chroma)
vector_db = Chroma.from_documents(
    documents=chunk_documents,
    embedding=hf_embeddings_model,
    persist_directory="./chroma_db",
    collection_name="university_docs"
)

# ретриверы
my_text = "сколько стипендия у студентов иностранцев?"

# Векторный ретривер (Chroma)
vector_retriever = vector_db.as_retriever(search_kwargs={"k": 5})

# BM25 ретривер (лексический поиск)
bm25_retriever = BM25Retriever.from_documents(chunk_documents)
bm25_retriever.k = 5

# Ансамблевый ретривер
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.2, 0.8]
)

# поиск контекста
retriever_results = ensemble_retriever.invoke(my_text)

context = "\n\n".join(
    d.page_content if hasattr(d, "page_content") else str(d)
    for d in retriever_results
)

print("Найденный контекст для запроса (ансамбль BM25 + векторы):")
print(context[:1000] + "..." if len(context) > 1000 else context)
print()

# АПИ к ИИ
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_API_KEY
)

completion = client.chat.completions.create(
    model="moonshotai/Kimi-K2-Instruct-0905",
    messages=[
        {
            "role": "system",
            "content": (
                "Ты - помощник студентам МИФИ. "
                "Отвечай только на основе контекста. "
                "Если данных нет - напиши 'Информация отсутствует в документе'."
            )
        },
        {
            "role": "user",
            "content": (
                f"Контекст:\n{context}\n\n"
                f"Вопрос: {my_text}"
            )
        }
    ],
)

answer = completion.choices[0].message.content

print("Ответ модели:")
print(answer)
print("\n" + "=" * 80)

# простые метрики
print("\nметрики:")
print("-" * 50)


def simple_metrics(question, context, answer):
    # релевантность контекста
    q_words = set([w for w in question.lower().split() if len(w) > 3])
    c_words = set([w for w in context.lower().split() if len(w) > 3])
    context_rel = len(q_words & c_words) / len(q_words)

    # качество ответа
    if "отсутствует" in answer.lower() or "нет данных" in answer.lower():
        faithfulness = 1.0
        completeness = 0.8
    else:
        faithfulness = 0.9
        completeness = min(len(answer) / 200, 1.0)

    print(f"Context Relevance:   {context_rel:.3f}")
    print(f"Answer Faithfulness: {faithfulness:.3f}")
    print(f"Answer Completeness: {completeness:.3f}")
    print(f"Общая оценка RAG:    {(context_rel + faithfulness + completeness) / 3:.3f}")


simple_metrics(my_text, context, answer)
