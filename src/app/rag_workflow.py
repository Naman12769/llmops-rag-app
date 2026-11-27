from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader,DirectoryLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI,OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from pathlib import Path
from dotenv import load_dotenv
import os

import os
from dotenv import load_dotenv

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

# Initialize Gemini chat model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.2,
    max_tokens=500
)

# Initialize Gemini embedding model
embedder = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=api_key,
    output_dimensionality=1024
)

# load_dotenv()

# # Read the API key from environment
# api_key = os.getenv("OPENROUTER_API_KEY")

# # Initialize the model
# llm = ChatOpenRouter(
#     model="openai/gpt-4o-mini",
#     api_key=api_key,
#     temperature=0.2,
#     max_tokens=500,
# )

# embedder=OpenAIEmbeddings(model="openai/text-embedding-3-small",dimensions=1024,api_key=api_key,base_url="https://openrouter.ai/api/v1")

loader=DirectoryLoader(Path("./cleaned_transcripts/"), glob="*.txt", loader_cls=TextLoader,show_progress=True)

docs=loader.load()

# docs[0].page_content[:20]

chunker=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks=chunker.split_documents(docs)

vs=Chroma.from_documents(chunks, embedder, persist_directory="./saved_embeddings_db")

retriever=vs.as_retriever(search_kwargs={"k": 3})

from typing import TypedDict,Literal
from langgraph.graph import StateGraph,START,END

class RAGState(TypedDict):
    query: str
    retrieved_docs: list[str]
    context: str
    prompt: ChatPromptTemplate
    response: str


def retrieval(state:RAGState)->dict:
    query=state["query"]
    retrieved_docs=retriever.invoke(query)
    state["retrieved_docs"]=[doc.page_content for doc in retrieved_docs]
    state["context"]="\n\n".join(state["retrieved_docs"])
    return {"retrieved_docs":state["retrieved_docs"],"context":state["context"]}

def augmentation(state:RAGState)->dict:
    prompt=ChatPromptTemplate.from_messages([
        ("system","You are a helpful assistant that answers questions based on the context provided."),
        ("user","Answer the following question based on the context below. If the answer is not contained within the text below, say 'I don't know.'\n\nContext:\n{context}\n\nQuestion: {query}")
    ])
    state["prompt"]=prompt
    return {"prompt":state["prompt"]}

def generation(state:RAGState)->dict:
    query=state["query"]
    context=state["context"]
    prompt=state["prompt"]
    rag_chain=prompt | llm | StrOutputParser()
    response=rag_chain.invoke({"query":query,"context":context})
    return {"response":response}

graph_builder=StateGraph(RAGState)
graph_builder.add_node("retrieval",retrieval)
graph_builder.add_node("augmentation",augmentation)
graph_builder.add_node("generation",generation)

graph_builder.add_edge(START,"retrieval")
graph_builder.add_edge("retrieval","augmentation")
graph_builder.add_edge("augmentation","generation")
graph_builder.add_edge("generation",END)

graph=graph_builder.compile()



