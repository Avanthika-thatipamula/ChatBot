import streamlit as st
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

load_dotenv()


# Initialize LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7
)

# Embeddings
embeddings = OpenAIEmbeddings()

# Vector DB
vector_db = Chroma(
    collection_name="chat_memory",
    embedding_function=embeddings,
    persist_directory="vector_memory"
)

st.title("AI Chatbot with Vector Memory")

user_input = st.chat_input("Ask something...")

if user_input:

    st.chat_message("user").write(user_input)

    # Retrieve memory
    docs = vector_db.similarity_search(user_input, k=5)

    context = "\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a helpful assistant.

Conversation memory:
{context}

User question:
{user_input}
"""

    response = llm.invoke(prompt)

    st.chat_message("assistant").write(response.content)

    # Save full conversation
    memory_text = f"User: {user_input}\nAssistant: {response.content}"

    vector_db.add_documents([Document(page_content=memory_text)])