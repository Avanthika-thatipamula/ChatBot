import streamlit as st
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage

# Load API key
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Initialize model
llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=api_key,
    temperature=0.7
)

# Page config
st.set_page_config(page_title="AI Chatbot", page_icon="🤖")

st.title("AI Chatbot")
st.write("LangChain + OpenAI + Streamlit")

# Initialize memory
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    else:
        with st.chat_message("assistant"):
            st.write(message.content)

# Chat input
user_input = st.chat_input("Ask something...")

if user_input:

    # Show user message
    with st.chat_message("user"):
        st.write(user_input)

    # Save user message
    st.session_state.messages.append(HumanMessage(content=user_input))

    try:
        # Send full chat history to model
        response = llm.invoke(st.session_state.messages)

        # Show assistant response
        with st.chat_message("assistant"):
            st.write(response.content)

        # Save assistant response
        st.session_state.messages.append(AIMessage(content=response.content))

    except Exception as e:
        st.error(f"Error: {e}")