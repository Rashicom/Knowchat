import streamlit as st
from pathlib import Path
from chat import get_response
from vectordb import drop_collection, create_collection

st.header("Know Chat")

# knowledge base
doc = st.file_uploader(label="Knowledge Base")

# save this file as knowledgebase.pdf
if doc:
    with open("knowledgebase.pdf", "wb") as f:
        f.write(doc.getbuffer())

        # empty current vector database
        drop_collection(name="knowchat")
        create_collection(name="knowchat")
        
        # TODO: save the data to vector database


# if no pdf show error
if not Path("knowledgebase.pdf").exists():
    st.error("knowledge base not found, please upload a pdf file")
    st.stop()
else:
    st.success("Knowledge base found! ask me anything!")

# clear chat button
clear_chat = st.button("Clear Chat")
if clear_chat:
    st.session_state.messages = []

st.divider()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
chat_history = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
    
    # append to chat history
    chat_history.append({
        "role": message["role"],
        "parts": [{"text": message["content"]}]
    })

# React to user input
if prompt := st.chat_input("What is up?"):
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)

    # submit prompt to llm
    chat_history.append({
        "role": "user",
        "parts": [{"text": prompt}]
    })
    resp = get_response(chat_history)


    with st.chat_message("bot"):
        st.markdown(resp)
    
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.session_state.messages.append({"role": "model", "content":resp})
