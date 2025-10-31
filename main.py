import streamlit as st
from pathlib import Path
from chat import get_response, create_embeddings
from vectordb import drop_collection, create_collection, chunck_documents, insert_embeddings

st.header("Know Chat")

# knowledge base
doc = st.file_uploader(label="Knowledge Base")

if 'file_saved' not in st.session_state:
    st.session_state.file_saved = False
    
# save this file as knowledgebase.pdf
if doc and not st.session_state.file_saved:
    with open("knowledgebase.pdf", "wb") as f:
        f.write(doc.getbuffer())
        
        # empty current vector database
        print("Clearing VectorDB")
        drop_collection(name="knowchat")
        create_collection(name="knowchat")
        
        # chunk documents
        print("creating chunks ....")
        chunks = chunck_documents(path="knowledgebase.pdf")

        # create embeddings
        print("Creating Embeddings")
        chunk_embeddings = create_embeddings(
            chunks=[chunk.get("content") for chunk in chunks]
        )

        # save the data to vector database
        print("Insert Embeddings to VectorDB")
        insert_embeddings(
            collection_name="knowchat",
            data=[
                {"knowchat_embeddings":chunk_embedding, "content":chunks[i].get("content")}
                for i,chunk_embedding in enumerate(chunk_embeddings)
            ]
        )

        st.session_state.file_saved = True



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
