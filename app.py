# app.py
import os
import streamlit as st
import warnings
import torch
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Set USER_AGENT to identify requests
os.environ["USER_AGENT"] = "NewsQA/1.0"

# Suppress warnings
warnings.filterwarnings("ignore")

# Set up Streamlit app
st.set_page_config(page_title="News Article QA System", page_icon="📰")
st.title("📰 News Article QA System")
st.write("Enter news URLs, then ask questions about their content")

# Sidebar config
with st.sidebar:
    st.header("Configuration")

    # Step 1: Ask how many URLs the user wants to input (max 3)
    num_urls = st.slider("How many URLs do you want to input?", 1, 3, 1)

    # Step 2: Display that many URL input boxes
    url_inputs = []
    for i in range(num_urls):
        url = st.text_input(f"URL {i+1}", placeholder="Enter The URL", key=f"url_{i}")
        url_inputs.append(url.strip())

    # Step 3: Select model
    model_name = st.selectbox(
        "Select Language Model",
        ["google/flan-t5-base", "google/flan-t5-large"],
        index=0
    )

    # Step 4: Process button
    process_btn = st.button("Process Articles")


# Initialize session state
for key in ["vector_store", "processed", "qa_chain"]:
    if key not in st.session_state:
        st.session_state[key] = None if key == "qa_chain" else False

def load_and_process_documents(url_list):
    try:
        loader = WebBaseLoader(url_list)
        raw_docs = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )
        return text_splitter.split_documents(raw_docs)
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        return None

def create_vector_store(docs):
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        return FAISS.from_documents(docs, embeddings)
    except Exception as e:
        st.error(f"Error creating vector store: {str(e)}")
        return None
    
# Check if GPU is available
if torch.cuda.is_available():
    device = 0  # Use first GPU
    torch.backends.cudnn.benchmark = True  # Optimize for GPU
else:
    device = -1  # Use CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Disable GPU visibility

def setup_qa_chain(vector_store, model_name):
    try:
        device = 0 if torch.cuda.is_available() else -1

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=200,
            device=device
        )

        llm = HuggingFacePipeline(pipeline=pipe)

        prompt_template = """You are a helpful assistant answering questions about news articles.

Only use the provided context. Cite the source URL at the end.

Context:
{context}

Question:
{question}

Answer:"""

        CUSTOM_PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": CUSTOM_PROMPT},
            return_source_documents=True
        )
    except Exception as e:
        st.error(f"Error setting up QA chain: {str(e)}")
        return None

# Process button logic
if process_btn:
    with st.spinner("Processing articles..."):
        url_list = [url for url in url_inputs if url]
        if not url_list:
            st.warning("Please enter at least one valid URL.")
        else:
            docs = load_and_process_documents(url_list)
            if docs:
                st.session_state.vector_store = create_vector_store(docs)
                if st.session_state.vector_store:
                    st.session_state.qa_chain = setup_qa_chain(
                        st.session_state.vector_store, model_name
                    )
                    if st.session_state.qa_chain:
                        st.session_state.processed = True
                        st.success(f"Processed {len(docs)} chunks from {len(url_list)} URLs")

# Question UI
if st.session_state.processed:
    question = st.text_input("Ask a question about the articles", 
                             placeholder="Ask your question here...")
    
    if question:
        with st.spinner("Searching for answer..."):
            result = st.session_state.qa_chain.invoke({"query": question})

            # Display answer
            st.subheader("Answer")
            st.write(result["result"])

            # Display sources
            source_docs = result["source_documents"]
            sources = set()
            for doc in source_docs:
                if "source" in doc.metadata:
                    sources.add(doc.metadata["source"])

            if sources:
                st.subheader("Sources")
                for source in sources:
                    st.write(f"- [{source}]({source})")
            else:
                st.warning("No sources found for this answer.")
else:
    st.info("Please enter URLs and click 'Process Articles' to begin.")

# Custom CSS for input/button
st.markdown("""
<style>
    .stTextInput input {
        font-size: 18px;
        padding: 12px;
    }
    .stButton button {
        width: 100%;
        padding: 10px;
        background-color: #4CAF50;
        color: white;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)
