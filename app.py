import os
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI  
from langchain_core.prompts import ChatPromptTemplate




st.set_page_config(
    page_title="PaperLens AI - Semantic Search Engine",
    page_icon="📄",
    layout="centered",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(119, 151, 255, 0.12), transparent 34%),
            #f5f7fc;
        color: #17243b;
    }

    .block-container {
        max-width: 920px;
        padding-top: 2.5rem;
        padding-bottom: 4rem;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    .hero {
        display: flex;
        align-items: center;
        gap: 1.1rem;
        margin: 0.5rem 0 2rem;
    }

    .brand-mark {
        display: grid;
        place-items: center;
        width: 3.5rem;
        height: 3.5rem;
        flex: 0 0 3.5rem;
        border-radius: 1.15rem;
        background: linear-gradient(145deg, #617cf6, #8b5cf6);
        box-shadow: 0 10px 24px rgba(98, 112, 231, 0.25);
        color: white;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: 0.04em;
    }

    .hero-eyebrow {
        margin-bottom: 0.25rem;
        color: #687895;
        font-size: 0.7rem;
        font-weight: 750;
        letter-spacing: 0.16em;
    }

    .hero h1 {
        margin: 0;
        color: #18243a;
        font-size: clamp(2rem, 5vw, 2.7rem);
        font-weight: 780;
        letter-spacing: -0.055em;
        line-height: 1.05;
    }

    .hero h1 span {
        color: #6b68e8;
    }

    .hero-subtitle {
        margin: 0.55rem 0 0;
        color: #66748c;
        font-size: 1rem;
        line-height: 1.6;
    }

    .section-heading {
        margin: 0 0 0.3rem;
        color: #202c42;
        font-size: 1.15rem;
        font-weight: 700;
    }

    .section-copy {
        margin: 0 0 1rem;
        color: #718099;
        font-size: 0.9rem;
    }

    div[data-testid="stFileUploader"] {
        padding: 1rem 1.1rem;
        border: 1px solid #e3e8f2;
        border-radius: 1rem;
        background: rgba(255, 255, 255, 0.86);
        box-shadow: 0 8px 26px rgba(36, 54, 91, 0.06);
    }

    [data-testid="stFileUploader"] label,
    [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] {
        color: #27364f !important;
        font-weight: 700;
    }

    [data-testid="stFileUploaderDropzone"] {
        min-height: 7rem;
        border: 1.5px dashed #aab5ee !important;
        border-radius: 0.85rem !important;
        background: linear-gradient(135deg, #f8f9ff, #eef1ff) !important;
        color: #52617a !important;
    }

    [data-testid="stFileUploaderDropzone"] * {
        color: #52617a !important;
    }

    [data-testid="stFileUploaderDropzone"] button {
        border-color: transparent !important;
        border-radius: 0.65rem !important;
        background: linear-gradient(135deg, #617cf6, #8065ee) !important;
        color: #ffffff !important;
        font-weight: 650;
    }

    [data-testid="stFileUploaderDropzone"] button * {
        background: transparent !important;
        color: #ffffff !important;
    }

    [data-testid="stFileUploaderDropzone"] button:hover {
        background: linear-gradient(135deg, #506be7, #7054df) !important;
    }

    .feature-card {
        min-height: 132px;
        padding: 1.05rem;
        border: 1px solid #e5eaf3;
        border-radius: 1rem;
        background: rgba(255, 255, 255, 0.82);
    }

    .feature-number {
        margin-bottom: 0.75rem;
        color: #716be9;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.12em;
    }

    .feature-title {
        margin-bottom: 0.3rem;
        color: #26344c;
        font-size: 0.92rem;
        font-weight: 700;
    }

    .feature-copy {
        color: #728099;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    .document-status {
        margin: 1.25rem 0 0.6rem;
        padding: 0.85rem 1rem;
        border: 1px solid #dcebe5;
        border-radius: 0.85rem;
        background: #f2faf6;
        color: #28664d;
        font-size: 0.9rem;
    }

    [data-testid="stChatMessage"] {
        margin-bottom: 0.85rem;
        padding: 1rem 1.1rem !important;
        border: 1px solid #e3e8f2 !important;
        border-radius: 1.1rem !important;
        background: #ffffff !important;
        box-shadow: 0 8px 24px rgba(36, 54, 91, 0.055);
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        color: #29364d !important;
        line-height: 1.65;
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p:last-child {
        margin-bottom: 0;
    }

    [data-testid="stChatInput"],
    [data-testid="stChatInput"] div,
    [data-testid="stChatInput"] [data-baseweb="textarea"] {
        border-color: #6840d1 !important;
        border-radius: 1rem !important;
        background-color: #7549e8 !important;
        color: #ffffff !important;
        box-shadow: 0 10px 28px rgba(91, 54, 200, 0.2);
    }

    [data-testid="stChatInput"] textarea {
        border: 0 !important;
        background: transparent !important;
        color: #ffffff !important;
        caret-color: #ffffff;
        -webkit-text-fill-color: #ffffff;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #eee8ff !important;
        opacity: 1;
    }

    [data-testid="stChatInput"] button {
        border: 0 !important;
        border-radius: 0.7rem !important;
        background: linear-gradient(135deg, #5c39c7, #4826ad) !important;
        color: #ffffff !important;
    }

    [data-testid="stChatInput"] button:hover {
        background: linear-gradient(135deg, #4f2fb8, #3d1f99) !important;
    }

    @media (max-width: 640px) {
        .block-container {
            padding-top: 1.5rem;
        }

        .hero {
            align-items: flex-start;
        }

        .brand-mark {
            width: 3rem;
            height: 3rem;
            flex-basis: 3rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="brand-mark">PL</div>
        <div>
            <div class="hero-eyebrow">YOUR DOCUMENTS, IN CONTEXT</div>
            <h1>PaperLens <span>AI</span> - Semantic Search Engine</h1>
            <p class="hero-subtitle">Find the answers in your PDFs. Just ask a question.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-heading">Start with a document</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-copy">Upload a PDF and PaperLens will make it ready for questions.</div>',
    unsafe_allow_html=True,
)
uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"],
    help="Select the PDF you want to search.",
)

if uploaded_file is None:
    feature_columns = st.columns(3)
    feature_cards = [
        ("01", "Ask naturally", "Use your own words to find what matters."),
        ("02", "Search by meaning", "Find relevant passages, not just matching keywords."),
        ("03", "Answers with context", "Get responses grounded in your document."),
    ]
    for column, (number, title, description) in zip(feature_columns, feature_cards):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-number">{number}</div>
                    <div class="feature-title">{title}</div>
                    <div class="feature-copy">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


load_dotenv()


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200,
    add_start_index=True
)

embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


vector_store = Chroma(
    collection_name= "my_docs",
    embedding_function= embedding_model,
    persist_directory= "./chroma/db"
)



llm = ChatGoogleGenerativeAI(model = "gemini-3.5-flash-lite")


if uploaded_file is not None:
    title_name = uploaded_file.name
    try:
        with st.spinner("Reading and indexing your PDF..."):
            with open(title_name, "wb") as f:
                f.write(uploaded_file.getbuffer())

            loader = PyPDFLoader(title_name)
            docs = loader.load()
            chunks = text_splitter.split_documents(docs)
            vector_store.add_documents(chunks)

        retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 1}
        )
        st.markdown(
            f'<div class="document-status"><strong>Ready to explore</strong> &nbsp;·&nbsp; {uploaded_file.name}</div>',
            unsafe_allow_html=True,
        )
        prompt = st.chat_input("Ask a question about your PDF...")

        if prompt:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                docs_retrieved = retriever.invoke(prompt)

                system_prompt = """You're a helpful assistant. Answer the user's question using only the provided document.
                If the document doesn't contain the answer, say you can't answer that.
                """

                prompt_template = ChatPromptTemplate.from_messages(
                    [
                        ("system", system_prompt),
                        ("human", "Question: {question}\n\nDocument:\n{document}")
                    ]
                )


                context = "\n\n".join(
                    doc.page_content for doc in docs_retrieved
                )


                final_prompt = prompt_template.invoke({
                    "question": prompt,
                    "document": context
                })

                result_placeholder = st.empty()
                full_completion = ""
                for chunk in llm.stream(final_prompt):
                    full_completion += chunk.text
                    result_placeholder.write(full_completion)
    except Exception as e:
        st.error(e)
    finally:
        if os.path.exists(title_name):
            os.remove(title_name)

