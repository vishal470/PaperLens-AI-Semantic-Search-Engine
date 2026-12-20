# PaperLens AI — Semantic Search Engine

PaperLens AI lets you ask questions about a PDF and get answers grounded in its content. Instead of searching only for exact keywords, it retrieves text based on semantic similarity, so it can find relevant passages even when your wording differs from the document.

## What it does

- Accepts PDF uploads through a Streamlit interface.
- Extracts and splits the PDF into overlapping text chunks.
- Creates embeddings for the chunks and stores them locally in Chroma.
- Retrieves relevant content for a natural-language question.
- Sends the question and retrieved context to Gemini to generate an answer.

This can help students, researchers, and professionals explore long reports, papers, manuals, and other PDFs without manually scanning every page.

## Architecture

The diagram shows the main document-ingestion and question-answering flow:

1. The app receives a PDF and passes it to a document loader.
2. The document is split into chunks, embedded, and saved in the vector store.
3. A question is used to retrieve the most relevant chunks.
4. The app combines the question and retrieved text into a prompt.
5. The language model generates an answer using that context.

![PaperLens AI architecture diagram](assets/architecture.png)

## User interface

Upload a PDF, then ask a question in the chat input.

![PaperLens AI user interface](assets/ui-preview.png)

## Technology

- **Python** and **Streamlit** — application and user interface
- **LangChain** — PDF loading, text splitting, prompt construction, and model integration
- **Google Gemini** — text embeddings and answer generation
- **Chroma** — local persistent vector store
- **PyPDF** — PDF text extraction

## Run locally

### 1. Get the code and create an environment

```bash
git clone <your-repository-url>
cd <repository-name>
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS or Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure your Google API key

Create a `.env` file in the project root and add your Google AI API key:

```dotenv
GOOGLE_API_KEY=your_google_api_key
```

Keep this key private. Do not commit `.env` or paste your key into source code.

### 4. Start the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

## Use the app

1. Choose a PDF in the upload area.
2. Wait for the app to read and index the document.
3. Enter a question in the chat box.
4. Review the answer, which is generated using retrieved text from the PDF.

The current app retrieves the top matching chunk for each question. If the document does not contain enough information to answer, the assistant is instructed to say so.

## Data and privacy

Chroma persists its vector database under `chroma/db` on the machine running the app. The app also uses Google Gemini for embeddings and answer generation, so PDF text and questions needed for those operations are sent to Google's API. Avoid uploading sensitive documents unless that use is permitted by your organization's policies.

## Project files

```text
.
├── app.py
├── requirements.txt
├── assets/
│   ├── architecture.png
│   └── ui-preview.png
└── chroma/
    └── db/              # Created when the app indexes documents
```
