# 📚 DSA RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that lets you chat with your DSA (Data Structures & Algorithms) PDF using **Groq** for inference and **Pinecone** for vector storage. Embeddings run fully locally — no embedding API needed.

---

## 🏗️ Architecture

```
PDF → Chunk → Embed (local) → Pinecone
                                  ↓
User Question → Embed → Pinecone Search → Context → Groq (LLaMA 3.3) → Answer
```

---

## ⚙️ Tech Stack

| Purpose         | Tool                          |
|-----------------|-------------------------------|
| PDF Loading     | `@langchain/community`        |
| Text Splitting  | `@langchain/textsplitters`    |
| Embeddings      | `@xenova/transformers` (local)|
| Vector Database | Pinecone                      |
| LLM / Chat      | Groq — `llama-3.3-70b-versatile` |

---

## 🚀 Getting Started

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd RAG
npm install
```

### 2. Set Up Environment Variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=your_index_name_here
```

- **Groq API Key** → [console.groq.com/keys](https://console.groq.com/keys)
- **Pinecone API Key** → [app.pinecone.io](https://app.pinecone.io)

### 3. Create Pinecone Index

In your Pinecone dashboard, create an index with:
- **Dimensions:** `768`
- **Metric:** `cosine`

### 4. Add Your PDF

Place your PDF in the root directory and name it `dsa.pdf` (or update the `PDF_PATH` in `index.js`).

---

## 📖 Usage

### Step 1 — Index the PDF (run once)

```bash
node index.js
```

Expected output:
```
⏳ Loading local embedding model...
✅ Embedding model ready!
📄 Loading PDF...
✅ Loaded 112 page(s) from PDF.
✂️  Splitting documents into chunks...
✅ Created 227 chunks.
🔢 Generating embeddings locally...
✅ Generated 227 embeddings. Dimension: 768
📦 Storing vectors in Pinecone...
✅ Upserted batch 1/5
...
🎉 Indexing complete! All chunks stored in Pinecone.
```

> ⚠️ First run downloads the embedding model (~400MB). It's cached locally after that.

### Step 2 — Chat with your PDF

```bash
node query.js
```

```
⏳ Loading local embedding model...
✅ Embedding model ready!

Ask me anything --> What is a binary search tree?
🤖 A Binary Search Tree (BST) is a node-based binary tree data structure where...
```

---

## 📁 Project Structure

```
RAG/
├── index.js       # Indexes the PDF into Pinecone
├── query.js       # Chat interface with follow-up question support
├── dsa.pdf        # Your DSA book/notes
├── .env           # API keys (never commit this!)
├── .gitignore
└── package.json
```

---

## ✨ Features

- **Local embeddings** — No embedding API key or quota issues
- **Conversation history** — Remembers previous questions in the session
- **Query rewriting** — Follow-up questions are rewritten into standalone queries before searching
- **Batched upserts** — Efficiently stores vectors in Pinecone in batches of 50
- **Source grounding** — Answers are strictly based on the PDF content

---

## 🔒 .gitignore

Make sure your `.env` and PDF are not committed:

```
.env
*.pdf
node_modules/
```

---

## 📦 Dependencies

```json
"@langchain/community": "^1.1.22",
"@langchain/textsplitters": "latest",
"@pinecone-database/pinecone": "latest",
"@xenova/transformers": "latest",
"openai": "latest",
"pdf-parse": "^1.1.1",
"readline-sync": "latest",
"dotenv": "latest"
```