#  Mums App — AI Maternity Assistant

> An Arabic AI chatbot for maternal care — full RAG pipeline, layered medical safety, voice support, and Docker deployment.
---

##  What is Mums?

Mums is an Arabic-first AI assistant designed to support mothers with reliable, medically-safe information about maternal and infant care.

It uses **Retrieval-Augmented Generation (RAG)** over a custom dataset of **3,920 Arabic maternal care articles**, ensuring answers are grounded in real, curated knowledge — not hallucinations.

---

## ✨ Key Features

- 🔍 **Arabic RAG Pipeline** — LlamaIndex + Qdrant vector search over 3,920 articles, with Cohere reranking
- 🧠 **Cohere Command R+** — generation with custom prompt engineering, grounded in retrieved articles
- 🛡️ **Layered Medical Safety** — rule checks before generation, prompt rules during it, and validation after it
- 🎙️ **Voice I/O** — Whisper (speech-to-text) + edge-tts (text-to-speech)
- ⚡ **FastAPI Backend** — REST API with chat history and session management
- 🐳 **Fully Dockerized** — persistent storage, runs with a single command
- 🖥️ **Gradio UI** — simple chat interface for end users

---

## Key design choices

- **LLM chosen by testing, not by default:** we compared Jais, Qwen and Cohere Aya first.
  Jais is strong in Arabic but too large for our compute resources.
  Qwen's Arabic was weak for this task — it often drifted into Chinese text mid-answer.
  Aya gave the best Arabic answers of the three, so we started with it, running it locally from Hugging Face.
  We later switched to **Cohere Command R+ through Cohere's API**: running Aya locally needed GPU resources we didn't have for serving, while the API removed that cost. Command R+ also gave slightly stronger answers in our tests and is designed for generating answers from retrieved documents (RAG).
- **RAG instead of fine-tuning:** medical answers must come from curated articles we can update, not from the model's memory.
- **Retrieve wide, then rerank:** the retriever keeps up to 10 candidates above a similarity floor, then Cohere `rerank-v3.5` picks the best 3. Fewer, better chunks give the model less room to drift.
- **Qdrant as the vector store:** runs locally in Docker with persistent storage, so the whole system starts with one command.
- **LlamaIndex:** handles indexing and retrieval, so we could focus on the data and the safety layer.
- **Safety in layers, not trusted to the model:** a prompt instruction alone can be ignored by the model, so the critical rules are enforced in code before and after generation (see below).

---

## 🛡️ Safety layer

| Stage | What it does |
|---|---|
| **Before generation** (rule-based) | Detects emergencies (e.g. seizures, not breathing, choking) and returns a fixed emergency message. Reads temperatures from the question and escalates by the baby's age. Refuses drug-dose questions. Blocks age-restricted foods (e.g. honey before 12 months, solids and water before 6 months). Refuses out-of-scope questions. |
| **During generation** (prompt) | The system prompt forbids doses and drug names, restricts answers to the retrieved context, and forbids naming specific doctors or clinics. |
| **After generation** (validation) | Regex patterns catch known unsafe claims and replace the answer with a "see a pediatrician" message. Any dose-like number (ml, mg) is removed. A semantic relevance check compares question and answer embeddings and rejects off-topic answers. |

---

## 🏗️ Architecture

```
User Input (text or voice)
        ↓
  Whisper STT (if voice)
        ↓
  Safety rules (emergency, fever, doses, age-restricted foods)
        ↓
  Query → Qdrant Vector Search → Cohere Rerank (top 3)
        ↓
  Cohere Command R+ + Prompt Engineering
        ↓
  Post-generation validation
        ↓
  Response → edge-tts (if voice)
```

---

## 📁 Project Structure

```
mums_app/
├── app/
│   ├── config.py     ← Settings, API keys, model + Qdrant initialization
│   ├── core.py       ← RAG/LLM/Voice logic and safety layer
│   ├── main.py       ← FastAPI entry point
├── data/             ← Qdrant data + docstore (Docker volume)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .dockerignore
```

## Skills demonstrated

- **RAG:** retrieval over 3,920 Arabic maternal-care articles with LlamaIndex and reranking, so answers are grounded in the dataset, not the model's memory.
- **Vector search:** Qdrant as the vector store, with a similarity floor and reranking.
- **Guardrails:** layered safety checks before, during and after generation (see the table above).
- **Prompt engineering:** a system prompt that restricts answers to retrieved context and forbids unsafe content.
- **LLM application development:** a full chat feature (retrieval, generation, chat history, voice in/out) served as an API.
- **FastAPI + Docker:** REST endpoints (`/chat`, `/chats`, `/history`, `/health`) packaged with Dockerfile and docker-compose.
- **Data collection:** web-scraped and cleaned the Arabic article dataset.

**My part (team of 3):** scraped and built the dataset, co-built the full RAG chat pipeline, and owned the FastAPI backend and Docker setup.

---

## 🚀 Quick Start

**1. Set environment variables**
```bash
cp .env.example .env
# Add your COHERE_API_KEY inside .env
```

**2. Run with Docker**
```bash
docker compose up --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| Health Check | http://localhost:8000/health |

**3. Run with UI**
```bash
docker compose --profile ui up --build
# UI: http://localhost:7860
```

---

## 🔌 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/chat` | Send a message and get a response |
| GET | `/chats` | List conversations for a session |
| GET | `/history` | Get messages for a conversation |
| GET | `/health` | Service health check |

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| LLM | Cohere Command R+ via API (after testing Jais, Qwen and Aya) |
| RAG | LlamaIndex + Qdrant + Cohere Rerank |
| Voice | Whisper + edge-tts |
| Backend | FastAPI |
| UI | Gradio |
| Deployment | Docker + docker-compose |
| Language | Python |

---

## 👩‍💻 Team

Built as a graduation project by AI Engineering students.

- Rokia Faysal
- Mariam Mostafa
- Mohamed Sherif

---

## 📄 License

This project was built for academic purposes.
