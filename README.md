#  Mums App — AI Maternity Assistant

> An Arabic AI chatbot for maternal care — full RAG pipeline, medical safety layer, voice support, and Docker deployment.
---

##  What is Mums?

Mums is an Arabic-first AI assistant designed to support mothers with reliable, medically-safe information about maternal and infant care.

It uses **Retrieval-Augmented Generation (RAG)** over a custom dataset of **3,920 Arabic maternal care articles**, ensuring answers are grounded in real, curated knowledge — not hallucinations.

---

## ✨ Key Features

- 🔍 **Arabic RAG Pipeline** — LlamaIndex + Qdrant vector search over 3,920 articles
- 🧠 **Arabic-native LLM** — Cohere Aya model with custom prompt engineering
- 🛡️ **Medical Safety Layer** — blocks unsafe recommendations for infants automatically
- 🎙️ **Voice I/O** — Whisper (speech-to-text) + edge-tts (text-to-speech)
- ⚡ **FastAPI Backend** — REST API with chat history and session management
- 🐳 **Fully Dockerized** — persistent storage, runs with a single command
- 🖥️ **Gradio UI** — simple chat interface for end users

---

## 🏗️ Architecture

```
User Input (text or voice)
        ↓
  Whisper STT (if voice)
        ↓
  Query → Qdrant Vector Search
        ↓
  Retrieved Arabic Articles (RAG)
        ↓
  Cohere Aya LLM + Prompt Engineering
        ↓
  Safety Filter
        ↓
  Response → edge-tts (if voice)
```

---

## 📁 Project Structure

```
mums_app/
├── app/
│   ├── config.py     ← Settings, API keys, model + Qdrant initialization
│   ├── core.py       ← RAG/LLM/Voice logic
│   ├── main.py       ← FastAPI entry point
├── data/             ← Qdrant data + docstore (Docker volume)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .dockerignore
```

## Skills demonstrated

- **RAG:** retrieval over 3,920 Arabic maternal-care articles with LlamaIndex, so answers are grounded in the dataset, not the model's memory.
- **Vector search:** Qdrant as the vector store for indexing and querying article chunks.
- **Guardrails:** a medical safety layer that checks responses and blocks unsafe infant recommendations before they reach the user.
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
| LLM | Cohere Aya (Arabic-native) |
| RAG | LlamaIndex + Qdrant |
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
