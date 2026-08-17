# Mums App — AI Maternity Assistant

A production-ready Arabic RAG chatbot for maternal care,
converted from notebook to a fully structured Python project
with Docker, FastAPI, and voice I/O.

## Project Structure

mums_app/
├── app/
│   ├── config.py     ← Settings, API keys, model + Qdrant initialization
│   ├── core.py       ← RAG/LLM/Voice logic
│   ├── main.py       ← FastAPI server entry point
├── data/             ← Qdrant data + docstore (mounted as Docker volume)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .dockerignore

## Key Features

- Arabic RAG pipeline using LlamaIndex + Qdrant vector search
- Custom dataset of 3,920 Arabic maternal care articles
- Medical safety rules (blocks unsafe recommendations for infants)
- Voice I/O: Whisper (speech-to-text) + edge-tts (text-to-speech)
- Fully Dockerized: FastAPI backend + Gradio UI
- Persistent storage: data survives container rebuilds

## Quick Start

1. Add your data
mkdir data/ and place your Qdrant + docstore files inside.

2. Set environment variables
cp .env.example .env

3. Run with Docker
docker compose up --build

API: http://localhost:8000
Docs: http://localhost:8000/docs
Health check: http://localhost:8000/health

For UI:
docker compose --profile ui up --build
UI: http://localhost:7860

## API Endpoints

| Method | Path       | Description                        |
|--------|------------|------------------------------------|
| POST   | /chat      | Send a message and get a response  |
| GET    | /chats     | List conversations for a session   |
| GET    | /history   | Get messages for a conversation    |
| GET    | /health    | Service health check               |

## Tech Stack

LlamaIndex · Qdrant · Cohere (Aya) · FastAPI · Docker
Whisper · edge-tts · Python

## Team

Built by a team of 3 AI Engineering students as a graduation project.
- Rokia Faysal 
- mariam mostafa 
- mohamed sherif 