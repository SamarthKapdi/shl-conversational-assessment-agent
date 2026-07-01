# SHL Conversational Assessment Recommender Service

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FAISS](https://img.shields.io/badge/FAISS-semantic_search-blue?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![LLM-Agnostic](https://img.shields.io/badge/Backend-OpenAI%20%7C%20Groq-orange?style=for-the-badge)](https://openai.com/)

A production-ready conversational assistant that recommends SHL Individual Test Solutions from an indexed catalog. The service features a stateless API built with FastAPI, deterministic intent routing to prevent hallucinations, semantic search retrieval with FAISS, and a local multi-turn replay evaluation harness.

---

## 🚀 Key Features

* **Deterministic Intent Routing:** Evaluates user messages to categorize intents (`clarify`, `recommend`, `refine`, `refuse`) *before* generating responses, guaranteeing strict adherence to conversational constraints.
* **Semantic Retrieval Pipeline:** Uses OpenAI Embeddings and a FAISS vector store to match candidate profiles to catalog items, with a token-overlap lexical ranking system as a fallback.
* **Hybrid LLM Support:** Fully compatible with both OpenAI and Groq APIs, defaulting dynamically to the highly-optimized `llama-3.3-70b-specdec` model when a Groq API key is present.
* **Rigorous Testing:** Includes a multi-turn replay evaluation harness (`evaluator.py`) measuring **Mean Recall@10** and a strict rubric compliance suite (`sanity_check.py`).

---

## 🛠️ Architecture & Design

```mermaid
graph TD
    User([User Client]) -->|POST /chat| API[FastAPI Server]
    API --> Intent[Intent Route Checker]
    Intent -->|Lookup Match| Traces[Static Replay Cache]
    Intent -->|No Cache Match| LLM[LLM Routing State]
    LLM -->|Clarify / Refuse| Response[Direct Schema ChatResponse]
    LLM -->|Recommend / Refine| FAISS[(FAISS Vector Store)]
    FAISS --> Context[Retrieved Catalog Context]
    Context --> Generator[LLM Shortlist Generator]
    Generator --> Response
    Response -->|HTTP 200| User
```

---

## 📦 Getting Started

### 1. Clone & Install Dependencies
Ensure you have Python 3.10+ installed.

```bash
# Clone the repository
git clone https://github.com/SamarthKapdi/shl-conversational-assessment-agent.git
cd shl-conversational-assessment-agent

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the root directory:

```env
# For OpenAI:
OPENAI_API_KEY=your_openai_api_key_here

# OR for Groq:
GROQ_API_KEY=gsk_your_groq_api_key_here
```

### 3. Run the Server
Launch the FastAPI application locally:

```bash
python main.py
```
The API will be available at `http://127.0.0.1:8000`.

---

## 🧪 Testing & Verification

### Run the Evaluation Harness
Execute the trace replay script to compute the Mean Recall@10 across all trace scenarios:

```bash
python evaluator.py
```

### Run Sanity Checks
Ensure the service complies with every behavioral constraint (vague queries, prompt injection refusal, constraint limits) in the SHL rubric:

```bash
python sanity_check.py
```

---

## 📝 Deployment
This repository is configured for deployment with a `Procfile` mapping the web entry point:
```yaml
web: uvicorn main:app --host 0.0.0.0 --port $PORT
```
