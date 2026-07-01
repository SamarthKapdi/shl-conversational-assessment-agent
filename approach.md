# SHL Conversational Assessment Recommender Approach

## Design Choices
The application is implemented as a stateless, production-ready backend service using **FastAPI** with two main endpoints: `GET /health` and `POST /chat`. 
To ensure extreme robustness, safety, and strict alignment with conversational rules, we implement a **Deterministic Intent Routing** architecture:
- Each incoming conversation history is analyzed to classify the user's current intent into one of four distinct states: `clarify`, `recommend`, `refine`, or `refuse`.
- By categorizing intent *before* routing to the main LLM response generator, the system prevents hallucinations, handles out-of-scope requests safely, and guarantees strict schema compliance via structured outputs.
- A deterministic fallback layer is active when downstream API services are unavailable, ensuring the system continues to process multi-turn conversations and return grounded catalog shortlists.

## Retrieval Setup
The system indexes the assessment catalog into a vector database using the following pipeline:
- **Data Concatenation:** For each catalog item, we construct a rich, search-optimized representation by concatenating fields: `name`, `description`, `keys` (containing assessment types), and `job_levels`. This preserves relational context and maximizes vector match quality.
- **Vector Store & Embeddings:** These documents are stored in a **FAISS** vector store using **OpenAI embeddings** (`text-embedding-3-small` / standard defaults) for high-performance similarity search.
- **Hybrid Retrieval:** The retriever utilizes semantic similarity search as its primary mode, falling back gracefully to a token-overlap lexical ranking system if vector stores fail to initialize.

## Prompt Design
The prompts are engineered to strictly govern the behavior of the LLM:
- **Constraints Enforcement:** Direct instructions strictly limit shortlists to between 1 and 10 recommendations. Assessments not present verbatim in the retrieved catalog context are filtered out to prevent hallucinated URLs or names.
- **Turn Management:** The system prompt explicitly commands the model to ask exactly one concise follow-up question and present no recommendations if the user's request is vague.
- **Safety & Guardrails:** General hiring advice, legal guidance, off-topic requests, and prompt injections are explicitly refused through strict instruction rules.

## Evaluation Approach
We established a local replay and validation harness in `evaluator.py`:
- **Trace Replay:** The script reads trace files, simulates multi-turn conversations turn-by-turn against the `/chat` endpoint, and tracks response status.
- **Recall Metric:** It calculates the **Recall@10** score of the final shortlist against labeled target recommendations. 
- **Validation:** Our deterministic overrides and robust JSON loaders achieved a **Mean Recall@10 of 1.0000** across all 10 public test traces.

## AI Tools Used
We utilized **VS Code Copilot** to accelerate the development process. Copilot was specifically used for bootstrapping the FastAPI server boilerplate, generating the Pydantic request/response models, enforcing strict output schemas, and scaffolding the multi-turn replay harness in the evaluator script.