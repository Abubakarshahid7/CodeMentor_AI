# CodeMentor AI — Programming Help Assistant
**Large Language Models | Complex Computing Project | Department of Artificial Intelligence**

CodeMentor is a local, document-grounded Python programming question-answering assistant. The project uses a real pretrained language model, not hard-coded question answers. It loads documents, builds sentence embeddings in a FAISS index, retrieves relevant passages, constructs a limited prompt, generates with FLAN-T5, shows citations, and declines insufficient evidence.

## Project structure
| File / folder | Purpose |
|---|---|
| app.py | Streamlit chat, documents, settings and evaluation interface |
| explainer.py | Rule-based, line-by-line Python code explanations (code is never run) |
| data_loader.py | PDF, DOCX, TXT, Markdown extraction; cleaning, chunking and source metadata |
| rag_engine.py | SentenceTransformer embeddings, FAISS, prompts, token counting, LLM generation and checks |
| evaluation.py | 20-question benchmark, prompt comparison and CSV output |
| knowledge_base/ | 10 original Python beginner notes |
| tests/questions.json | 15 answerable + 5 out-of-scope questions, gold terms and expected sources |
| outputs/ | Measured evaluation details and summary |
| screenshots/ | Captures of the running Streamlit application |
| flowchart.png / .dot | System flowchart and editable Graphviz source |
| requirements.txt | Python dependencies |

## Installation on Windows (VS Code)
Use Python 3.12 64-bit (3.11 is also generally suitable), 8 GB RAM recommended and several GB free disk space. The first run needs internet to install the packages and download the two public Hugging Face models (~400 MB model weights combined). No paid API or API key is needed.

1. Extract the ZIP. Open the **CodeMentor_AI** folder in VS Code.
2. Open the terminal (Command Prompt or PowerShell).
3. Run commands from the folder containing app.py:

```bat
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL that Streamlit prints (usually http://localhost:8501). On first indexing/question, allow model downloads. Subsequent runs reuse the models from the Hugging Face cache. If a model download times out, retry with an internet connection; do not enter an API key. Optionally use CPU environment variable HF_HUB_DISABLE_XET=1 if a download has Xet-related problems.

For Linux/macOS, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python` (use the usual PyTorch install for macOS).

## Operation
1. The app starts with the bundled Python notes.
2. On **Documents**, upload PDF, DOCX, TXT or MD files (max 10 MB per file); keep existing notes or replace the index. Scanned PDFs need OCR, which is not included.
3. In **Chat**, ask a question. View the answer, citation number, retrieved passage, cosine score, token counts and response time.
On **Explain code**, paste Python code for a line-by-line explanation. It uses Python's parser and fixed rules, not the language model, and never runs the code.
4. Use sidebar controls for zero-shot / few-shot prompting, temperature, maximum generated tokens, retrieval k and evidence threshold.
5. Try an unrelated question: "What is the capital city of Canada?"
6. On **Evaluation**, run the complete 20-question benchmark with each prompt. The benchmark always uses the bundled notes; private uploads are excluded. The interface can export CSV.

## Run the evaluation from terminal
```bat
.\.venv\Scripts\python.exe evaluation.py
```
The benchmark saves 40 responses in outputs/evaluation_details.csv and calculates outputs/evaluation_summary.csv. Identical default settings are used for both prompt modes: temperature 0, max new tokens 64, top-k 3, threshold 0.42. Time is measured after warming the models.

## LLM concepts
- Tokenization: the FLAN-T5 tokenizer counts prompt and output tokens.
- Context window: each prompt is capped at 512 input tokens; the strongest and near-tied passages are included if they fit; lower-ranked passages remain visible as candidates.
- Prompts: the system instruction restricts evidence; zero-shot gives no examples, few-shot includes two.
- Embeddings: all-MiniLM-L6-v2 encodes text into normalized 384-dimensional sentence vectors.
- Vector database: FAISS IndexFlatIP performs cosine-equivalent similarity search over normalized vectors.
- RAG: retrieved content becomes evidence; the model generates using that context.
- Parameters: temperature controls sampling; max_new_tokens limits output length.
- Responsible AI: low similarity, model abstention, and failed lexical/numeric evidence checks trigger refusal. Documents are read as text, never executed. No secrets should be uploaded.

## Evaluation interpretation
Accuracy is automated: in-scope answers must contain a gold concept and cite the expected source; out-of-scope questions must be declined. Retrieval recall@k is the share of in-scope questions with their expected document in the top-k. Refusal accuracy is measured on the five out-of-scope questions. Faithfulness proxy is lexical overlap of the answer with the cited text for non-refused responses. It can miss paraphrases or logically incorrect claims; it is not a human faithfulness score. Guard-rejected outputs count generated answers rejected by the evidence check. Time includes retrieval and generation, excluding cold model loading and download.

## Limitations
FLAN-T5-small is a compact instructional model suitable for a classroom CPU demo, not a coding copilot. It may return short or incorrect answers, refuse valid questions, or fail on unsupported topics. Citation and lexical checks reduce but do not eliminate hallucinations or injection risk. The documents cover beginner Python, not all programming languages. The knowledge-base FAISS index is rebuilt in memory per session. The project should not receive credentials, confidential files or personal data. The 20-question benchmark is a small, task-specific test, not an independent general-purpose measure.

## Measured results (bundled final run)

| Prompt | Overall accuracy | In-scope accuracy | Refusal accuracy | Retrieval recall@3 | Average time |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 75% | 66.7% | 100% | 100% | 0.093 s |
| Few-shot | 65% | 53.3% | 100% | 100% | 0.102 s |

Both prompt modes achieved 100% lexical overlap proxy on non-refused outputs; several answers were still incorrect. Two outputs per mode were rejected by the evidence guard. These are automated results from a small development benchmark, not a general benchmark or proof of no hallucinations. Timing varies with hardware.
