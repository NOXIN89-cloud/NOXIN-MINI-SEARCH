
import tkinter as tk
from pathlib import Path
import re
import json
import urllib.request
import urllib.error
import threading
import queue

APP_NAME = "NOXIN MINI SEARCH v0.3"

BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "documents"

MODEL_URL = "http://127.0.0.1:8080/v1/chat/completions"

STOP_WORDS = {
    "the", "and", "for", "are", "was", "were",
    "you", "your", "this", "that", "with", "from",
    "what", "how", "why", "can", "does", "into",
    "is", "it", "of", "to", "in", "on", "a", "an"
}

KEYWORD_RELEVANCE_THRESHOLD = 0.35
MIN_EVIDENCE_WORDS = 5
MAX_TOKENS = 180

result_queue = queue.Queue()
search_running = False


# ---------- DOCUMENT LOADING ----------

def load_documents():
    DOCS_DIR.mkdir(exist_ok=True)
    documents = []

    for path in DOCS_DIR.glob("*.txt"):
        try:
            content = path.read_text(encoding="utf-8")
            if content.strip():
                documents.append((path.name, content))
        except OSError:
            continue

    return documents


# ---------- TOKENIZING ----------

def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOP_WORDS]


def split_paragraphs(text):
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


# ---------- SCORING ----------

def score_paragraph(query_words, paragraph):
    paragraph_words = tokenize(paragraph)

    if not query_words or not paragraph_words:
        return 0

    paragraph_counts = {}

    for word in paragraph_words:
        paragraph_counts[word] = paragraph_counts.get(word, 0) + 1

    score = 0

    for word in query_words:
        if word in paragraph_counts:
            score += 1 + min(paragraph_counts[word] - 1, 2) * 0.2

    # Keep relevance between 0 and 100%.
    return round(min(score / len(query_words), 1.0), 3)


# ---------- SEARCH ----------

def search(query, documents, top_n=3):
    query_words = set(tokenize(query))

    if not query_words:
        return []

    results = []

    for filename, content in documents:
        for paragraph in split_paragraphs(content):

            # Reject weak evidence.
            if len(tokenize(paragraph)) < MIN_EVIDENCE_WORDS:
                continue

            relevance = score_paragraph(
                query_words, paragraph
            )

            if relevance > 0:
                results.append(
                    (relevance, filename, paragraph)
                )

    results.sort(
        key=lambda item: (
            item[0], item[1], item[2]
        ),
        reverse=True
    )

    return results[:top_n]


# ---------- EVIDENCE CHECK ----------

def evidence_is_sufficient(results):
    if not results:
        return False

    return (
        results[0][0] >= KEYWORD_RELEVANCE_THRESHOLD
    )


# ---------- QWEN CONNECTION ----------

def generate_ai_answer(query, results):

    evidence = []

    for i, (score, filename, paragraph) in enumerate(results, 1):

        # Keep the prompt small for the 1024-token context.
        short_paragraph = paragraph[:500]

        evidence.append(
            f"[{i}] Source: {filename}\n"
            f"Keyword relevance: {score:.0%}\n"
            f"Evidence: {short_paragraph}"
        )

    evidence_text = "\n\n".join(evidence)

    prompt = f"""
You are NOXIN, an evidence-based document assistant.

Answer the user's question using ONLY the supplied evidence.

Rules:
1. Do not invent facts.
2. If the evidence does not answer the question,
   say that the documents do not provide enough information.
3. Keep your answer clear and concise.
4. Add source references like [1] or [2] to factual claims.
5. Do not claim that something is true unless the evidence supports it.

USER QUESTION:
{query}

RETRIEVED EVIDENCE:
{evidence_text}

YOUR ANSWER:
"""

    payload = {
        "model": "qwen",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.2,
        "max_tokens": MAX_TOKENS,
        "stream": False
    }

    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        MODEL_URL,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    try:
        with urllib.request.urlopen(
            request, timeout=90
        ) as response:

            result = json.loads(
                response.read().decode("utf-8")
            )

        generated = (
            result["choices"][0]["message"]["content"]
            .strip()
        )

        if not generated:
            raise ValueError("Qwen returned an empty answer.")

        return generated

    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Could not connect to Qwen.\n"
            f"Check whether llama-server is running.\n\n"
            f"Details: {error}"
        )

    except (KeyError, IndexError, ValueError) as error:
        raise RuntimeError(
            f"Invalid response from Qwen: {error}"
        )


# ---------- FORMAT RESULTS ----------

def format_results(query, results):

    output = "NOXIN ANSWER\n"
    output += "=" * 55 + "\n\n"

    try:
        generated = generate_ai_answer(query, results)
        output += generated + "\n\n"

    except RuntimeError as error:
        output += (
            "AI GENERATION UNAVAILABLE\n"
            f"{error}\n\n"
        )

    output += "\n"
    output += "RETRIEVED EVIDENCE\n"
    output += "=" * 55 + "\n\n"

    for i, (score, filename, paragraph) in enumerate(
        results, 1
    ):

        output += (
            f"[{i}] SOURCE: {filename}\n"
            f"KEYWORD RELEVANCE: {score:.0%}\n"
            f"{paragraph}\n"
            + "-" * 55 + "\n\n"
        )

    return output


# ---------- BACKGROUND WORKER ----------

def search_worker(query):

    try:
        documents = load_documents()

        if not documents:
            result_queue.put(
                "No documents found.\n"
                "Add .txt files to the documents folder."
            )
            return

        results = search(query, documents)

        if not evidence_is_sufficient(results):
            result_queue.put(
                "I couldn't find enough relevant evidence "
                "in the available documents.\n\n"
                "Try another question."
            )
            return

        result_queue.put(
            format_results(query, results)
        )

    except Exception as error:
        result_queue.put(
            f"Search error: {error}"
        )


# ---------- GUI FUNCTIONS ----------

def finish_search():

    global search_running

    try:
        result = result_queue.get_nowait()

    except queue.Empty:
        if search_running:
            root.after(100, finish_search)
        return

    results_box.config(state="normal")
    results_box.delete("1.0", tk.END)
    results_box.insert(tk.END, result)
    results_box.config(state="disabled")

    search_button.config(
        state="normal",
        text="SEARCH"
    )

    status_label.config(
        text="Ready",
        fg="#9bdbac"
    )

    search_running = False


def run_search():

    global search_running

    if search_running:
        return

    query = search_entry.get().strip()

    results_box.config(state="normal")
    results_box.delete("1.0", tk.END)

    if not query:
        results_box.insert(
            tk.END, "Enter something to search for."
        )
        results_box.config(state="disabled")
        return

    results_box.insert(
        tk.END,
        "Searching documents and generating an answer...\n\n"
        "Qwen may take a little time on this PC."
    )

    results_box.config(state="disabled")

    search_running = True

    search_button.config(
        state="disabled",
        text="WORKING..."
    )

    status_label.config(
        text="Searching + generating",
        fg="#c9a7ff"
    )

    threading.Thread(
        target=search_worker,
        args=(query,),
        daemon=True
    ).start()

    root.after(100, finish_search)


# ---------- GUI ----------

root = tk.Tk()

root.title(APP_NAME)
root.geometry("780x600")
root.configure(bg="#171323")

title = tk.Label(
    root,
    text=APP_NAME,
    font=("Segoe UI", 20, "bold"),
    fg="#c9a7ff",
    bg="#171323"
)
title.pack(pady=(20, 5))

subtitle = tk.Label(
    root,
    text="Local AI + evidence-based document search.",
    font=("Segoe UI", 10),
    fg="#b8afc9",
    bg="#171323"
)
subtitle.pack(pady=(0, 15))

search_frame = tk.Frame(
    root,
    bg="#171323"
)
search_frame.pack(
    fill="x",
    padx=25
)

search_entry = tk.Entry(
    search_frame,
    font=("Segoe UI", 12),
    bg="#292238",
    fg="white",
    insertbackground="white",
    relief="flat"
)

search_entry.pack(
    side="left",
    fill="x",
    expand=True,
    ipady=10
)

search_entry.bind(
    "<Return>",
    lambda event: run_search()
)

search_button = tk.Button(
    search_frame,
    text="SEARCH",
    command=run_search,
    bg="#8052c7",
    fg="white",
    activebackground="#986ce0",
    relief="flat",
    font=("Segoe UI", 10, "bold"),
    padx=20
)

search_button.pack(
    side="left",
    padx=(10, 0),
    ipady=7
)

status_label = tk.Label(
    root,
    text="Ready",
    font=("Segoe UI", 9),
    fg="#9bdbac",
    bg="#171323"
)

status_label.pack(
    anchor="w",
    padx=27,
    pady=(10, 0)
)

results_box = tk.Text(
    root,
    wrap="word",
    font=("Consolas", 10),
    bg="#211b2d",
    fg="#eee8fa",
    insertbackground="white",
    relief="flat",
    padx=15,
    pady=15
)

results_box.pack(
    fill="both",
    expand=True,
    padx=25,
    pady=15
)

results_box.insert(
    tk.END,
    "Welcome to NOXIN MINI SEARCH v0.3.\n\n"
    "Local Qwen integration enabled.\n\n"
    "Add .txt files to the documents folder, "
    "then enter a question."
)

results_box.config(state="disabled")

footer = tk.Label(
    root,
    text="NOXIN • LOCAL AI • EVIDENCE-BASED SEARCH • v0.3",
    font=("Segoe UI", 8),
    fg="#827694",
    bg="#171323"
)

footer.pack(pady=(0, 12))

root.mainloop()
