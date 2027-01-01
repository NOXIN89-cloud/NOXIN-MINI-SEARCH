
# NOXIN MINI SEARCH v0.3

A lightweight local AI-powered document search application built with Python.

## About

NOXIN MINI SEARCH is an experimental project that searches local text documents, retrieves relevant paragraphs, and uses a locally running AI model to generate answers based on the retrieved information.

The project was created as a learning exercise to explore document retrieval, AI integration, and retrieval-augmented generation (RAG).

## Features

- Loads and searches local TXT documents.
- Retrieves relevant paragraphs using keyword matching.
- Calculates keyword relevance scores.
- Filters insufficient evidence.
- Uses a local Qwen 2.5 0.5B model.
- Connects to the model through llama.cpp.
- Generates answers using retrieved document evidence.
- Displays retrieved sources alongside answers.
- Includes a simple graphical interface built with Tkinter.

## Technologies

- Python
- Tkinter
- llama.cpp
- Qwen 2.5 0.5B
- JSON and HTTP API communication

## Project Structure

```text
NOXIN_MINI_SEARCH/
├── main.py
├── README.md
└── documents/
    └── bikes.txt
```

## Requirements

- Python 3
- llama.cpp server
- Qwen 2.5 0.5B GGUF model

## How It Works

1. The application loads local text documents.
2. A user enters a question.
3. The search system finds paragraphs containing relevant keywords.
4. Retrieved paragraphs are sent to the local AI model.
5. The model generates an answer using the supplied evidence.
6. The application displays the answer and its sources.

## Current Limitations

- Retrieval uses keyword matching rather than semantic search.
- Keyword relevance is not the same as answer accuracy.
- AI-generated answers may contain unsupported information.
- Only TXT documents are currently supported.
- Performance depends on the computer's hardware.

## Future Improvements

- Build an evaluation dataset.
- Improve retrieval quality.
- Test answer accuracy.
- Explore semantic search and embeddings.
- Improve evidence verification.

## Project Status

Experimental prototype — Version 0.3.

## Author

Mickey  
NOXIN Project
