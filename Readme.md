# Function Visualiser – Version 2 (Streamlit)

This is **Version 2** of the Function Visualiser project, built using **Streamlit**.
This version focuses on interactive mathematical visualization along with **AI-assisted explanations**, running primarily in a local development environment.

---

## Project Overview

Function Visualiser (Version 2) is an interactive mathematics application designed to help users understand mathematical functions through real-time graphs, visual exploration, and AI-assisted explanations. Users can visualize functions, observe behavior dynamically, and optionally interact with an AI component for conceptual guidance.

This version represents an intermediate stage of the project and was developed before the full architectural redesign introduced in Version 3.

---

## Technology Stack

* Python
* Streamlit
* Mathematical and plotting libraries (as defined in `requirements.txt`)
* Local AI inference using **Ollama**
* `uv` for fast and reliable dependency management

---

## AI Integration (Important)

This version includes **AI integration** for assisting with mathematical explanations and interactions.

To use the AI features:

* You must have **Ollama** installed and running locally.
* You must download and configure the required AI dependencies.
* The AI-related Python packages are listed separately in the `ai_requirements.txt` file.

Make sure Ollama is running before launching the application if you intend to use AI features.

---

## Prerequisites

Before running the project, ensure that the following are installed on your system:

* Python 3.9 or later
* Git
* Ollama (for AI features)
* PowerShell (on Windows)

---

## Setup Instructions

Follow the steps below to set up and run the project locally.

### 1. Create a virtual environment

```bash
python -m venv .venv
```

### 2. Activate the virtual environment (Windows PowerShell)

```bash
.\.venv\Scripts\Activate.ps1
```

### 3. Update pip and install uv inside the virtual environment

```bash
python -m pip install --upgrade pip
python -m pip install --upgrade uv
```

### 4. Install project dependencies

```bash
uv pip install -r requirements.txt
```

### 5. Install AI-specific dependencies (required for AI features)

```bash
uv pip install -r ai_requirements.txt
```

### 6. Run the Streamlit application

```bash
uv run streamlit run app.py
```

Once started, Streamlit will launch a local development server (usually at `http://localhost:8501`) where the application can be accessed in the browser.

---

## Notes

* AI functionality depends on a **running Ollama instance**.
* If Ollama is not running, the application will still work, but AI features will be unavailable.
* Version 2 is intended for learning, experimentation, and local use only.
* This version is not designed for production-scale deployment.

---

## License and Attribution

Developed by **NAS Team**
This project is open source and intended for educational purposes.