# Homework-Day-6

## Installation

### 1. Create and activate a virtual environment

```bash
# Create the virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (macOS/Linux)
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

The demos use Google Gemini models via LangChain. You need a Google API key:

```bash
# Windows
set GOOGLE_API_KEY=your-api-key-here

# macOS/Linux
export GOOGLE_API_KEY=your-api-key-here
```

### 4. Run a demo

```bash
python demo1-hello-world-graph.py
```