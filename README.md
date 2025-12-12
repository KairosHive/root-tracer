# Root Tracer - Etymology Visualization Tool

**Root Tracer** is a standalone web application that visualizes the etymological roots of words in your text. It uses LLMs to trace words back to their Latin, Greek, Germanic, or Proto-Indo-European (PIE) origins and creates an interactive D3.js graph showing the connections between words and their roots.

## Features

- 🌳 **Deep Root Tracing**: Trace words to PIE, Ancient Greek, or Proto-Germanic origins
- 🔗 **Amphibian Discovery**: Find words that bridge multiple etymological roots
- 🎨 **Interactive Visualization**: D3.js-powered graph with drag, zoom, and tooltips
- 🤖 **Multiple LLM Support**: Works with Gemini, Ollama, or HuggingFace models
- 🌍 **Multi-language**: Automatically detects text language and suggests related words in the same language

## Screenshot

The tool displays:
- **Root nodes** (colored by language family)
- **Words from your text** (connected to their roots)
- **Cousin words** (related words sharing the same root)
- **Amphibian words** (words bridging multiple roots)

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Setup

1. **Clone or copy this folder** to your desired location

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your API key** (for Gemini support):
   
   Create a `.env` file in the root_tracer directory:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
   
   Or use `GOOGLE_API_KEY` instead if you prefer.
   
   Get a free API key at: https://makersuite.google.com/app/apikey

### Optional: Local LLM Support

#### Ollama (Recommended for offline use)

1. Install Ollama from: https://ollama.ai
2. Pull a model: `ollama pull llama3`
3. Select "Ollama" in the LLM Mode dropdown

#### HuggingFace Transformers

1. Uncomment the transformers and torch lines in `requirements.txt`
2. Run: `pip install transformers torch`
3. Select "HuggingFace" in the LLM Mode dropdown

## Usage

### Starting the Server

Run the following command in the root_tracer directory:

```bash
python server.py
```

The server will start on `http://127.0.0.1:8080`

### Using the Interface

1. **Enter your text** in the text area
2. **Choose your settings**:
   - **Depth**: 
     - "Standard" - Latin, Greek, Germanic roots (more recognizable)
     - "Deep Roots" - PIE, Proto-Germanic (more ancestral)
   - **LLM Mode**: Choose your preferred language model
3. **Click "Trace Roots"** to generate the visualization
4. **Interact with the graph**:
   - Hover over nodes to see details
   - Drag nodes to rearrange
   - Zoom and pan with mouse/trackpad
5. **Find Amphibians** (optional):
   - After tracing roots, click "Find Amphibians"
   - Discovers words that connect multiple roots

### Legend

- 🔴 **Red** - Latin roots
- 🔵 **Blue** - Greek roots
- 🟢 **Green** - Germanic roots
- 🟣 **Purple** - Proto-Indo-European (PIE) roots
- 🟠 **Orange** - French roots
- 🟡 **Yellow** - English roots

### Node Types

- **Large circles** - Root words (etymological origins)
- **Medium circles** - Words from your input text
- **Small circles** - Cousin words (related vocabulary)
- **Teal circles** - Amphibian words (bridging multiple roots)

## File Structure

```
root_tracer/
├── server.py              # FastAPI backend server
├── llm_utils.py          # LLM integration functions
├── requirements.txt      # Python dependencies
├── .env                  # API keys (create this)
├── README.md            # This file
└── static/
    └── index.html       # Frontend interface
```

## Customization

### Changing the Port

Edit `server.py` and modify the `port` parameter in the `uvicorn.run()` call:

```python
uvicorn.run(
    app,
    host="127.0.0.1",
    port=8080,  # Change this
    log_level="info"
)
```

### Using Different Models

#### Ollama
Edit the model name in the LLM mode selection or modify the default in `llm_utils.py`:
```python
model = model_name or "llama3"  # Change to "mistral", "gemma", etc.
```

#### Gemini
The default model is `gemini-2.0-flash-exp`. To use a different model, edit `llm_utils.py`:
```python
model = genai.GenerativeModel(
    "gemini-2.0-flash-exp",  # Change this
    generation_config={"response_mime_type": "application/json"}
)
```

## Troubleshooting

### "No API key found"
- Make sure you created a `.env` file with `GEMINI_API_KEY=your_key`
- The `.env` file must be in the same directory as `server.py`

### "Ollama connection failed"
- Make sure Ollama is running: `ollama serve`
- Check that you've pulled a model: `ollama pull llama3`

### "Port already in use"
- Change the port in `server.py` to a different number (e.g., 8081)
- Or stop the other application using port 8080

### Visualization not loading
- Check the browser console (F12) for JavaScript errors
- Make sure D3.js is loading (check your internet connection)
- Try refreshing the page

## API Endpoints

If you want to use the API programmatically:

### POST /api/trace_roots
```json
{
  "text": "Your text here",
  "llm_mode": "gemini",
  "depth": "deep"
}
```

### POST /api/find_amphibians
```json
{
  "roots": ["root1", "root2", "root3"],
  "text_context": "Original text",
  "llm_mode": "gemini"
}
```

## Credits

- **D3.js** - Data visualization library
- **FastAPI** - Web framework
- **Tailwind CSS** - Styling framework
- **Gemini/Ollama/HuggingFace** - LLM providers

## License

This is a standalone tool extracted from the Rainwords project. Use freely for personal or educational purposes.

## Contributing

Since this is a standalone copy, modifications are encouraged! Feel free to:
- Add new visualization styles
- Support additional LLM providers
- Enhance the etymological analysis
- Improve the UI/UX

---

**Enjoy exploring the deep roots of language! 🌳**
