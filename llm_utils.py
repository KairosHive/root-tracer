"""
LLM utility functions for root tracing and amphibian finding.
Supports Ollama, Gemini, and HuggingFace models.
"""

import os
import json
import requests
from typing import List

# Try importing google.generativeai, but don't fail if missing
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

# Try importing transformers, but don't fail if missing
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


def _call_ollama_dict(prompt: str, model: str) -> dict:
    """Call Ollama and parse JSON response."""
    url = "http://localhost:11434/api/generate"
    data = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json"
    }
    
    try:
        response = requests.post(url, json=data, timeout=120)
        if response.status_code == 200:
            result = response.json()
            text = result.get("response", "")
            return json.loads(text)
        else:
            print(f"Ollama error: {response.status_code}")
            return {}
    except Exception as e:
        print(f"Ollama call failed: {e}")
        return {}


def _call_huggingface_dict(prompt: str, model: str) -> dict:
    """Call HuggingFace model and parse JSON response."""
    if not HAS_TRANSFORMERS:
        print("transformers not installed")
        return {}
    
    try:
        generator = pipeline("text-generation", model=model, max_new_tokens=1000)
        result = generator(prompt, max_new_tokens=1000, do_sample=True, temperature=0.7)
        text = result[0]["generated_text"]
        
        # Extract JSON from response
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start != -1 and json_end > json_start:
            json_text = text[json_start:json_end]
            return json.loads(json_text)
        return {}
    except Exception as e:
        print(f"HuggingFace call failed: {e}")
        return {}


def _call_gemini_dict(prompt: str, api_key: str) -> dict:
    """Call Gemini and parse JSON response."""
    if not HAS_GEMINI:
        print("google-generativeai not installed")
        return {}
    
    if not api_key:
        print("No Gemini API key provided")
        return {}
    
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            "gemini-2.0-flash-exp",
            generation_config={"response_mime_type": "application/json"}
        )
        response = model.generate_content(prompt)
        return json.loads(response.text)
    except Exception as e:
        print(f"Gemini error: {e}")
        return {}


def trace_roots_with_llm(
    text: str,
    depth: str = "deep",
    mode: str = "ollama",
    model_name: str = None,
    api_key: str = None
) -> dict:
    """
    Analyzes the text to find common etymological roots.
    
    Args:
        text: The text to analyze
        depth: "deep" for PIE/Greek roots, "standard" for Latin/Germanic
        mode: "ollama", "huggingface", or "gemini"
        model_name: Specific model name (optional)
        api_key: API key for Gemini
    
    Returns:
        Dict with 'roots' list containing etymological data
    """
    if not text or len(text.strip()) < 5:
        return {"roots": []}

    lang_instruction = f"""
Language Instruction:
Detect the language of the text: "{text[:200]}...".
Ensure that the 'cousins' (related words) you suggest are IN THAT SAME LANGUAGE.
"""

    if depth == "multi-layer":
        prompt = f"""
You are an expert etymologist specializing in ALL world language families and temporal etymology layers.
Analyze the following text and identify etymological roots in MULTIPLE LAYERS.

IMPORTANT: For EACH root, you MUST provide:
- in_poem: words from the input text that use this root
- cousins: 3-6 related/cognate words in the SAME language that share this root (e.g., for Latin 'memor': remember, memorable, memorial, commemorate)

Text: "{text}"
{lang_instruction}

CRITICAL RULES:
1. DETECT THE LANGUAGE FAMILY - Look at morphology, phonology, and vocabulary to identify which family the text belongs to
2. DO NOT use the modern word itself as the first layer root
3. EVERY root MUST have at least 2 levels (first layer + deeper_roots)
4. RECOGNIZE ALL MAJOR LANGUAGE FAMILIES:

INDO-EUROPEAN:
   - SLAVIC: Proto-Slavic, Old Church Slavonic, East/West/South Slavic branches
   - GERMANIC: Proto-Germanic, Old Norse, Gothic, Old English, Old High German
   - ROMANCE: Latin, Vulgar Latin, Old French, Proto-Romance
   - CELTIC: Proto-Celtic, Old Irish, Welsh, Breton, Gaulish
   - HELLENIC: Ancient Greek, Mycenaean Greek, Koine Greek
   - BALTIC: Proto-Baltic, Lithuanian, Latvian, Old Prussian
   - INDO-IRANIAN: Sanskrit, Avestan, Old Persian, Vedic, Proto-Indo-Iranian
   - ITALIC: Latin, Oscan, Umbrian
   - ARMENIAN: Classical Armenian, Proto-Armenian
   - ALBANIAN: Proto-Albanian

NON-INDO-EUROPEAN:
   - SEMITIC: Proto-Semitic, Hebrew, Arabic, Aramaic, Phoenician, Akkadian
   - AFRO-ASIATIC: Egyptian, Berber, Cushitic
   - URALIC: Proto-Uralic, Proto-Finno-Ugric, Finnish, Hungarian, Estonian
   - TURKIC: Proto-Turkic, Old Turkic, Turkish, Tatar
   - DRAVIDIAN: Proto-Dravidian, Tamil, Telugu, Kannada
   - SINO-TIBETAN: Old Chinese, Proto-Sino-Tibetan, Tibetan
   - JAPONIC: Old Japanese, Proto-Japonic
   - AUSTRONESIAN: Proto-Austronesian, Malay, Tagalog
   - KARTVELIAN: Georgian, Proto-Kartvelian
   - BASQUE: (Language isolate)

LAYER 1 (First Etymological Layer): The immediate historical form from the correct family:
- Analyze phonology: Does it have Slavic palatalization? Germanic umlaut? Romance vowel changes?
- Examples across families:
  * Slavic-type word → Proto-Slavic or Old Church Slavonic → PIE
  * Germanic-type word → Old Norse/Gothic/Old English → Proto-Germanic → PIE
  * Romance-type word → Latin/Old French → PIE
  * Semitic-type word → Proto-Semitic root (triliteral)
  * Uralic-type word → Proto-Uralic
  * Turkic-type word → Proto-Turkic

LAYER 2+ (Deeper Temporal Layers): Trace to the proto-language:
- For Indo-European languages → Proto-Indo-European (PIE)
- For Semitic languages → Proto-Semitic
- For Uralic languages → Proto-Uralic
- For Turkic languages → Proto-Turkic
- Note: Some families may only have 2 layers if proto-language is well-documented

Task: Return a JSON object with roots containing deeper_roots field (MANDATORY).
Structure:
{{
  "roots": [
    {{
      "root": "etymological-root",
      "meaning": "meaning in this language",
      "family": "Specific Language Family (e.g. Proto-Slavic, Old Norse, Latin, Proto-Semitic, Proto-Uralic, Proto-Turkic, Sanskrit, Old Irish, Proto-Baltic)",
      "ancestor": "Brief note about deeper origin",
      "in_poem": ["modern_word1", "modern_word2"],
      "cousins": ["related_word3", "related_word4"],  // MANDATORY: Include 2-5 related words in the SAME language family that share this root
      "deeper_roots": [
        {{
          "root": "*proto-root",
          "meaning": "meaning in proto-language",
          "family": "Proto-language (PIE, Proto-Germanic, Proto-Semitic, Proto-Uralic, Proto-Turkic, Proto-Dravidian, etc.)"
        }}
      ]
    }}
  ],
  "compounds": [
    {{
      "word": "compound_word",
      "roots": ["root1", "root2"],
      "explanation": "Brief explanation"
    }}
  ]
}}
Return ONLY valid JSON. Identify the ACTUAL language family of the input text!
"""
    elif depth == "deep":
        prompt = f"""
You are an expert etymologist specializing in deep ancestry, Proto-Indo-European (PIE) reconstruction, and diverse ancient language families including Semitic languages.
Analyze the following text and identify the DEEPEST and MOST DIVERSE etymological roots that underpin the words used.

CRITICAL: For EVERY root, include 'cousins' field with 3-6 related words that share the same etymological origin.

Text: "{text}"
{lang_instruction}

Guidelines:
1. GO DEEP & BE DIVERSE: Do not stop at Latin or Old French. Trace words back to their most ancient origins:
   - Proto-Indo-European (PIE) roots (e.g., *bher-, *sta-, *men-)
   - Ancient Greek roots (especially for scientific/philosophical terms)
   - Proto-Germanic roots (for Germanic-origin words)
   - Hebrew/Semitic roots (many religious, spiritual, and borrowed words have Hebrew/Aramaic/Arabic origins)
   - Arabic roots (especially for mathematics, science, astronomy terms like "algebra", "algorithm", "zero")
   - Sanskrit roots (for words related to spirituality, yoga, meditation)
   - Phoenician roots (for early Mediterranean trade/navigation terms)
   - Egyptian/Sumerian/Akkadian (for very ancient concepts that influenced European languages)

2. LOOK FOR BORROWED WORDS: European languages borrowed extensively from Hebrew (biblical terms), Arabic (medieval science), and Sanskrit (philosophical concepts). Identify these cross-linguistic influences.

3. PRIORITIZE ANCIENT & OBSCURE ROOTS: If a word has Semitic, Sanskrit, or other non-Indo-European origins, highlight that diversity. Be specific about the meaning in the ancient language.

4. CONNECTIVITY: Focus on roots that connect multiple words in the text, even if the connection spans different language families.

5. COMPOUND WORDS: Identify compound or complex words that contain MULTIPLE roots from DIFFERENT language families. These are especially interesting as they show cross-linguistic borrowing.

Task: Return a JSON object containing a list of "roots" and "compounds".
Structure:
{{
  "roots": [
    {{
      "root": "*root-form or root",  (Use * for reconstructed roots like PIE)
      "meaning": "meaning of the root in its original language",
      "family": "Language Family (e.g. PIE, Ancient Greek, Proto-Germanic, Hebrew, Arabic, Sanskrit, Phoenician, Sumerian)",
      "ancestor": "Optional: If this is a derived root, list its deeper ancestor (e.g. PIE *bher- or from Hebrew שלום)",
      "in_poem": ["word1", "word2"],  // Words from the input text that use this root
      "cousins": ["word3", "word4", "word5"]  // REQUIRED: 3-6 related/cognate words in the SAME language (e.g., if root is Latin 'memor', cousins could be 'remember', 'memorable', 'commemorate', 'memorize')
    }}
  ],
  "compounds": [
    {{
      "word": "compound_word",
      "roots": ["root1", "root2"],
      "explanation": "Brief explanation of how this word combines multiple roots"
    }}
  ]
}}
Return ONLY valid JSON. Do not include comments in the JSON.
"""
    else:
        prompt = f"""
You are an expert etymologist.
Analyze the following text and identify the major etymological roots (Latin, Greek, Germanic) that underpin the words used.

REQUIRED: Each root MUST include 'cousins' - a list of 3-6 related words (cognates, derivatives) that share this root.

Text: "{text}"
{lang_instruction}

Guidelines:
1. STAY RECOGNIZABLE: Prioritize recognizable roots (e.g., use Latin 'memor' or Greek 'mnemo or mne' for 'memory' rather than the deep PIE '*men-').
2. Focus on roots that connect multiple words in the text, or roots of significant words.
3. PROVIDE ANCESTRY: For Latin/Germanic/Greek roots, identify the deeper PIE or Ancient Greek ancestor if known.

4. COMPOUND WORDS: Identify compound or complex words that contain MULTIPLE roots from DIFFERENT language families.

Task: Return a JSON object containing a list of "roots" and "compounds".

EXAMPLE - For the word "memory":
{{
  "roots": [
    {{
      "root": "memor",
      "meaning": "mindful, remembering",
      "family": "Latin",
      "ancestor": "From PIE *men- (to think)",
      "in_poem": ["memory"],
      "cousins": ["remember", "memorable", "commemorate", "memorial", "memorize"]
    }}
  ]
}}

YOUR RESPONSE Structure:
{{
  "roots": [
    {{
      "root": "root-form",
      "meaning": "meaning of the root",
      "family": "Language Family (e.g. Latin, Greek, Germanic)",
      "ancestor": "The deeper root this comes from (e.g. from Greek '...' or PIE '*...')",
      "in_poem": ["word1", "word2"],
      "cousins": ["word3", "word4"]
    }}
  ],
  "compounds": [
    {{
      "word": "compound_word",
      "roots": ["root1", "root2"],
      "explanation": "Brief explanation of how this word combines multiple roots"
    }}
  ]
}}
Return ONLY valid JSON. Do not include comments in the JSON.
"""
    
    try:
        if mode == "ollama":
            model = model_name or "llama3"
            return _call_ollama_dict(prompt, model)
        elif mode == "huggingface":
            model = model_name or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            return _call_huggingface_dict(prompt, model)
        elif mode == "gemini":
            return _call_gemini_dict(prompt, api_key)
        else:
            return {"roots": []}
    except Exception as e:
        print(f"Root trace failed: {e}")
        return {"roots": []}


def find_amphibians_with_llm(
    roots_list: List[str],
    context_text: str = None,
    mode: str = "ollama",
    model_name: str = None,
    api_key: str = None
) -> dict:
    """
    Finds 'amphibian' words that connect two or more roots from the provided list.
    
    Args:
        roots_list: List of root words
        context_text: Original text for language detection
        mode: "ollama", "huggingface", or "gemini"
        model_name: Specific model name (optional)
        api_key: API key for Gemini
    
    Returns:
        Dict with 'amphibians' list containing bridging words
    """
    if not roots_list or len(roots_list) < 2:
        return {"amphibians": []}

    roots_str = ", ".join(roots_list)
    
    lang_instruction = "Find EXISTING English words"
    if context_text:
        lang_instruction = f"""
Language Instruction:
Detect the language of the following context text: "{context_text[:200]}...".
Find EXISTING words IN THAT SAME LANGUAGE.
"""
    
    prompt = f"""
You are an expert etymologist and linguist.
I have {len(roots_list)} etymological roots: [{roots_str}].

Task: {lang_instruction} that are DIRECT "amphibian" words - words that LITERALLY contain or derive from EXACTLY TWO of these roots.

CRITICAL RULES:
1. Find the MAXIMUM number of amphibians - aim for at least {len(roots_list) * 2} words if possible
2. ONLY include words that have DIRECT etymological connections to BOTH roots (not metaphorical or semantic bridges)
3. DO NOT invent words or create fake compounds
4. MUST be real dictionary words where BOTH root etymologies can be traced
5. Prioritize:
   - Compound words that directly combine two roots (e.g., "biography" = Greek "bios" + "graphein")
   - Cognates that evolved from the same proto-root but entered through different language paths
   - Loanwords that merged elements from different families

EXAMPLES OF VALID AMPHIBIANS:
- If roots are "bio" (Greek: life) and "graph" (Greek: write) → "biography", "biographer", "biographical"
- If roots are "aqua" (Latin: water) and "duct" (Latin: lead) → "aqueduct"
- If roots are "tele" (Greek: far) and "phone" (Greek: sound) → "telephone", "telephonic"

FIND AS MANY AS POSSIBLE - be thorough and exhaustive in your search.

Return a JSON object with a list of "amphibians".
Structure:
{{
  "amphibians": [
    {{
      "word": "amphibian_word",
      "root1": "root_A",
      "root2": "root_B",
      "explanation": "How this word directly combines/derives from both roots etymologically (not metaphorical)"
    }}
  ]
}}

IMPORTANT: Return AT LEAST {max(10, len(roots_list) * 2)} amphibians if they exist. Be exhaustive and thorough.
Return ONLY valid JSON.
"""
    
    try:
        if mode == "ollama":
            model = model_name or "llama3"
            return _call_ollama_dict(prompt, model)
        elif mode == "huggingface":
            model = model_name or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            return _call_huggingface_dict(prompt, model)
        elif mode == "gemini":
            return _call_gemini_dict(prompt, api_key)
        else:
            return {"amphibians": []}
    except Exception as e:
        print(f"Amphibian trace failed: {e}")
        return {"amphibians": []}
