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
    api_key: str = None,
    word_density_percent: int = 30
) -> dict:
    """
    Analyzes the text to find common etymological roots.
    
    Args:
        text: The text to analyze
        depth: "deep" for PIE/Greek roots, "standard" for Latin/Germanic
        mode: "ollama", "huggingface", or "gemini"
        model_name: Specific model name (optional)
        api_key: API key for Gemini
        word_density_percent: Percentage of content words to analyze (10-80%)
    
    Returns:
        Dict with 'roots' list containing etymological data
    """
    if not text or len(text.strip()) < 5:
        return {"roots": []}
    
    # Count approximate content words (rough estimate: total words * 0.6 since ~40% are function words)
    total_words = len(text.split())
    estimated_content_words = int(total_words * 0.6)
    
    # Check if text appears to be constructed/invented language (capitalized nonsense words)
    words = text.split()
    # Heuristic: if >50% of words start with capital and don't look like common words, it's likely invented
    capitalized_count = sum(1 for w in words if w and w[0].isupper())
    looks_invented = capitalized_count / len(words) > 0.5 if words else False
    
    # For short texts (<=20 words) OR invented languages, analyze ALL words
    if total_words <= 20 or looks_invented:
        actual_target = total_words
        mode_reason = "invented/constructed language" if looks_invented else "short text"
        print(f"{mode_reason.capitalize()} with {total_words} words - analyzing ALL words")
    else:
        # Calculate target word count from percentage (clamp between 10-80%)
        density_pct = max(10, min(80, word_density_percent)) / 100.0
        target_word_count = max(5, min(50, int(estimated_content_words * density_pct)))
        actual_target = min(10, target_word_count)
        print(f"Text has ~{total_words} words, ~{estimated_content_words} content words. Targeting {actual_target} words ({word_density_percent}%)")

    lang_instruction = f"""
Language Instruction:
Detect the language of the text: "{text[:200]}...".
Ensure that the 'cousins' (related words) you suggest are IN THAT SAME LANGUAGE.
"""

    # Add word density instruction
    if total_words <= 20 or looks_invented:
        density_instruction = f"""
WORD SELECTION RULE - FULL ANALYSIS MODE:
- Text has {total_words} words - ANALYZE EVERY SINGLE WORD
- MANDATORY: Create a root entry for ALL {total_words} words without exception
- Do NOT skip any words - every word must be traced
- For invented/constructed words: REQUIRED to break into phonetic components
- Match phonetic patterns to roots from any language family
- NEVER return empty results - every word MUST have at least one root identified
- Even short words like "poo", "Wah" must be analyzed
"""
    else:
        density_instruction = f"""
WORD SELECTION RULE (ABSOLUTE LIMIT): 
- Select MAXIMUM {actual_target} words from the text to trace
- STRICT LIMIT: Never exceed 10 words total, even for long texts
- ONLY include these parts of speech:
  ✓ NOUNS (concrete and abstract things, people, places, concepts)
  ✓ VERBS (actions, states, processes)
  ✓ ADJECTIVES (descriptive words modifying nouns)
- EXCLUDE all of these:
  ✗ Articles (the, a, an, le, la, les, un, une, der, die, das, etc.)
  ✗ Prepositions (in, on, at, by, for, de, à, avec, dans, etc.)
  ✗ Pronouns (I, you, he, she, it, je, tu, il, elle, etc.)
  ✗ Conjunctions (and, but, or, et, mais, ou, etc.)
  ✗ Adverbs of degree/frequency (very, quite, always, etc.)
  ✗ Auxiliary verbs alone (is, are, was, were, avoir, être, etc.)
  ✗ Determiners (this, that, some, ce, cette, etc.)
- Choose words with MAXIMUM etymological depth and variety
- Prioritize words with interesting cross-linguistic histories
- Ensure coverage across the ENTIRE text, not just the beginning
"""

    if depth == "multi-layer":
        prompt = f"""
You are an expert etymologist. Provide STRUCTURED etymological traces showing the complete path of word evolution.

{density_instruction}

Text: "{text}"
{lang_instruction}

HANDLING UNKNOWN/INVENTED/NEOLOGISM WORDS (CRITICAL - NEVER SKIP):
For ANY word not in standard dictionaries (invented words, neologisms, fantasy names, constructed words):
1. MANDATORY: You MUST analyze EVERY word - no exceptions
2. Break down into syllables and identify phonetic patterns that resemble known roots
3. Match phonetic components to roots from ANY language family (Latin, Greek, Sanskrit, Arabic, Germanic, Slavic, etc.)
4. Examples:
   - "bernetismo" → "bernet-" (Germanic "bern" = bear) + "-ismo" (Greek/Latin suffix = doctrine)
   - "Birum" → "bir-" (resembles Turkish "bir" = one, or Germanic "beer" = bear) + "-um" (Latin neuter suffix)
   - "Takaru" → "tak-" (Japanese "taka" = high/hawk) + "-aru" (Japanese verb ending = to exist)
   - "Baruti" → "bar-" (Semitic "bar" = son/child) + "-uti" (Bantu suffix or Latin diminutive)
5. PHONETIC MATCHING: Match sounds to any similar-sounding roots across world languages
6. ALWAYS provide analysis - returning empty results is NOT ALLOWED
7. For completely unrecognizable words: break into CV (consonant-vowel) patterns and find closest phonetic matches

OUTPUT FORMAT - Follow these EXACT examples:

EXAMPLE 1 (Greek → Latin → French → English):
"semiotic" comes from Greek sēmeiōtikos ("observant of signs"), derived from sēmeîon ("sign, mark"), ultimately from sēma ("sign")

EXAMPLE 2 (Unknown → Greek → Latin → French → English):
"sandal" comes through Old French and Latin from Greek sandalion (diminutive of sandalon, "sandal/flatfish"), ultimate origin unknown, possibly Persian čandal or Sanskrit candanam

EXAMPLE 3 (Latin path):
"memory" from Latin memoria ("memory, remembrance"), from memor ("mindful, remembering"), from PIE *men- ("to think")

CRITICAL RULES FOR TRACES:
1. SHOW THE COMPLETE PATH: Modern word → Intermediate forms → Ancient root
2. INCLUDE ALL STEPS: Don't skip intermediate languages (e.g., French, Old French, Latin, then PIE)
3. USE PROPER LINGUISTIC NOTATION:
   - * for reconstructed proto-forms (e.g., PIE *bher-)
   - Parentheses for meanings: word ("meaning")
   - Arrow language: "comes from", "derived from", "ultimately from"
4. SPECIFY EACH LANGUAGE LAYER:
   - Modern form and language
   - Medieval forms (Old French, Middle English, etc.)
   - Classical forms (Latin, Ancient Greek, Sanskrit, etc.)
   - Proto-language (*PIE, *Proto-Germanic, *Proto-Slavic, etc.)
5. NEVER SKIP LAYERS: Latin → PIE is WRONG. Must be: Latin → Proto-Italic → PIE

6. COMPOUND WORDS - CRITICAL DETECTION RULES:
   a) ALWAYS identify words formed from EXACTLY TWO distinct etymological roots
   b) BOTH roots MUST appear in your "roots" array
   c) Examples of compounds to detect:
      - "anthropophage": ánthrōpos (human) + phageîn (to eat)
      - "telephone": tēle (far) + phōnē (voice/sound)
      - "biography": bios (life) + gráphō (write)
      - "automobile": auto (self) + mobile (moving)
      - "microscope": mikrós (small) + skopeîn (to look)
   d) For EACH compound word found:
      * Add BOTH component roots to the "roots" array with full details
      * Add the compound to "compounds" array linking to both roots
      * Use the ANCIENT ROOT FORMS (e.g., "phageîn" not "phage")

EVOLUTIONARY PATHWAYS BY FAMILY:

INDO-EUROPEAN branches (all ultimately → PIE via intermediate proto-languages):
   - ROMANCE: Modern language → Medieval (Old French, etc.) → Latin → Proto-Italic → PIE
   - GERMANIC: Modern → Medieval (Old English, Old Norse, etc.) → Proto-Germanic → PIE
   - SLAVIC: Modern → Medieval (Old Church Slavonic, etc.) → Proto-Slavic → PIE
   - HELLENIC: Modern Greek → Koine Greek → Ancient Greek → Proto-Hellenic → PIE
   - CELTIC: Modern (Irish, Welsh, etc.) → Old Irish/Welsh → Proto-Celtic → PIE
   - INDO-IRANIAN: Modern → Classical (Sanskrit, Avestan) → Proto-Indo-Iranian → PIE
   - BALTIC: Modern (Lithuanian, etc.) → Proto-Baltic → PIE
   - ITALIC: Latin → Proto-Italic → PIE
   - ARMENIAN: Modern/Classical Armenian → Proto-Armenian → PIE
   - ALBANIAN: Modern Albanian → Proto-Albanian → PIE

NON-INDO-EUROPEAN families (trace to respective proto-language):
   - SEMITIC: Modern (Hebrew, Arabic, etc.) → Classical forms → Proto-Semitic
   - URALIC: Modern (Finnish, Hungarian) → Proto-Finno-Ugric → Proto-Uralic
   - TURKIC: Modern Turkish/Turkic → Old Turkic → Proto-Turkic
   - DRAVIDIAN: Modern (Tamil, Telugu) → Proto-Dravidian
   - SINO-TIBETAN: Modern Chinese/Tibetan → Old Chinese → Proto-Sino-Tibetan

CORRECT PATH EXAMPLES:
✓ "memory" → Latin memoria → Latin memor → Proto-Italic *memos → PIE *men-
✓ "think" → Old English þencan → Proto-Germanic *þankijaną → PIE *tong-
✗ WRONG: "memory" → Latin memoria → PIE *men- (missing Proto-Italic layer!)

Task: Return a JSON object with STRUCTURED etymology paths.

Structure:
{{
  "roots": [
    {{
      "root": "ANCIENT_ROOT_FORM_NOT_MODERN_WORD",
      "meaning": "meaning of ancient root",
      "family": "Ancient Language Family (Latin, Ancient Greek, Proto-Germanic, Sanskrit, Hebrew, etc.)",
      "etymology_path": "Complete trace: modern_word from [Medieval form] ([meaning]), from [Classical form] ([meaning]), ultimately from [Proto-form] ([meaning])",
      "in_poem": ["modern_word1", "modern_word2"],
      "cousins": ["related_word3", "related_word4", "related_word5"],
      "deeper_roots": [
        {{
          "root": "*proto-root",
          "meaning": "proto-language meaning",
          "family": "Proto-Language (PIE, Proto-Germanic, Proto-Slavic, Proto-Semitic, etc.)",
          "etymology_path": "Intermediate evolution path if applicable"
        }},
        {{
          "root": "*alternative-proto-root",
          "meaning": "alternative reconstruction or cognate path",
          "family": "Related Proto-Language",
          "etymology_path": "Alternative etymological path or cognate relationship"
        }}
      ]
    }}
  ],
  "compounds": [
    {{
      "word": "compound_word",
      "roots": ["root1", "root2"],
      "explanation": "Brief explanation with etymological path for each component"
    }}
  ]
}}

CRITICAL ANTI-DUPLICATION RULES:
1. The "root" field MUST be an ANCIENT form, NOT the modern word
2. ❌ WRONG: {{"root": "voie", "in_poem": ["voie"]}} - root cannot equal modern word!
3. ✓ CORRECT: {{"root": "via", "in_poem": ["voie"]}} - Latin root for French word
4. ❌ WRONG: {{"root": "lactée", "in_poem": ["lactée"]}}
5. ✓ CORRECT: {{"root": "lac", "in_poem": ["lactée"]}} - Latin root for French word
6. The "root" must be at least ONE LAYER OLDER than the modern word
7. For French words: root should be Latin, Old French, or Proto-Romance
8. For English words: root should be Old English, Latin, Greek, or Proto-Germanic

IMPORTANT RULES TO PREVENT LAYER SKIPPING:
- The 'etymology_path' field MUST show the complete step-by-step evolution
- Include ALL intermediate stages - NEVER skip layers:
  
  ❌ WRONG: Latin → PIE
  ✓ CORRECT: Latin → Proto-Italic → PIE
  
  ❌ WRONG: Old English → PIE
  ✓ CORRECT: Old English → Proto-Germanic → PIE
  
  ❌ WRONG: Ancient Greek → PIE
  ✓ CORRECT: Ancient Greek → Proto-Hellenic → PIE

- For deeper_roots array, ALWAYS include intermediate proto-language first:
  * Latin roots: deeper_roots must include Proto-Italic, then optionally PIE
  * Greek roots: deeper_roots must include Proto-Hellenic, then optionally PIE
  * Germanic roots: deeper_roots must include Proto-Germanic, then optionally PIE
  * Slavic roots: deeper_roots must include Proto-Slavic, then optionally PIE
  * Romance roots: deeper_roots must include Latin → Proto-Italic, then optionally PIE

MANDATORY deeper_roots structure (2-3 layers):
[
  {{"root": "*proto-[family]", "meaning": "...", "family": "Proto-[Family]"}},
  {{"root": "*pie-root", "meaning": "...", "family": "PIE"}}  // Optional, only if confident
]

Return ONLY valid JSON.
"""
    elif depth == "deep":
        prompt = f"""
You are an expert etymologist specializing in deep ancestry, Proto-Indo-European (PIE) reconstruction, and diverse ancient language families including Semitic languages.
Analyze the following text and identify the DEEPEST and MOST DIVERSE etymological roots that underpin the words used.

{density_instruction}

CRITICAL: For EVERY root, include 'cousins' field with 3-6 related words that share the same etymological origin.

Text: "{text}"
{lang_instruction}

HANDLING UNKNOWN/INVENTED/NEOLOGISM WORDS (MANDATORY FOR ALL UNKNOWN WORDS):
For ANY word not in standard dictionaries - you MUST provide analysis:
1. MANDATORY: Decompose into syllables/morphemes and find phonetic matches
2. Match each component to roots from ANY language (Indo-European, Semitic, Turkic, Japanese, Bantu, etc.)
3. Use phonetic resemblance to identify possible origins across world languages
4. Examples:
   - "Kuru" → "kur-" (Sanskrit "kuru" = do/make, or Turkish "kuru" = dry)
   - "Burida" → "bur-" (Turkish "burun" = nose/tip) + "-ida" (Greek feminine suffix)
   - "Tantui" → "tan-" (Chinese "tán" = talk/altar) + "tui" (Chinese "tuī" = push/infer)
   - "Baratu" → "bar-" (Semitic "bar" = son) + "-atu" (Akkadian/Sumerian suffix)
5. PHONETIC APPROACH: If no clear match, break into consonant-vowel patterns and match to closest sounds
6. NEVER return empty results - EVERY word must have at least one root identified
7. Add to compounds array when multiple distinct roots are identified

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

5. COMPOUND WORDS - CRITICAL DETECTION RULES:
   a) MANDATORY: Identify ALL words in the text formed from EXACTLY TWO distinct etymological roots
   b) BOTH roots MUST be included in your "roots" array with complete details
   c) Common compound patterns to detect:
      * Greek + Greek: "anthropophage" (ánthrōpos + phageîn), "telephone" (tēle + phōnē)
      * Latin + Latin: "manuscript" (manu + scriptum), "beneficial" (bene + facere)
      * Greek + Latin: "television" (tēle + vision), "sociology" (Greek socius + Latin -logia)
      * Germanic compounds: "understand" (under + stand), "workshop" (work + shop)
   d) For EACH compound detected:
      * Add root1 to "roots" array: {{"root": "ancient_form1", "meaning": "...", "family": "...", "in_poem": [...], "cousins": [...]}}
      * Add root2 to "roots" array: {{"root": "ancient_form2", "meaning": "...", "family": "...", "in_poem": [...], "cousins": [...]}}
      * Add to "compounds": {{"word": "compound_word", "roots": ["ancient_form1", "ancient_form2"], "explanation": "..."}}
   e) ENSURE: The "roots" array in compounds MUST match the "root" field (not "in_poem") of entries in the main "roots" array
   f) Words like "anthropophage", "telephone", "microscope" etc. MUST appear in compounds, not as single roots

Task: Return a JSON object containing a list of "roots" and "compounds".
Structure:
{{
  "roots": [
    {{
      "root": "ANCIENT_ROOT_NOT_MODERN_WORD",  (Use * for reconstructed roots like PIE)
      "meaning": "meaning of the root in its original language",
      "family": "Language Family (e.g. PIE, Ancient Greek, Proto-Germanic, Hebrew, Arabic, Sanskrit, Phoenician, Sumerian)",
      "ancestor": "Optional: If this is a derived root, list its deeper ancestor (e.g. PIE *bher- or from Hebrew שלום)",
      "in_poem": ["word1", "word2"],  // Words from the input text that use this root
      "cousins": ["word3", "word4", "word5"]  // REQUIRED: 3-6 related/cognate words in the SAME language (e.g., if root is Latin 'memor', cousins could be 'remember', 'memorable', 'commemorate', 'memorize')
    }}
  ],
  "compounds": [
    {{
      "word": "anthropophage",
      "roots": ["ánthrōpos", "phageîn"],
      "explanation": "From Greek ánthrōpos (human, person) + phageîn (to eat), literally 'man-eater'"
    }}
  ]
}}

COMPOUND WORD REQUIREMENTS:
1. If a word has 2 clear etymological roots, it MUST appear in "compounds"
2. BOTH roots MUST also appear separately in the "roots" array
3. The "roots" field in compounds uses the ANCIENT FORMS (e.g., "phageîn"), matching the "root" field in the roots array
4. Never use modern words in the "roots" field of compounds

CRITICAL ANTI-DUPLICATION RULES:
1. The "root" field MUST be an ANCIENT form, NOT the modern word
2. ❌ WRONG: {{"root": "voie", "in_poem": ["voie"]}} - root cannot equal modern word!
3. ✓ CORRECT: {{"root": "via", "in_poem": ["voie"]}} - Latin root for French word
4. ❌ WRONG: {{"root": "lactée", "in_poem": ["lactée"]}}
5. ✓ CORRECT: {{"root": "lac", "in_poem": ["lactée"]}} - Latin root for French word
6. The "root" must be at least ONE LAYER OLDER than the modern word
7. For French words: root should be Latin, Old French, or Proto-Romance
8. For English words: root should be Old English, Latin, Greek, or Proto-Germanic
    }}
  ]
}}
Return ONLY valid JSON. Do not include comments in the JSON.
"""
    else:
        prompt = f"""
You are an expert etymologist.
Analyze the following text and identify the major etymological roots (Latin, Greek, Germanic) that underpin the words used.

{density_instruction}

REQUIRED: Each root MUST include 'cousins' - a list of 3-6 related words (cognates, derivatives) that share this root.

Text: "{text}"
{lang_instruction}

HANDLING UNKNOWN/INVENTED WORDS (NO EMPTY RESULTS ALLOWED):
For ANY unrecognized or invented word - analysis is MANDATORY:
1. REQUIRED: Break into syllables and match phonetically to roots from ANY language family
2. Use phonetic resemblance to identify possible origins (Indo-European, Semitic, Asian, African, etc.)
3. Examples:
   - "Birum" → "bir-" (Turkish/Germanic phonetic match) + "-um" (Latin neuter)
   - "Babam" → "baba-" (universal "father" sound across languages) + "-m" (accusative/possessive)
   - "Tukira" → "tuk-" (Turkic/Slavic phonetic) + "-ira" (Latin/Slavic feminine)
4. NEVER return empty - EVERY word must have analysis
5. Add to compounds array if multiple clear roots identified
6. WORST CASE: Describe phonetic pattern and provide closest known root matches

Guidelines:
1. STAY RECOGNIZABLE: Prioritize recognizable roots (e.g., use Latin 'memor' or Greek 'mnemo or mne' for 'memory' rather than the deep PIE '*men-').
2. Focus on roots that connect multiple words in the text, or roots of significant words.
3. PROVIDE ANCESTRY: For Latin/Germanic/Greek roots, identify the deeper PIE or Ancient Greek ancestor if known.

4. COMPOUND WORDS - CRITICAL DETECTION RULES:
   a) MANDATORY: Identify ALL words formed from EXACTLY TWO distinct etymological roots
   b) BOTH component roots MUST be included in the "roots" array
   c) Examples:
      * "anthropophage": ánthrōpos (human) + phageîn (to eat) → BOTH roots must be in roots array
      * "telephone": tēle (far) + phōnē (sound) → BOTH roots must be in roots array
      * "biography": bios (life) + gráphō (write) → BOTH roots must be in roots array
   d) Process for each compound:
      1. Identify both component roots in their ANCIENT forms
      2. Add BOTH to "roots" array with full etymology details
      3. Add compound to "compounds" array with both root references
   e) The "roots" array in compounds must reference the "root" field values, not modern words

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
      "root": "ANCIENT_ROOT_NOT_MODERN_WORD",
      "meaning": "meaning of the root",
      "family": "Language Family (e.g. Latin, Greek, Germanic)",
      "ancestor": "The deeper root this comes from (e.g. from Greek '...' or PIE '*...')",
      "in_poem": ["word1", "word2"],
      "cousins": ["word3", "word4"]
    }}
  ],
  "compounds": [
    {{
      "word": "telephone",
      "roots": ["tēle", "phōnē"],
      "explanation": "From Greek tēle (far, distant) + phōnē (voice, sound)"
    }}
  ]
}}

COMPOUND WORD REQUIREMENTS:
1. Words with 2 clear roots MUST be in "compounds"
2. BOTH component roots MUST appear in the "roots" array
3. Use ANCIENT ROOT FORMS in the "roots" field of compounds
4. Example: "anthropophage" → roots: ["ánthrōpos", "phageîn"]

CRITICAL ANTI-DUPLICATION RULES:
1. The "root" field MUST be an ANCIENT form, NOT the modern word
2. ❌ WRONG: {{"root": "voie", "in_poem": ["voie"]}} - root cannot equal modern word!
3. ✓ CORRECT: {{"root": "via", "in_poem": ["voie"]}} - Latin root for French word
4. ❌ WRONG: {{"root": "lactée", "in_poem": ["lactée"]}}
5. ✓ CORRECT: {{"root": "lac", "in_poem": ["lactée"]}} - Latin root for French word
6. The "root" must be at least ONE LAYER OLDER than the modern word
7. For French words: root should be Latin, Old French, or Proto-Romance
8. For English words: root should be Old English, Latin, Greek, or Proto-Germanic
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
            result = _call_ollama_dict(prompt, model)
        elif mode == "huggingface":
            model = model_name or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            result = _call_huggingface_dict(prompt, model)
        elif mode == "gemini":
            result = _call_gemini_dict(prompt, api_key)
        else:
            return {"roots": []}
        
        # VALIDATION: Filter out roots that duplicate their in_poem words
        if result and "roots" in result:
            original_count = len(result["roots"])
            filtered_roots = []
            for root_obj in result["roots"]:
                root_form = root_obj.get("root", "").lower().strip()
                in_poem = root_obj.get("in_poem", [])
                
                # Check if root is identical to any of its in_poem words
                is_duplicate = any(root_form == word.lower().strip() for word in in_poem)
                
                if is_duplicate:
                    print(f"⚠️ FILTERED DUPLICATE: root '{root_form}' is same as modern word in {in_poem}. Skipping.")
                    continue
                
                filtered_roots.append(root_obj)
            
            result["roots"] = filtered_roots
            print(f"✓ Validation: {len(filtered_roots)}/{original_count} roots passed (duplicates removed)")
        
        # SAFETY NET: If no roots found, create phonetic-based analysis for each word
        if not result or not result.get("roots") or len(result.get("roots", [])) == 0:
            print("⚠️ No roots returned by LLM - creating phonetic fallback analysis")
            words = text.split()[:10]  # Analyze up to 10 words
            fallback_roots = []
            
            for word in words:
                if len(word) < 2:
                    continue
                    
                # Create a basic phonetic analysis
                word_lower = word.lower().strip('.,!?;:')
                # Extract first syllable as potential root
                if len(word_lower) >= 4:
                    root_part = word_lower[:len(word_lower)//2]
                else:
                    root_part = word_lower
                
                fallback_roots.append({
                    "root": f"{root_part}-",
                    "meaning": f"phonetic component from constructed/unknown word",
                    "family": "Unknown/Constructed",
                    "etymology_path": f"Word '{word}' analyzed phonetically: '{root_part}' may resemble roots from various language families (Indo-European, Semitic, Turkic, or other). Exact etymology unclear - possibly invented or from an unidentified source language.",
                    "in_poem": [word],
                    "cousins": ["(phonetic analysis)", "(etymology unclear)"]
                })
            
            result = {"roots": fallback_roots, "compounds": []}
            print(f"✓ Created {len(fallback_roots)} fallback phonetic roots")
        
        return result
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
You are an expert etymologist with deep knowledge of word origins.
I have {len(roots_list)} etymological roots: [{roots_str}].

Task: {lang_instruction} that are TRUE "amphibian" words - words that are COMPOUND WORDS formed by combining EXACTLY TWO of these roots.

STRICT ACCURACY RULES (QUALITY OVER QUANTITY):
1. ONLY include words where BOTH roots are MORPHOLOGICALLY PRESENT in the word
   - The root must appear as a recognizable morpheme/component in the word
   - Example: "telephone" contains "tele-" AND "-phone" as visible components ✓
   - Example: "biology" contains "bio-" AND "-logy" as visible components ✓
   
2. REJECT words that:
   - Only contain ONE of the listed roots (not an amphibian)
   - Have a vague or metaphorical connection to a root
   - Share a distant Proto-Indo-European ancestor but don't visibly contain both roots
   - Are not real, established dictionary words
   
3. VALID AMPHIBIAN CRITERIA:
   - Both roots must be DIRECTLY VISIBLE or clearly derivable in the word structure
   - The word must be a genuine compound or derivative combining both elements
   - You must be able to segment the word showing both roots

EXAMPLES OF VALID AMPHIBIANS:
- "biography" = bio- (life) + -graphy (writing) → Both roots visible ✓
- "aqueduct" = aqua- (water) + -duct (lead) → Both roots visible ✓
- "telephone" = tele- (far) + -phone (sound) → Both roots visible ✓
- "automobile" = auto- (self) + -mobile (move) → Both roots visible ✓

EXAMPLES OF INVALID "AMPHIBIANS" TO REJECT:
- Words containing only ONE root (e.g., "graphic" only has "graph", not two roots)
- Words with loose semantic connections but no morphological presence of both roots
- Invented or non-standard words

Return a JSON object with ONLY verified amphibians.
Structure:
{{
  "amphibians": [
    {{
      "word": "amphibian_word",
      "root1": "first_root",
      "root2": "second_root", 
      "segmentation": "how the word breaks down (e.g., 'tele- + -phone')",
      "explanation": "Brief etymology showing both roots are morphologically present"
    }}
  ]
}}

IMPORTANT: Prioritize ACCURACY over quantity. Only include words you are CERTAIN contain both roots as visible morphemes. It's better to return 3 accurate amphibians than 10 questionable ones.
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
