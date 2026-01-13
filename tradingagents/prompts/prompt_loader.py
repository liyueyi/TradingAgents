import json
import os
from functools import lru_cache

# Build the path to prompts.json relative to this file's location
PROMPTS_FILE = os.path.join(os.path.dirname(__file__), 'prompts.json')

@lru_cache(maxsize=1)
def load_prompts():
    """
    Loads the prompts from the JSON file.
    Uses lru_cache to ensure the file is only read once.
    """
    try:
        with open(PROMPTS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Prompts file not found at {PROMPTS_FILE}")
    except json.JSONDecodeError:
        raise ValueError(f"Error decoding JSON from {PROMPTS_FILE}")

def get_prompt(prompt_key: str, language: str = 'en') -> str:
    """
    Retrieves a specific prompt template for a given key and language.

    Args:
        prompt_key (str): The key for the desired prompt (e.g., 'bull_researcher').
        language (str): The desired language ('en', 'zh', etc.). Defaults to 'en'.

    Returns:
        str: The prompt template string.
    
    Raises:
        KeyError: If the prompt_key or language is not found in the prompts file.
    """
    prompts = load_prompts()
    
    if prompt_key not in prompts:
        raise KeyError(f"Prompt key '{prompt_key}' not found in prompts file.")
    
    if language not in prompts[prompt_key]:
        # Fallback to English if the specified language is not available
        if 'en' in prompts[prompt_key]:
            return prompts[prompt_key]['en']
        else:
            # If English is also not available, raise an error
            raise KeyError(f"Language '{language}' not found for prompt key '{prompt_key}', and fallback 'en' is also unavailable.")
            
    return prompts[prompt_key][language]

