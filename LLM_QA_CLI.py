#!/usr/bin/env python3

import os
import re
import sys
import google.generativeai as genai

PUNCT_RE = re.compile(r"[^\w\s]")

def preprocess(text: str) -> dict:
    text = text.strip()
    lowered = text.lower()
    no_punct = PUNCT_RE.sub("", lowered)
    tokens = no_punct.split()
    return {
        "original": text,
        "lowered": lowered,
        "no_punct": no_punct,
        "tokens": tokens,
        "token_count": len(tokens)
    }

def build_prompt(processed: dict) -> str:
    return (
        "You are a helpful assistant. Provide a clear and concise answer.\n\n"
        f"Original question: {processed['original']}\n"
        f"Processed text: {processed['no_punct']}\n\n"
        "Answer:"
    )

def call_gemini(prompt: str, model_name="gemini-1.5-flash"):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not found in environment!")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(model_name)

    response = model.generate_content(prompt)
    return response.text.strip()

def main():
    print("Gemini LLM_QA_CLI — Ask a question (Ctrl+C to exit).")
    try:
        while True:
            q = input("\nQuestion: ").strip()
            if not q:
                continue

            processed = preprocess(q)
            print("\n--- PROCESSED ---")
            print("lowered:", processed["lowered"])
            print("no_punct:", processed["no_punct"])
            print("token_count:", processed["token_count"])

            prompt = build_prompt(processed)
            print("\nCalling Gemini...")

            try:
                answer = call_gemini(prompt)
            except Exception as e:
                answer = f"[Error calling Gemini: {e}]"

            print("\n--- ANSWER ---")
            print(answer)
    except KeyboardInterrupt:
        print("\nGoodbye.")
        sys.exit(0)


if __name__ == "__main__":
    main()
