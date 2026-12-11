"""Same agent loop, but works with FREE LLMs via the OpenAI-compatible API.

Pick a provider with env var LLM_PROVIDER = groq | ollama | gemini
Override the model with LLM_MODEL if the default is unavailable.
"""
import json
import os
import sys

from tools import TOOL_SCHEMAS, run_tool

PROVIDERS = {
    # free cloud tier, fast, supports tool calling. Key: console.groq.com
    "groq":   {"base_url": "https://api.groq.com/openai/v1",
               "key_env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    # fully local and free, no key. Install: ollama.com, then `ollama pull llama3.1`
    "ollama": {"base_url": "http://localhost:11434/v1",
               "key_env": None, "model": "llama3.1"},
    # free tier. Key: aistudio.google.com
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY", "model": "gemini-2.0-flash"},
}

SYSTEM = (
    "You are a helpful assistant with tools. Use a tool whenever it gives a "
    "more reliable answer than guessing (math, weather, notes). "
    "When you have the answer, reply briefly and stop."
)

# Convert our tool schemas to the OpenAI format
OPENAI_TOOLS = [
    {"type": "function",
     "function": {"name": t["name"], "description": t["description"],
                  "parameters": t["input_schema"]}}
    for t in TOOL_SCHEMAS
]

def make_client():
    from openai import OpenAI
    cfg = PROVIDERS[os.getenv("LLM_PROVIDER", "groq")]
    key = os.getenv(cfg["key_env"]) if cfg["key_env"] else "ollama"
    if not key:
        sys.exit(f"Set {cfg['key_env']} first (see README / chat instructions).")
    return OpenAI(base_url=cfg["base_url"], api_key=key)

def run_agent(task, client=None, model=None, max_steps=8, verbose=True):
    client = client or make_client()
    cfg = PROVIDERS[os.getenv("LLM_PROVIDER", "groq")]
    model = model or os.getenv("LLM_MODEL", cfg["model"])

    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]

    for step in range(1, max_steps + 1):            # guardrail: iteration limit
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=OPENAI_TOOLS)
        msg = resp.choices[0].message

        if not msg.tool_calls:                      # final answer
            return msg.content or ""

        # Keep the assistant's tool request in history
        messages.append({
            "role": "assistant", "content": msg.content,
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name,
                                         "arguments": c.function.arguments}}
                           for c in msg.tool_calls]})

        # Run each tool, send the result back
        for c in msg.tool_calls:
            try:
                args = json.loads(c.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            output = run_tool(c.function.name, args)
            if verbose:
                print(f"[step {step}] {c.function.name}({args}) -> {output}")
            messages.append({"role": "tool", "tool_call_id": c.id,
                             "content": output})

    return "Stopped: reached max steps without a final answer."

if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "What's the weather in Delhi, and what is 18% of 2450?"
    print("\nFINAL:", run_agent(task))