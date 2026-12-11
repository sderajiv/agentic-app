"""Tools the agent can call. Each is a plain Python function + a JSON schema."""
import ast
import operator
from pathlib import Path

import requests

NOTES_DIR = Path(__file__).parent / "notes"

# ---------- 1. Calculator (safe: no eval of arbitrary code) ----------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
    ast.Mod: operator.mod,
}

def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")

def calculator(expression: str) -> str:
    return str(_eval(ast.parse(expression, mode="eval").body))

# ---------- 2. Weather (Open-Meteo: free, no API key) ----------
def get_weather(city: str) -> str:
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1}, timeout=10,
    ).json()
    if not geo.get("results"):
        return f"Could not find city: {city}"
    place = geo["results"][0]
    wx = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": place["latitude"], "longitude": place["longitude"],
                "current": "temperature_2m,wind_speed_10m"},
        timeout=10,
    ).json()["current"]
    return (f"{place['name']}, {place.get('country', '')}: "
            f"{wx['temperature_2m']}°C, wind {wx['wind_speed_10m']} km/h")

# ---------- 3. Notes search (local files) ----------
def search_notes(keyword: str) -> str:
    hits = []
    for f in NOTES_DIR.glob("*.txt"):
        for line in f.read_text().splitlines():
            if keyword.lower() in line.lower():
                hits.append(f"{f.name}: {line.strip()}")
    return "\n".join(hits[:10]) or f"No notes mention '{keyword}'."

# ---------- Registry: schemas the LLM sees + dispatcher ----------
TOOL_SCHEMAS = [
    {"name": "calculator",
     "description": "Evaluate a math expression like '(12*7)+3'. Use for any arithmetic.",
     "input_schema": {"type": "object",
                      "properties": {"expression": {"type": "string"}},
                      "required": ["expression"]}},
    {"name": "get_weather",
     "description": "Get the current temperature and wind for a city.",
     "input_schema": {"type": "object",
                      "properties": {"city": {"type": "string"}},
                      "required": ["city"]}},
    {"name": "search_notes",
     "description": "Search the user's local text notes for a keyword.",
     "input_schema": {"type": "object",
                      "properties": {"keyword": {"type": "string"}},
                      "required": ["keyword"]}},
]

_FUNCS = {"calculator": calculator, "get_weather": get_weather,
          "search_notes": search_notes}

def run_tool(name: str, args: dict) -> str:
    """Never crash the loop: return errors as text so the model can recover."""
    if name not in _FUNCS:
        return f"Error: unknown tool '{name}'"
    try:
        return _FUNCS[name](**args)
    except Exception as e:
        return f"Error running {name}: {e}"


