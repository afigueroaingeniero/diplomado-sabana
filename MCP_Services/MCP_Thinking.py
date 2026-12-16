import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from mcp.server import MCPServer

# 1. Configurar OpenRouter
BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.getenv("LLM_MODEL_THINKING", os.environ["LLM_MODEL"])
)

# 2. Crear la herramienta de análisis
mcp = MCPServer("Thinking")

@mcp.tool()
def consultar_thinking(pregunta: str) -> str:
    """Analiza problemas complejos, compara alternativas y recomienda una solución."""

    # 1. Analizar la pregunta
    analisis = llm.invoke([
        ("system", "Identifica el objetivo, los datos disponibles y qué información falta."),
        ("human", pregunta)
    ])

    # 2. Planear la respuesta
    plan = llm.invoke([
        ("system", "Propón un plan breve para responder la pregunta usando el análisis."),
        ("human", f"Pregunta: {pregunta}\n\nAnálisis: {analisis.content}")
    ])

    # 3. Responder al usuario
    respuesta = llm.invoke([
        ("system", "Responde la pregunta siguiendo el plan. Explica tu conclusión."),
        ("human", f"Pregunta: {pregunta}\n\nAnálisis: {analisis.content}\n\nPlan: {plan.content}")
    ])

    return respuesta.content

if __name__ == "__main__":
    mcp.run(transport="stdio")