import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import SystemMessage, HumanMessage
from mcp.server import MCPServer

# 1. Configurar OpenRouter
BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / "secrets" / ".env")

llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=os.environ["LLM_MODEL"]
)

# 2. Crear la herramienta de chat
mcp = MCPServer("Chat")

@mcp.tool()
def consultar_chat(pregunta: str) -> str:
    """Responde preguntas generales de forma breve."""

    respuesta = llm.invoke([
        SystemMessage(content="Responde brevemente a la pregunta del usuario."),
        HumanMessage(content=pregunta)
    ])

    return respuesta.content

@mcp.tool()
def chat_thinking(pregunta: str) -> str:
    """Responde preguntas complejas que requieren análisis y planificación."""

    # 1. Analizar la pregunta.
    analisis = llm.invoke([
        SystemMessage(content="Identifica el objetivo y las restricciones de la pregunta."),
        HumanMessage(content=pregunta)
    ]).content

    # 2. Preparar un plan.
    plan = llm.invoke([
        SystemMessage(content="Propón un plan de máximo tres pasos para responder."),
        HumanMessage(content=f"Pregunta: {pregunta}\nAnálisis: {analisis}")
    ]).content

    # 3. Responder usando el plan.
    respuesta = llm.invoke([
        SystemMessage(content="Usa el análisis y el plan para dar una respuesta clara al usuario."),
        HumanMessage(content=f"Pregunta: {pregunta}\nAnálisis: {analisis}\nPlan: {plan}")
    ])

    return respuesta.content
#print(chat_thinking("como llevo frodo el anillo?"))
#prueba de los chats, solo toca cambiar entre los dos chats en el print.

if __name__ == "__main__":
    mcp.run(transport="stdio")