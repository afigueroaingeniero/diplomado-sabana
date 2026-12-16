from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from Configuracion import modelo, URL_B
from A2A.Cliente import consultar_agente
from Agente_A.Especialistas.Chat import chat
from Agente_A.Especialistas.RAG import rag


# 1. Estado compartido por los nodos del grafo.
class Estado(TypedDict):
    prompt_usuario: str
    especializado: str
    respuesta: str


# 2. Instrucciones del orquestador.
METAPROMPT = """
Eres el orquestador del Agente A. Lee la solicitud original y los
resultados anteriores. Elige el siguiente paso pendiente.

CHAT: para preguntas generales, explicaciones, análisis o planes.
RAG: para buscar información en Anillos.pdf y responder con evidencia.
B: para tareas de Gmail o Google Calendar.
END: cuando la solicitud esté resuelta o falte un dato que deba dar el usuario.

Si hay varias tareas, elige primero la que produce la información
necesaria para la siguiente. Usa los resultados anteriores para evitar
repetir tareas. Si una acción fue rechazada, termina con END.

Devuelve una sola etiqueta: CHAT, RAG, B o END.

Si B ya intentó crear un borrador, enviar un correo o crear un evento,
no vuelvas a pedir esa misma acción. Si fue rechazada o su resultado
es incierto, devuelve END.
"""


async def orquestador(estado: Estado):
    solicitud = estado["prompt_usuario"]
    resultado_previo = estado.get("respuesta", "")

    decision = await modelo().ainvoke([
        ("system", METAPROMPT),
        ("human", f"Solicitud original: {solicitud}\n"
                  f"Resultados anteriores: {resultado_previo or 'Ninguno'}")
    ])

    ruta = decision.content.strip().upper()

    if ruta not in {"CHAT", "RAG", "B", "END"}:
        raise ValueError(f"El orquestador devolvió una ruta inválida: {ruta!r}")

    print("Orquestador A:", ruta)
    return {"especializado": ruta}


async def nodo_chat(estado: Estado):
    solicitud = estado["prompt_usuario"]
    previo = estado.get("respuesta", "")

    if previo:
        solicitud += f"\n\nResultados anteriores:\n{previo}"

    resultado = await chat(solicitud)
    return {"respuesta": f"{previo}\n\nCHAT: {resultado}".strip()}


async def nodo_rag(estado: Estado):
    solicitud = estado["prompt_usuario"]
    previo = estado.get("respuesta", "")

    if previo:
        solicitud += f"\n\nResultados anteriores:\n{previo}"

    resultado = await rag(solicitud)
    return {"respuesta": f"{previo}\n\nRAG: {resultado}".strip()}


async def nodo_delegar(estado: Estado):
    solicitud = estado["prompt_usuario"]
    previo = estado.get("respuesta", "")

    mensaje = (
        "Atiende la parte de correo o calendario de esta solicitud:\n"
        f"{solicitud}"
    )

    if previo:
        mensaje += f"\n\nResultados anteriores del Agente A:\n{previo}"

    respuesta_b = await consultar_agente(URL_B, mensaje)
    return {"respuesta": f"{previo}\n\nB: {respuesta_b}".strip()}


def crear_grafo():
    grafo = StateGraph(Estado)

    # 1. Registrar los nodos.
    grafo.add_node("orquestador", orquestador)
    grafo.add_node("CHAT", nodo_chat)
    grafo.add_node("RAG", nodo_rag)
    grafo.add_node("B", nodo_delegar)

    # 2. Empezar por el orquestador.
    grafo.add_edge(START, "orquestador")

    # 3. Seguir la ruta que el orquestador guardó en el estado.
    grafo.add_conditional_edges(
        "orquestador",
        lambda estado: estado["especializado"],
        {"CHAT": "CHAT", "RAG": "RAG", "B": "B", "END": END}
    )

    # 4. Volver al orquestador después de cada especialista.
    grafo.add_edge("CHAT", "orquestador")
    grafo.add_edge("RAG", "orquestador")
    grafo.add_edge("B", "orquestador")

    return grafo.compile()

if __name__ == "__main__":
    from Configuracion import URL_A
    from A2A.Protocolo import servir

    habilidades = [
        ("chat", "Chat", "Responde preguntas generales y elabora planes."),
        ("rag", "Consulta documental", "Consulta Anillos.pdf y cita la página."),
        ("delegar", "Correo y calendario", "Delega estas solicitudes al Agente B.")
    ]

    grafo = crear_grafo()
    servir(grafo, "Agente A", "Coordina las consultas del usuario.", URL_A, habilidades)
