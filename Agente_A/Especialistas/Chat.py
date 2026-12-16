from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from Configuracion import BASE, modelo


async def chat(solicitud):
    # 1. Conectar con el servidor MCP de chat.
    async with MCPAdapter(BASE / "MCP_Services" / "MCP_Chat.py") as conexion:
        herramientas = await conexion.list_tools()

        # 2. Indicar cuándo usar cada herramienta.
        system = """
        Eres el especialista de chat del Agente A.
        Para cada solicitud, utiliza una de estas herramientas:

        - consultar_chat: para definiciones, preguntas sencillas y respuestas breves.
        - chat_thinking: para comparar alternativas, resolver problemas por pasos
          o elaborar un plan.

        Responde al usuario usando el resultado de la herramienta elegida.
        """

        # 3. Crear el agente y enviarle la solicitud.
        agente = create_agent(
            model=modelo(),
            tools=herramientas,
            system_prompt=system
        )

        resultado = await agente.ainvoke(
            {"messages": [{"role": "user", "content": solicitud}]},
            config={"recursion_limit": 10}
        )

        # 4. Mostrar qué herramienta pidió el agente.
        for mensaje in resultado["messages"]:
            for llamada in getattr(mensaje, "tool_calls", []):
                print("Herramienta seleccionada:", llamada["name"])

        return resultado["messages"][-1].content