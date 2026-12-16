from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from Configuracion import BASE, modelo


async def rag(solicitud):
    # 1. Conectar con el servidor MCP de RAG.
    async with MCPAdapter(BASE / "MCP_Services" / "MCP_RAG.py") as conexion:
        herramientas = [
            h for h in await conexion.list_tools()
            if h.name == "consultar_rag"
        ]

        if not herramientas:
            raise RuntimeError("El servidor MCP RAG no publicó consultar_rag.")

        # 2. Definir cómo responde el especialista documental.
        system = """
        Eres el especialista documental del Agente A.
        Para cada solicitud, usa consultar_rag para consultar Anillos.pdf.
        Responde únicamente con la información devuelta por la herramienta
        y conserva las referencias de página.
        Si la herramienta indica que falta evidencia, comunícaselo al usuario.
        """

        # 3. Crear el agente y ejecutar la consulta.
        agente = create_agent(
            model=modelo(),
            tools=herramientas,
            system_prompt=system
        )

        resultado = await agente.ainvoke(
            {"messages": [{"role": "user", "content": solicitud}]},
            config={"recursion_limit": 10}
        )

        # 4. Mostrar la herramienta seleccionada y devolver la respuesta.
        for mensaje in resultado["messages"]:
            for llamada in getattr(mensaje, "tool_calls", []):
                print("Herramienta seleccionada:", llamada["name"])

        return resultado["messages"][-1].content