import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from mcp.server import MCPServer


# 1. Cargar las credenciales y la configuración.
BASE = Path(__file__).resolve().parent.parent
load_dotenv(BASE / "secrets" / ".env")

with (BASE / "Configuracion" / "config.json").open(encoding="utf-8") as archivo:
    config = json.load(archivo)

rag = config["rag"]


# 2. Configurar OpenRouter.
llm = ChatOpenRouter(
    api_key=os.environ["OPENROUTER_API_KEY"],
    model=config["llm"]["model"]
)


# 3. Abrir la base vectorial.
embeddings = HuggingFaceEmbeddings(
    model_name=rag["modelo_embeddings"]
)

base_vectorial = Chroma(
    collection_name=rag["coleccion"],
    embedding_function=embeddings,
    persist_directory=str(BASE / rag["ruta_base_vectorial"])
)


# 4. Crear el servidor MCP.
mcp = MCPServer("RAG")


# 5. Indexar el documento.
def indexar():
    ruta_pdf = BASE / rag["ruta_documento"]
    paginas = PyPDFLoader(str(ruta_pdf)).load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=rag["chunk_size"],
        chunk_overlap=rag["chunk_overlap"]
    )
    chunks = splitter.split_documents(paginas)

    if not chunks:
        print("No se encontraron fragmentos de texto en el PDF.")
        return

    ids = [f"{ruta_pdf.name}-{i}" for i in range(len(chunks))]
    base_vectorial.add_documents(chunks, ids=ids)

    print(f"Se indexaron {len(chunks)} fragmentos de {ruta_pdf.name}.")
    print("Primer fragmento:", chunks[0].page_content)
    print("Página del PDF:", chunks[0].metadata["page"] + 1)


# 6. Consultar el documento.
@mcp.tool()
def consultar_rag(pregunta: str) -> str:
    """
    Consulta el resumen de El señor de los anillos.
    Útil para preguntas sobre personajes, acontecimientos y lugares.
    Responde con la página del documento que respalda la respuesta.
    """
    documentos = base_vectorial.similarity_search(pregunta, k=rag["k"])

    if not documentos:
        return "No se encontró información en los documentos."

    contexto = "\n\n".join(
        f"[Página {doc.metadata['page'] + 1}]\n{doc.page_content}"
        for doc in documentos
    )

    respuesta = llm.invoke([
        ("system", "Responde usando solo los fragmentos proporcionados. "
                   "Cita la página que respalda tu respuesta. "
                   "Si los fragmentos no contienen la respuesta, dilo."),
        ("human", f"Contexto:\n{contexto}\n\nPregunta: {pregunta}")
    ])

    return respuesta.content


# 7. Indexar el PDF o iniciar el servidor MCP.
if __name__ == "__main__":
    if "--indexar" in sys.argv:
        indexar()
    else:
        mcp.run(transport="stdio")