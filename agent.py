from dotenv import load_dotenv
from typing import Annotated, Literal
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages

# =======================
# CONFIG
# =======================
load_dotenv()

llm = init_chat_model("openai:gpt-5", temperature=0.2)

# =======================
# MODELOS
# =======================
class QualificationMessageClassifier(BaseModel):
    message_type: Literal["continue", "redirect", "terminate"] = Field(...)

class State(TypedDict):
    messages: Annotated[list, add_messages]
    message_type: str | None
    current_question_index: int
    questions: list[str]

# =======================
# NODOS
# =======================
def classify_message(state: State):
    last_message = state["messages"][-1]
    classifier_llm = llm.with_structured_output(QualificationMessageClassifier, strict=True)
    result = classifier_llm.invoke([
        {
            "role": "system",
            "content": (
                "Clasifica la última respuesta del usuario según su relevancia respecto a la pregunta anterior. "
                "Solo devuelve una de estas etiquetas exactas: 'continue', 'redirect', 'terminate'."
            ),
        },
        {"role": "user", "content": last_message.content},
    ])
    print(f"[Classifier] {result.message_type}")
    return {"message_type": result.message_type}


def router(state: State):
    message_type = state.get("message_type")
    idx = state.get("current_question_index", 0)
    total = len(state.get("questions", []))

    if message_type == "terminate":
        next_node = "terminate"
    elif message_type == "redirect":
        next_node = "redirect"
    elif message_type == "continue":
        if idx >= total:
            next_node = "analysis"
        else:
            next_node = "next_question"
    else:
        next_node = "redirect"

    print(f"[Router] next = {next_node}")
    return {"next": next_node}


def next_question_agent(state: State):
    idx = state.get("current_question_index", 0)
    questions = state.get("questions", [])

    if idx >= len(questions):
        return {"messages": [{"role": "assistant", "content": "Ya no hay más preguntas."}]}

    question = questions[idx]
    print(f"[Bot] Question {idx+1}: {question}")
    return {
        "messages": [{"role": "assistant", "content": question}],
        "current_question_index": idx + 1
    }


def redirect_agent(state: State):
    print("[Bot] Redirecting: respuesta no clara")
    return {"messages": [{"role": "assistant", "content": "No entendí bien. ¿Podrías aclarar tu respuesta?"}]}


def terminate_agent(state: State):
    print("[Bot] Terminando conversación")
    return {"messages": [{"role": "assistant", "content": "Gracias por tu tiempo. Finalizamos aquí."}]}


def analysis_agent(state: State):
    print("[Bot] Analizando respuestas finales")
    return {"messages": [{"role": "assistant", "content": "Gracias por tus respuestas. Estoy analizando la información... ✅"}]}

# =======================
# GRAFO
# =======================
graph_builder = StateGraph(State)
graph_builder.add_node("classifier", classify_message)
graph_builder.add_node("router", router)
graph_builder.add_node("next_question", next_question_agent)
graph_builder.add_node("redirect", redirect_agent)
graph_builder.add_node("terminate", terminate_agent)
graph_builder.add_node("analysis", analysis_agent)

graph_builder.add_edge(START, "classifier")
graph_builder.add_edge("classifier", "router")

graph_builder.add_conditional_edges(
    "router",
    lambda state: state.get("next"),
    {
        "next_question": "next_question",
        "redirect": "redirect",
        "terminate": "terminate",
        "analysis": "analysis",
    },
)

# 🚫 Quitamos los loops internos redirect→classifier / question→classifier
# porque el humano (input) controla el turno

graph_builder.add_edge("terminate", END)
graph_builder.add_edge("analysis", END)

graph = graph_builder.compile()

# =======================
# LOOP HUMANO
# =======================
def run_chatbot():
    questions = [
        "¿Cuál es tu nombre?",
        "¿En qué ciudad te interesa invertir?",
        "¿Qué presupuesto aproximado tienes?",
        "¿Buscas rentabilidad o revalorización?",
        "¿Prefieres una propiedad nueva o para reformar?",
        "¿Qué horizonte temporal tienes para invertir?",
        "¿Deseas financiar parte de la operación?"
    ]

    state = {
        "messages": [],
        "message_type": None,
        "current_question_index": 0,
        "questions": questions
    }

    print("Chatbot PropHero iniciado. Escribe 'exit' para salir.\n")

    # Primera pregunta
    print(f"Asistente: {questions[0]}")
    state["current_question_index"] = 1

    while True:
        user_input = input("Tú: ")
        if user_input.lower().strip() == "exit":
            print("Asistente: Adiós 👋")
            break

        state["messages"].append({"role": "user", "content": user_input})
        state = graph.invoke(state)

        # muestra respuesta del bot
        if state.get("messages"):
            last = state["messages"][-1]
            print(f"Asistente: {last.content}")

        # control de fin
        if state.get("message_type") == "terminate":
            print("Asistente: conversación finalizada.")
            break

        if state.get("current_question_index", 0) >= len(questions):
            print("Asistente: análisis completado ✅")
            break


if __name__ == "__main__":
    run_chatbot()
