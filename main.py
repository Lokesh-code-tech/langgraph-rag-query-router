from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter, Language
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma
from langgraph.graph import START, END, StateGraph
from typing import TypedDict, Annotated, Literal
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from langchain_classic.prompts import PromptTemplate
from pydantic import BaseModel, Field

def create_vector_db(document):
    loader = PyPDFLoader(document)
    docs = loader.load()

    splitter = SemanticChunker(
        OpenAIEmbeddings(),
        breakpoint_threshold_type="standard_deviation",
        breakpoint_threshold_amount=2
    )

    chunks = splitter.split_documents(docs)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=OpenAIEmbeddings(),
        persist_directory="my_chroma_db",
        collection_name="sample"
    )

    print("DB created and saved!")

def is_vector_db_ready():
    try:
        vector_store = Chroma(
            persist_directory="my_chroma_db",
            collection_name="sample",
            embedding_function=OpenAIEmbeddings()
        )

        return vector_store._collection.count() > 0
    except Exception:
        return False
    

def load_vector_store():
    return Chroma(
        persist_directory="my_chroma_db",
        collection_name="sample",
        embedding_function=OpenAIEmbeddings()
    )

vector_store = load_vector_store()
retriever = vector_store.as_retriever(search_kwargs={"k": 8})


class RouteOutput(BaseModel):
    route: Literal["rag","direct"] = Field(..., description="If document needed then rag else direct")


classifier_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
    Decide whether the question requires document retrieval or not.

    If it needs document context → rag  
    If it can be answered directly → direct

    Question: {question}"""
)

rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant.

Answer the question ONLY using the provided context.

Rules:
- Do NOT use outside knowledge
- If the answer is not in the context, say "I don't know"
- Be concise and accurate

Context:
{context}

Question:
{question}
"""
)

direct_prompt = PromptTemplate(
    input_variables=["question"],
    template="""
    You are a helpful assistant. Answer the below question, if you don't know about it. Say you don't know.
    Question:
    {question}
    """)

model = ChatOpenAI()

structured_model  = model.with_structured_output(RouteOutput)
classifier_chain = classifier_prompt | structured_model 
rag_chain = rag_prompt | model
direct_chain = direct_prompt | model

class ChatState(TypedDict):
    question:str
    route:Literal["rag", "direct"]
    documents:list
    answer:str

def classifier_node(state:ChatState):
    question = state['question']
    output = classifier_chain.invoke({"question":question})
    return {"route":output.route}

def rag_node(state:ChatState):
    docs= retriever.invoke(state['question'])
    documents = "\n\n".join(doc.page_content for doc in docs)
    output = rag_chain.invoke({"question":state['question'], "context":documents}).content
    return {"answer":output, "documents":docs}

def direct_node(state:ChatState):
    output = direct_chain.invoke({"question":state['question']}).content
    return {"answer":output}

def condition(state:ChatState):
    if state['route']=='rag':
        return "rag_node"
    else:
        return "direct_node"




graph = StateGraph(ChatState)
graph.add_node("classifier_node",classifier_node)
graph.add_node("rag_node",rag_node)
graph.add_node("direct_node",direct_node)

graph.add_edge(START, "classifier_node")
graph.add_conditional_edges("classifier_node",condition, {"rag_node":"rag_node","direct_node":"direct_node"})
graph.add_edge("direct_node", END)
graph.add_edge("rag_node", END)

chatbot = graph.compile()


if __name__ == "__main__":
    if not is_vector_db_ready():
        print("Creating vector database...")
        create_vector_db("Building Machine Learning Systems with Python - Second Edition.pdf")
    else:
        print("Vector database already exists. Skipping creation.")

    result = chatbot.invoke({
        "question": "According to the document, What is Regression?"
    })

    print(result["answer"])











