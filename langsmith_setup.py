"""
LangSmith Observability and Setup
Production monitoring for LangChain/LangGraph
"""

import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

load_dotenv()

# Enable LangSmith tracing
os.environ["LANGSMITH_TRACING"] = "true"
os.environ["LANGSMITH_PROJECT"] = "multi-agent-research-system"


@traceable(name="basic_traceable")
def demo_basic_tracing():
    """Basic LangSmith tracing"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in one sentence"
    )

    chain = prompt | llm | StrOutputParser()

    print("Basic Tracing Demo:\n")
    print("Running chain with LangSmith tracing enabled...")

    result = chain.invoke({"topic": "machine learning"})

    print(f"Result: {result}")
    print("\nCheck LangSmith dashboard for trace details.")


@traceable(name="named_runs_demo", tags=["production", "summarization"])
def demo_named_runs():
    """Name your runs for easier identification"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    prompt = ChatPromptTemplate.from_template("Summarize: {text}")
    chain = prompt | llm | StrOutputParser()

    print("\nNamed Runs Demo:\n")

    result = chain.invoke({
        "text": "LangSmith provides observability for LLM applications."
    })

    print(f"Result: {result}")


@traceable(
    name="metadata_demo",
    tags=["metadata", "user-request"]
)
def demo_trace_with_metadata(user_id: str, request_type: str):
    """Add metadata to traces for filtering"""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    result = llm.invoke(
        f"Hello from user {user_id}",
        config={
            "metadata": {
                "user_id": user_id,
                "request_type": request_type,
            }
        }
    )

    print("\nMetadata Demo:\n")
    print(f"Result: {result.content}")

    return result.content


if __name__ == "__main__":
    demo_basic_tracing()
    demo_named_runs()
    demo_trace_with_metadata(
        user_id="user_123",
        request_type="greetings"
    )