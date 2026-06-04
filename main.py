from dotenv import load_dotenv
from importlib.metadata import version
load_dotenv()
core_version=version("langchain-core")
lg_version=version("langgraph")
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

print(f"langchain-core version: {core_version}")
print(f"langgraph version: {lg_version}")

def main():
    llm_openai=ChatOpenAI(model_name="gpt-4o-mini", temperature=0)
    response_openai=llm_openai.invoke("Say 'Setup Complete' in one word")
    print(f"Response from ChatOpenAI: {response_openai}")

    llm_google_genai=ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    response_google_genai=llm_google_genai.invoke("Say 'Setup Complete' in five words")
    print(f"Response from ChatOpenAI: {response_google_genai}")


if __name__ == "__main__":
    main()
