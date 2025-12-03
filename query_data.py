import argparse
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()
    query_text = args.query_text

    # Setup the Database
    embedding_function = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

    # 2. Search the DB

    # We are asking it to retrieve 10 chunks instead of 3 so it doesn't miss the answer.
    results = db.similarity_search_with_relevance_scores(query_text, k=10)
    
    if len(results) == 0:
        print(f"Unable to find matching results.")
        return

    # Combine the text
    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    
    # --- DEBUG PRINT ---
   
    print("\n--- Context the AI is reading (First 500 chars) ---")
    print(context_text[:500])
    print("---------------------------------------------------\n")

    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text, question=query_text)
    
    
    model = ChatGoogleGenerativeAI(model="gemini-2.5-pro") 
    
    response = model.invoke(prompt)
    
    print(f"Response: {response.content}")

if __name__ == "__main__":
    main()