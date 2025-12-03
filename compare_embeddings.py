from langchain_google_genai import GoogleGenerativeAIEmbeddings # <--- Changed
from langchain.evaluation import load_evaluator
from dotenv import load_dotenv
import os

load_dotenv()

def main():
   
    embedding_function = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vector = embedding_function.embed_query("apple")
    print(f"Vector for 'apple': {vector}")
    print(f"Vector length: {len(vector)}")

   
    evaluator = load_evaluator("pairwise_embedding_distance")
    words = ("apple", "iphone")
    
    
    x = evaluator.evaluate_string_pairs(
        prediction=words[0], 
        prediction_b=words[1], 
        embedding=embedding_function
    )
    print(f"Comparing ({words[0]}, {words[1]}): {x}")

if __name__ == "__main__":
    main()