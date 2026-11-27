
from src.utils.llm import get_llm


# Step 1: Initialize LLM
llm = get_llm()


# Step 2: Send a test question
response = llm.invoke(
    "Explain what a toy is in two simple sentences."
)


# Step 3: Display response
print("\n========== GROQ TEST ==========")

print("Model response:")
print(response.content)


print("\nGroq connection test completed successfully!")
