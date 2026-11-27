
from src.utils.llm import generate_chat_title

question = "How can I track my order?"

title = generate_chat_title(question)

print("Customer Question:", question)
print("Generated Title:", title)
