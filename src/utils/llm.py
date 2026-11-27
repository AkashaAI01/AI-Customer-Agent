
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq


# Load environment variables
load_dotenv()


def get_llm():

    # Read Groq API key
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found in .env file!"
        )

    # Initialize Groq language model
    llm = ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0,
        groq_api_key=api_key
    )

    return llm


# ==========================================
# AUTOMATIC CHAT TITLE GENERATOR
# ==========================================

def generate_chat_title(customer_question):

    try:

        llm = get_llm()

        prompt = f"""
        You are a professional conversation title generator.

        Generate a short and meaningful title for this
        customer support conversation.

        Customer message:
        {customer_question}

        Rules:
        1. Maximum 5 words.
        2. Maximum 60 characters.
        3. Use clear and simple English.
        4. Do not use quotation marks.
        5. Do not include explanations.
        6. Return only the title.

        Title:
        """

        response = llm.invoke(prompt)

        title = response.content.strip()

        # Remove surrounding quotation marks
        title = title.strip('"').strip("'")

        # Limit title length
        title = title[:60].strip()

        # Fallback if title is empty
        if not title:

            return customer_question[:60]

        return title

    except Exception as error:

        print(f"Title generation error: {error}")

        return customer_question[:60]
