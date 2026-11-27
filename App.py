
import streamlit as st

from src.embeddings.embedding_model import get_embedding_model
from src.vectorstore.chroma_store import load_vector_store
from src.rag.retriever import get_retriever
from src.rag.rag_chain import create_rag_chain
from src.utils.llm import (
    get_llm,
    generate_chat_title
)
from datetime import datetime
from st_copy import copy_button

from src.utils.chat_history import (
    initialize_database,
    create_conversation,
    save_message,
    save_message_feedback,
    get_conversations,
    get_messages,
    update_conversation_title,
    delete_conversation,
    update_user_message_and_clear_following
)


# ==========================================
# PAGE CONFIGURATION
# ==========================================


st.set_page_config(
    page_title="Trendora AI Support",
    page_icon="🧸",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ==========================================
# Sidebar & WELCOME SCREEN STYLING
# ==========================================

st.markdown("""
<style>

/* EXISTING CSS */

/* MAIN APPLICATION */
.stApp {
    background-color: #ffffff;
}

/* CHAT INPUT */
div[data-testid="stChatInput"] {
    border-radius: 18px;
}


/* ==========================================
   TRENDORA CHATGPT-STYLE SIDEBAR
========================================== */

/* SIDEBAR BACKGROUND */
section[data-testid="stSidebar"] {
    background-color: #f9f9f9;
    border-right: 1px solid #eeeeee;
}

/* SIDEBAR INNER SPACING */
section[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

/* SIDEBAR BRAND TITLE */
section[data-testid="stSidebar"] h1 {
    font-size: 23px;
    font-weight: 750;
    color: #202123;
    letter-spacing: -0.5px;
}

/* SIDEBAR SUBHEADINGS */
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-size: 15px;
    font-weight: 650;
    color: #444444;
    margin-top: 15px;
}

/* SIDEBAR CAPTIONS */
section[data-testid="stSidebar"] .stCaption {
    color: #858585;
    font-size: 12px;
}

/* SIDEBAR BUTTONS */
section[data-testid="stSidebar"] .stButton button {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 9px;
    color: #343541;
    font-size: 14px;
    font-weight: 450;
    text-align: left;
    min-height: 40px;
    padding: 8px 12px;
    transition: all 0.2s ease;
}

/* BUTTON HOVER */
section[data-testid="stSidebar"] .stButton button:hover {
    background-color: #ededed;
    border-color: #ededed;
    color: #171717;
}

/* BUTTON FOCUS */
section[data-testid="stSidebar"] .stButton button:focus {
    box-shadow: none;
    border-color: #d5d5d5;
}

/* SIDEBAR EXPANDERS */
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background-color: #ffffff;
    border: 1px solid #e5e5e5;
    border-radius: 10px;
}

/* SIDEBAR INPUTS */
section[data-testid="stSidebar"] input {
    border-radius: 9px;
}

/* SIDEBAR DIVIDERS */
section[data-testid="stSidebar"] hr {
    border-color: #e8e8e8;
    margin-top: 15px;
    margin-bottom: 15px;
}


/* ==========================================
            Welcome Screen CSS
========================================== */

/* WELCOME CONTAINER */
.trendora-welcome {
    text-align: center;
    padding: 65px 20px 25px 20px;
    max-width: 760px;
    margin: 0 auto;
}

/* WELCOME TITLE */
.trendora-welcome h1 {
    font-size: 36px;
    font-weight: 700;
    color: #202123;
    margin-bottom: 12px;
}

/* WELCOME DESCRIPTION */
.trendora-welcome p {
    font-size: 17px;
    color: #777777;
    line-height: 1.7;
}

/* SUGGESTION HEADING */
.suggestion-heading {
    text-align: center;
    font-size: 15px;
    font-weight: 600;
    color: #777777;
    margin-top: 25px;
    margin-bottom: 12px;
}

/* SUGGESTION BUTTONS */
div[data-testid="stMainBlockContainer"] .stButton button {
    min-height: 65px;
    border: 1px solid #e5e7eb;
    border-radius: 13px;
    background-color: #ffffff;
    color: #343541;
    text-align: left;
    padding: 12px 16px;
    white-space: normal;
}

div[data-testid="stMainBlockContainer"] .stButton button:hover {
    border-color: #b8b8c5;
    background-color: #f8f8fa;
    color: #202123;
}

/* SMALL SCREEN */
@media (max-width: 640px) {
    .trendora-welcome {
        padding: 35px 10px 15px 10px;
    }

    .trendora-welcome h1 {
        font-size: 27px;
    }

    .trendora-welcome p {
        font-size: 15px;
    }

    /* ==========================================
    PROFESSIONAL CHAT MESSAGE LAYOUT
    ========================================== */

    /* CHAT MESSAGE CONTAINER */
    div[data-testid="stChatMessage"] {
        max-width: 900px;
        width: 100%;
        margin-left: auto;
        margin-right: auto;
        padding: 18px 22px;
        border-radius: 14px;
        box-sizing: border-box;
    }

    /* SPACE BETWEEN MESSAGES */
    div[data-testid="stChatMessage"] {
        margin-bottom: 12px;
    }

    /* MESSAGE TEXT */
    div[data-testid="stChatMessage"] p {
        line-height: 1.7;
        font-size: 15px;
    }

    /* MOBILE RESPONSIVENESS */
    @media (max-width: 640px) {
        div[data-testid="stChatMessage"] {
            padding: 12px 10px;
            border-radius: 10px;
            margin-bottom: 8px;
        }

        div[data-testid="stChatMessage"] p {
            font-size: 14px;
        }
    }

}


/* ==========================================
   TRENDORA PROFESSIONAL CHAT COMPOSER
========================================== */

/* CHAT INPUT CONTAINER */
div[data-testid="stChatInput"] {
    max-width: 900px;
    margin-left: auto;
    margin-right: auto;
    border: 1px solid #e2e2e2;
    border-radius: 18px;
    background-color: #ffffff;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
    transition: border-color 0.2s ease,
                box-shadow 0.2s ease;
}

/* INPUT FOCUS */
div[data-testid="stChatInput"]:focus-within {
    border-color: #b8b8c5;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.07);
}

/* TEXT AREA */
div[data-testid="stChatInput"] textarea {
    font-size: 15px;
    line-height: 1.6;
    padding: 12px 14px;
}

/* PLACEHOLDER */
div[data-testid="stChatInput"] textarea::placeholder {
    color: #999999;
}

/* SEND BUTTON */
div[data-testid="stChatInput"] button {
    border-radius: 10px;
}

/* MOBILE */
@media (max-width: 640px) {

    div[data-testid="stChatInput"] {
        border-radius: 14px;
        margin-left: 5px;
        margin-right: 5px;
    }

    div[data-testid="stChatInput"] textarea {
        font-size: 14px;
    }
}


</style>
""", unsafe_allow_html=True)

# ==========================================
# INITIALIZE APPEARANCE MODE
# ==========================================

if "appearance_mode" not in st.session_state:
    st.session_state.appearance_mode = "Light"

# ==========================================
# DARK MODE STYLING
# ==========================================

if st.session_state.appearance_mode == "Dark":

    st.markdown("""
    <style>

    /* MAIN APPLICATION */
    .stApp {
        background-color: #212121;
        color: #eeeeee;
    }

    /* MAIN CONTENT */
    section[data-testid="stMain"] {
        background-color: #212121;
    }

    /* SIDEBAR */
    section[data-testid="stSidebar"] {
        background-color: #171717;
        border-right: 1px solid #333333;
    }

    /* HEADINGS */
    h1, h2, h3, h4, h5, h6 {
        color: #f5f5f5 !important;
    }

    /* NORMAL TEXT */
    p, label, span, li {
        color: #e0e0e0;
    }

    /* CAPTIONS */
    .stCaption {
        color: #aaaaaa !important;
    }

    /* CHAT MESSAGES */
    div[data-testid="stChatMessage"] {
        background-color: #2b2b2b;
        border: 1px solid #383838;
    }

    /* CHAT INPUT */
    div[data-testid="stChatInput"] {
        background-color: #303030;
        border: 1px solid #555555;
    }

    div[data-testid="stChatInput"] textarea {
        color: #ffffff;
        background-color: transparent;
    }

    div[data-testid="stChatInput"] textarea::placeholder {
        color: #aaaaaa;
    }

    /* INPUT FIELDS */
    div[data-testid="stSidebar"] input,
    div[data-testid="stSidebar"] textarea,
    div[data-testid="stSidebar"] [data-baseweb="input"] {
        background-color: #303030;
        color: #ffffff;
    }

    /* BUTTONS */
    .stButton button {
        background-color: #303030;
        color: #eeeeee;
        border-color: #444444;
    }

    .stButton button:hover {
        background-color: #404040;
        border-color: #666666;
        color: #ffffff;
    }

    /* EXPANDERS */
    div[data-testid="stExpander"] {
        background-color: #2b2b2b;
        border-color: #444444;
    }

    /* DIVIDERS */
    hr {
        border-color: #444444;
    }

    /* WELCOME SCREEN */
    .trendora-welcome h1 {
        color: #ffffff !important;
    }

    .trendora-welcome p,
    .suggestion-heading {
        color: #bbbbbb !important;
    }

    </style>
    """, unsafe_allow_html=True)



# ==========================================
# INITIALIZE DATABASE
# ==========================================

initialize_database()


# ==========================================
# LOAD RAG SYSTEM
# ==========================================

@st.cache_resource
def load_rag_system():

    embedding_model = get_embedding_model()

    vector_store = load_vector_store(
        embedding_model
    )

    retriever = get_retriever(
        vector_store,
        k=3
    )

    llm = get_llm()

    return create_rag_chain(retriever, llm)


# ==========================================
# SESSION STATE
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None

if "show_sidebar" not in st.session_state:
    st.session_state.show_sidebar = True

if "confirm_delete" not in st.session_state:
    st.session_state.confirm_delete = False

if "editing_message_id" not in st.session_state:
    st.session_state.editing_message_id = None

if "pending_edit_question" not in st.session_state:
    st.session_state.pending_edit_question = None

# ==========================================
# BUTTON QUESTION HELPER
# ==========================================

def ask_question(question):

    st.session_state.pending_question = question


# ==========================================
# SIDEBAR
# ==========================================

if st.session_state.show_sidebar:

    with st.sidebar:

        st.title("🧸 Trendora")

        st.caption("AI Customer Support Assistant")

        st.divider()

        st.subheader("🎨 Appearance")

        st.selectbox(
            "Choose Theme",
            ["Light", "Dark"],
            key="appearance_mode"
        )

        st.divider()

        st.divider()

        # NEW CHAT BUTTON

        st.subheader("💬 Chat Management")

        if st.button(
            "➕ New Chat",
            use_container_width=True
        ):

            st.session_state.messages = []

            st.session_state.confirm_delete = False

            st.session_state.current_conversation_id = None

            st.session_state.pop(
                "pending_question",
                None
            )

            st.rerun()

        st.caption(
            f"Messages in this chat: "
            f"{len(st.session_state.messages)}"
        )

        st.divider()

       

        # ==========================================
        # PREVIOUS CHATS
        # ==========================================

        st.subheader("🗂️ Previous Chats")

        # GET ALL CONVERSATIONS
        all_conversations = get_conversations()

        # SEARCH INPUT
        search_query = st.text_input(
            "Search conversations",
            placeholder="🔍 Search your chats...",
            key="chat_search"
        )

        # FILTER CONVERSATIONS
        if search_query.strip():

            conversations = [
                conversation
                for conversation in all_conversations
                if search_query.strip().casefold()
                in conversation["title"].casefold()
            ]

        else:

            conversations = all_conversations

        # DISPLAY SEARCH RESULTS
        if not conversations:

            if search_query.strip():

                st.caption("No matching conversations found.")

            else:

                st.caption("No previous chats yet.")

        else:

            for conversation in conversations:

                conversation_id = conversation["id"]

                title = conversation["title"]

                if st.button(
                    f"💬 {title}",
                    key=f"history_{conversation_id}",
                    use_container_width=True
                ):

                    st.session_state.current_conversation_id = (
                        conversation_id
                    )

                    st.session_state.messages = get_messages(
                        conversation_id
                    )

                    st.session_state.confirm_delete = False

                    st.session_state.pop(
                        "pending_question",
                        None
                    )

                    st.rerun()


        # ==========================================
        # MANAGE SELECTED CHAT
        # ==========================================

        selected_conversation = next(
            (
                conversation
                for conversation in conversations
                if conversation["id"]
                == st.session_state.current_conversation_id
            ),
            None
        )

        if selected_conversation:

            selected_id = selected_conversation["id"]

            with st.expander("⚙️ Manage Selected Chat"):

                new_title = st.text_input(
                    "Chat title",
                    value=selected_conversation["title"],
                    max_chars=60,
                    key=f"rename_{selected_id}"
                )

                # RENAME BUTTON

                if st.button(
                    "✏️ Save New Title",
                    key=f"save_title_{selected_id}",
                    use_container_width=True
                ):

                    if not new_title.strip():

                        st.error("Title cannot be empty!")

                    else:

                        update_conversation_title(
                            selected_id,
                            new_title
                        )

                        st.success("Chat renamed successfully!")

                        st.rerun()


                st.divider()

                # DELETE BUTTON

                if st.button(
                    "🗑️ Delete This Chat",
                    key=f"delete_{selected_id}",
                    use_container_width=True
                ):

                    st.session_state.confirm_delete = True

                # DELETE CONFIRMATION

                if st.session_state.confirm_delete:

                    st.warning(
                        "Are you sure? This conversation "
                        "and all its messages will be permanently deleted."
                    )

                    col1, col2 = st.columns(2)

                    with col1:

                        if st.button(
                            "Yes, Delete",
                            key=f"confirm_{selected_id}",
                            type="primary",
                            use_container_width=True
                        ):

                            delete_conversation(selected_id)

                            st.session_state.messages = []

                            st.session_state.current_conversation_id = None

                            st.session_state.confirm_delete = False

                            st.success("Conversation deleted!")

                            st.rerun()

                    with col2:

                        if st.button(
                            "Cancel",
                            key=f"cancel_{selected_id}",
                            use_container_width=True
                        ):

                            st.session_state.confirm_delete = False

                            st.rerun()

        # ABOUT TRENDORA

        st.subheader("🏪 About Trendora")

        st.write(
            "Trendora is your destination for "
            "toys and fun products."
        )

        st.divider()

        # QUICK QUESTIONS

        st.subheader("🤖 Quick Questions")

        quick_questions = {

            "🧸 Product Information":
                "Tell me about Trendora's products.",

            "📦 Order Tracking":
                "How can I track my order?",

            "🚚 Delivery Information":
                "What are Trendora's delivery details?",

            "💳 Payment Methods":
                "What payment methods does Trendora accept?",

            "🔄 Returns & Refunds":
                "What is Trendora's return policy?",

            "📋 Company Policies":
                "What are Trendora's company policies?"

        }

        for label, question in quick_questions.items():

            if st.button(
                label,
                use_container_width=True,
                key=f"quick_{label}"
            ):

                ask_question(question)

        st.divider()

        st.caption(
            "Trendora AI Support | Powered by RAG"
        )


# ==========================================
# MAIN PAGE
# ==========================================

st.title("🧸 Trendora AI Customer Support")

st.caption(
    "Welcome to Trendora! Ask me anything "
    "about our toys, orders, delivery, and policies."
)

st.divider()





# ==========================================
# MODERN TRENDORA WELCOME SCREEN
# ==========================================

if not st.session_state.messages:

    # WELCOME MESSAGE
    st.markdown("""
<div class="trendora-welcome">

<h1>Welcome to Trendora!</h1>

<p>
Your friendly AI shopping assistant.
Ask me anything about our toys, orders,
delivery, payments and return policies.
</p>

</div>
""", unsafe_allow_html=True)

    # SUGGESTED QUESTIONS HEADING
    st.markdown(
        '<div class="suggestion-heading">'
        'Not sure where to start? Try these questions'
        '</div>',
        unsafe_allow_html=True
    )

    # SUGGESTED QUESTIONS
    suggested_questions = [
        "🧸 Tell me about Trendora's products.",
        "📦 How can I track my order?",
        "🚚 What are your delivery details?",
        "💳 Which payment methods do you accept?",
        "🔄 What is your return policy?",
        "📋 Tell me about Trendora's policies."
    ]

    # DISPLAY QUESTIONS IN TWO COLUMNS
    col1, col2 = st.columns(2)

    for index, question in enumerate(suggested_questions):

        target_column = col1 if index % 2 == 0 else col2

        with target_column:

            if st.button(
                question,
                key=f"suggested_{index}",
                use_container_width=True
            ):
                ask_question(question)


# ==========================================
# DISPLAY CHAT HISTORY - PROFESSIONAL LAYOUT
# ==========================================

for message_index, message in enumerate(st.session_state.messages):

    # ======================================
    # USER MESSAGE - RIGHT SIDE
    # ======================================

    if message["role"] == "user":

        left_space, right_content = st.columns([0.2, 0.8])

        with right_content:

            with st.chat_message("user"):

                st.markdown(message["content"])

                if message.get("created_at"):

                    message_time = datetime.fromisoformat(
                        message["created_at"]
                    )

                    st.caption(
                        message_time.strftime("%d %b %Y, %I:%M %p")
                    )

                # EDIT CUSTOMER MESSAGE

                if st.button(
                    "✏️ Edit",
                    key=f"edit_message_{message['id']}"
                ):

                    st.session_state.editing_message_id = (
                        message["id"]
                    )

                    st.rerun()

    # ======================================
    # AI MESSAGE - LEFT SIDE
    # ======================================

    elif message["role"] == "assistant":

        left_content, right_space = st.columns([0.8, 0.2])

        with left_content:

            with st.chat_message("assistant"):

                st.markdown(message["content"])

                # MESSAGE TIMESTAMP
                if message.get("created_at"):

                    message_time = datetime.fromisoformat(
                        message["created_at"]
                    )

                    st.caption(
                        message_time.strftime("%d %b %Y, %I:%M %p")
                    )

                # DISPLAY SOURCES
                sources = message.get("sources", [])

                if sources:

                    with st.expander("📚 View Sources"):

                        for source in sources:

                            st.write(
                                f"**Document:** {source['source']}"
                            )

                            st.write(
                                f"**Page:** {source['page']}"
                            )

                            st.divider()

                # COPY AND FEEDBACK - SAME ROW

                copy_col, feedback_col = st.columns(
                    [0.15, 0.85],
                    vertical_alignment="center"
                )

                # COPY BUTTON
                with copy_col:

                    copy_button(
                        message["content"],
                        tooltip="Copy response",
                        copied_label="Copied!",
                        key=f"copy_message_{message_index}"
                    )

                # FEEDBACK BUTTONS
                feedback_key = f"feedback_{message['id']}"

                # RESTORE PREVIOUS FEEDBACK
                if (
                    feedback_key not in st.session_state
                    and message.get("feedback") is not None
                ):

                    st.session_state[feedback_key] = (
                        message["feedback"]
                    )

                with feedback_col:

                    feedback = st.feedback(
                        "thumbs",
                        key=feedback_key
                    )

                # SAVE FEEDBACK
                if (
                    feedback is not None
                    and feedback != message.get("feedback")
                ):

                    save_message_feedback(
                        message["id"],
                        feedback
                    )

                    st.session_state.messages = get_messages(
                        st.session_state.current_conversation_id
                    )

                    st.rerun()

                # FEEDBACK CONFIRMATION
                if feedback == 1:

                    st.caption(
                        "Thanks! You found this response helpful. 👍"
                    )

                elif feedback == 0:

                    st.caption(
                        "Thanks for your feedback. We'll improve! 👎"
                    )



# ==========================================
# EDIT CUSTOMER MESSAGE
# ==========================================

if st.session_state.editing_message_id is not None:

    editing_message = next(
        (
            message
            for message in st.session_state.messages
            if message["id"]
            == st.session_state.editing_message_id
        ),
        None
    )

    if editing_message:

        st.divider()

        st.subheader("✏️ Edit Your Message")

        edited_content = st.text_area(
            "Update your question",
            value=editing_message["content"],
            key=f"edit_content_{editing_message['id']}"
        )

        edit_col1, edit_col2 = st.columns(2)

        
        with edit_col1:

            if st.button(
                "💾 Save Changes",
                use_container_width=True
            ):

                if not edited_content.strip():
                    st.error("Message cannot be empty!")

                else:
                    try:
                        # Save edited question in database
                        update_user_message_and_clear_following(
                            st.session_state.current_conversation_id,
                            editing_message["id"],
                            edited_content
                        )

                        # Store question for regeneration
                        st.session_state.pending_edit_question = (
                            edited_content.strip()
                        )

                        # Reload updated conversation
                        st.session_state.messages = get_messages(
                            st.session_state.current_conversation_id
                        )

                        # Exit edit mode
                        st.session_state.editing_message_id = None

                        st.rerun()

                    except Exception as error:
                        print(f"Edit message error: {error}")
                        st.error(
                            "Unable to update your message. Please try again."
                        )


        with edit_col2:

            if st.button(
                "Cancel",
                use_container_width=True
            ):

                st.session_state.editing_message_id = None

                st.rerun()




# ==========================================
# REGENERATE AI RESPONSE AFTER MESSAGE EDIT
# ==========================================

if st.session_state.pending_edit_question is not None:

    edited_question = st.session_state.pending_edit_question

    conversation_id = st.session_state.current_conversation_id

    with st.spinner("🧸 Trendora AI is generating a fresh response..."):

        try:
            # Load existing RAG system
            rag_chain = load_rag_system()

            # Generate fresh AI response
            result = rag_chain(edited_question)

            answer = result["answer"]
            sources = result["sources"]

            # Save only the new assistant response
            save_message(
                conversation_id,
                "assistant",
                answer,
                sources
            )

            # Clear pending question after successful save
            st.session_state.pending_edit_question = None

            # Reload updated conversation
            st.session_state.messages = get_messages(
                conversation_id
            )

            st.rerun()

        except Exception as error:

            print(f"Regeneration error: {error}")

            st.error(
                "Sorry! The new AI response could not be generated."
            )

            if st.button("🔄 Retry Generation"):
                st.rerun()

            st.stop()

# ==========================================
# CUSTOMER INPUT
# ==========================================

customer_question = st.chat_input(
    "Message Trendora AI..."
)


# ==========================================
# HANDLE BUTTON QUESTIONS
# ==========================================

if st.session_state.get("pending_question"):

    customer_question = st.session_state.pop(
        "pending_question"
    )


# ==========================================
# GENERATE AND SAVE RESPONSE
# ==========================================

if customer_question:


    # CREATE CONVERSATION IF THIS IS A NEW CHAT

    if st.session_state.current_conversation_id is None:

        # GENERATE AUTOMATIC CHAT TITLE
        chat_title = generate_chat_title(
            customer_question
        )

        # CREATE CONVERSATION WITH GENERATED TITLE
        st.session_state.current_conversation_id = (
            create_conversation(chat_title)
        )

    conversation_id = (
        st.session_state.current_conversation_id
    )

    # SAVE CUSTOMER MESSAGE IN SESSION

    user_message = {
        "role": "user",
        "content": customer_question
    }

    st.session_state.messages.append(user_message)

    # SAVE CUSTOMER MESSAGE IN DATABASE

    save_message(
        conversation_id,
        "user",
        customer_question
    )

    # GENERATE AI ANSWER

    with st.spinner("🧸 Trendora AI is thinking..."):

        try:

            rag_chain = load_rag_system()

            result = rag_chain(customer_question)

            answer = result["answer"]

            sources = result["sources"]

        except Exception as error:

            print(f"Application error: {error}")

            answer = (
                "Sorry! Something went wrong while "
                "processing your question. Please try again."
            )

            sources = []

    # SAVE ASSISTANT MESSAGE IN SESSION

    assistant_message = {
        "role": "assistant",
        "content": answer,
        "sources": sources
    }

    st.session_state.messages.append(assistant_message)

    # SAVE ASSISTANT MESSAGE IN DATABASE

    save_message(
        conversation_id,
        "assistant",
        answer,
        sources
    )

    # RELOAD MESSAGES WITH DATABASE TIMESTAMPS

    st.session_state.messages = get_messages(
        conversation_id
    )

    # REFRESH APPLICATION

    st.rerun() 
