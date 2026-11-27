
import sqlite3
import json

from pathlib import Path
from uuid import uuid4
from datetime import datetime


# ==========================================
# DATABASE LOCATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATABASE_DIR = BASE_DIR / "Data"

DATABASE_PATH = DATABASE_DIR / "chat_history.db"


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():

    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


# ==========================================
# INITIALIZE DATABASE
# ==========================================

def initialize_database():

    connection = get_connection()

    try:

        with connection:

            connection.execute("""
                CREATE TABLE IF NOT EXISTS conversations (

                    id TEXT PRIMARY KEY,

                    title TEXT NOT NULL,

                    created_at TEXT NOT NULL,

                    updated_at TEXT NOT NULL

                )
            """)

            connection.execute("""
                CREATE TABLE IF NOT EXISTS messages (

                    id INTEGER PRIMARY KEY AUTOINCREMENT,

                    conversation_id TEXT NOT NULL,

                    role TEXT NOT NULL,

                    content TEXT NOT NULL,

                    sources TEXT,

                    created_at TEXT NOT NULL,

                    FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE

                )
            """)
            
            # CREATE MESSAGE FEEDBACK TABLE
            connection.execute("""
                CREATE TABLE IF NOT EXISTS message_feedback (

                    message_id INTEGER PRIMARY KEY,

                    feedback INTEGER NOT NULL
                    CHECK (feedback IN (0, 1)),

                    created_at TEXT NOT NULL,

                    FOREIGN KEY (message_id)
                    REFERENCES messages(id)
                    ON DELETE CASCADE

                )
            """)

    finally: 

        connection.close()


# ==========================================
# CREATE NEW CONVERSATION
# ==========================================

def create_conversation(title):

    conversation_id = str(uuid4())

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    connection = get_connection()

    try:

        with connection:

            connection.execute(
                """
                INSERT INTO conversations
                (id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    title[:60],
                    current_time,
                    current_time
                )
            )

    finally:

        connection.close()

    return conversation_id


# ==========================================
# SAVE MESSAGE
# ==========================================

def save_message(conversation_id, role, content, sources=None):

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    sources_json = json.dumps(
        sources or [],
        ensure_ascii=False
    )

    connection = get_connection()

    try:

        with connection:

            cursor = connection.execute(
                """
                INSERT INTO messages
                (
                    conversation_id,
                    role,
                    content,
                    sources,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    sources_json,
                    current_time
                )
            )

            # Get newly created message ID
            message_id = cursor.lastrowid

            connection.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
                """,
                (current_time, conversation_id)
            )

        return message_id

    finally:

        connection.close()

# ==========================================
# GET ALL PREVIOUS CONVERSATIONS
# ==========================================

def get_conversations():

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:

        connection.close()


# ==========================================
# LOAD MESSAGES FROM A CONVERSATION
# ==========================================

def get_messages(conversation_id):

    connection = get_connection()

    try:

        rows = connection.execute(
            """
            SELECT
                m.id,
                m.role,
                m.content,
                m.sources,
                m.created_at,
                mf.feedback

            FROM messages AS m

            LEFT JOIN message_feedback AS mf
            ON m.id = mf.message_id

            WHERE m.conversation_id = ?

            ORDER BY m.id ASC
            """,
            (conversation_id,)
        ).fetchall()

        messages = []

        for row in rows:

            messages.append({
                "id": row["id"],
                "role": row["role"],
                "content": row["content"],
                "sources": json.loads(row["sources"] or "[]"),
                "created_at": row["created_at"],
                "feedback": row["feedback"]
            })

        return messages

    finally:

        connection.close()


# ==========================================
# SAVE MESSAGE FEEDBACK
# ==========================================

def save_message_feedback(message_id, feedback):

    # Validate message ID
    if (
        not isinstance(message_id, int)
        or isinstance(message_id, bool)
        or message_id <= 0
    ):
        raise ValueError("Invalid message ID!")

    # Validate feedback value
    if (
        not isinstance(feedback, int)
        or isinstance(feedback, bool)
        or feedback not in (0, 1)
    ):
        raise ValueError("Feedback must be 0 or 1!")

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    connection = get_connection()

    try:

        with connection:

            # Verify that the message exists and is an AI response
            message = connection.execute(
                """
                SELECT id
                FROM messages
                WHERE id = ? AND role = 'assistant'
                """,
                (message_id,)
            ).fetchone()

            if message is None:
                raise ValueError("Assistant message does not exist!")

            # Insert new feedback or update existing feedback
            connection.execute(
                """
                INSERT INTO message_feedback
                (message_id, feedback, created_at)
                VALUES (?, ?, ?)

                ON CONFLICT(message_id)
                DO UPDATE SET
                    feedback = excluded.feedback,
                    created_at = excluded.created_at
                """,
                (
                    message_id,
                    feedback,
                    current_time
                )
            )

    finally:

        connection.close()


# ==========================================
# RENAME CONVERSATION
# ==========================================

def update_conversation_title(conversation_id, new_title):

    new_title = new_title.strip()

    if not new_title:
        raise ValueError("Chat title cannot be empty!")

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    connection = get_connection()

    try:

        with connection:

            connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    new_title[:60],
                    current_time,
                    conversation_id
                )
            )

    finally:

        connection.close()


# ==========================================
# DELETE CONVERSATION
# ==========================================

def delete_conversation(conversation_id):

    connection = get_connection()

    try:

        with connection:

            connection.execute(
                """
                DELETE FROM conversations
                WHERE id = ?
                """,
                (conversation_id,)
            )

    finally:

        connection.close()


# ==========================================
# EDIT USER MESSAGE AND CLEAR FOLLOWING MESSAGES
# ==========================================

def update_user_message_and_clear_following(
    conversation_id,
    message_id,
    new_content
):

    new_content = new_content.strip()

    if not new_content:
        raise ValueError("Message cannot be empty!")

    current_time = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    connection = get_connection()

    try:

        with connection:

            # VERIFY THAT THE MESSAGE EXISTS
            # AND BELONGS TO THIS CONVERSATION

            message = connection.execute(
                """
                SELECT id
                FROM messages
                WHERE id = ?
                AND conversation_id = ?
                AND role = 'user'
                """,
                (message_id, conversation_id)
            ).fetchone()

            if message is None:

                raise ValueError(
                    "User message does not exist!"
                )

            # UPDATE THE EXISTING USER MESSAGE

            connection.execute(
                """
                UPDATE messages
                SET content = ?
                WHERE id = ?
                AND conversation_id = ?
                """,
                (
                    new_content,
                    message_id,
                    conversation_id
                )
            )

            # DELETE ALL FOLLOWING MESSAGES

            connection.execute(
                """
                DELETE FROM messages
                WHERE conversation_id = ?
                AND id > ?
                """,
                (
                    conversation_id,
                    message_id
                )
            )

            # UPDATE CONVERSATION ACTIVITY TIME

            connection.execute(
                """
                UPDATE conversations
                SET updated_at = ?
                WHERE id = ?
                """,
                (
                    current_time,
                    conversation_id
                )
            )

    finally:

        connection.close()
