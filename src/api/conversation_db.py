
import sqlite3
from datetime import datetime, timezone

DATABASE_PATH = "conversations.sqlite"


def initialize_conversation_db():

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                user_id TEXT NOT NULL,
                thread_id TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, thread_id)
            )
        """)

        connection.commit()


def save_conversation(user_id, thread_id, question):

    now = datetime.now(timezone.utc).isoformat()

    # Use the first question as the conversation title.
    title = question.strip().replace("\n", " ")

    if len(title) > 55:
        title = title[:52] + "..."

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.execute("""
            INSERT INTO conversations (
                user_id,
                thread_id,
                title,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?)

            ON CONFLICT(user_id, thread_id)
            DO UPDATE SET
                updated_at = excluded.updated_at
        """, (
            user_id,
            thread_id,
            title,
            now,
            now
        ))

        connection.commit()


def get_user_conversations(user_id):

    with sqlite3.connect(DATABASE_PATH) as connection:

        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                user_id,
                thread_id,
                title,
                created_at,
                updated_at
            FROM conversations
            WHERE user_id = ?
            ORDER BY updated_at DESC
        """, (user_id,)).fetchall()

        return [dict(row) for row in rows]
