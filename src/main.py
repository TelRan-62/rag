import ollama
import psycopg

from pgvector import Vector
from pgvector.psycopg import register_vector


DB_URL = (
    "postgresql://"
    "rag_user:rag_password"
    "@localhost:5432/"
    "rag_homework"
)

EMBEDDING_MODEL = "embeddinggemma"

EMBEDDING_DIMENSION = 768

DEFAULT_TOP_K = 3


DOCUMENTS = [
    {
        "title": "Python asyncio",
        "category": "Python",
        "content": (
            "Python asyncio allows coroutines to cooperate through "
            "an event loop. A coroutine can yield control while waiting "
            "for network or other I/O operations."
        ),
    },
    {
        "title": "Python threading",
        "category": "Python",
        "content": (
            "The threading module allows a Python application to execute "
            "multiple threads inside one process. Threads are useful for "
            "many I/O-bound workloads."
        ),
    },
    {
        "title": "Python multiprocessing",
        "category": "Python",
        "content": (
            "The multiprocessing module creates separate Python processes. "
            "It can be useful for CPU-bound workloads because separate "
            "processes do not share the same Python GIL."
        ),
    },
    {
        "title": "Python virtual environments",
        "category": "Python",
        "content": (
            "A Python virtual environment isolates project dependencies "
            "from packages installed in other Python projects."
        ),
    },
    {
        "title": "Python decorators",
        "category": "Python",
        "content": (
            "A decorator wraps a function or class and can add behavior "
            "without directly changing the original implementation."
        ),
    },
    {
        "title": "FastAPI",
        "category": "Backend",
        "content": (
            "FastAPI is a Python framework for building HTTP APIs. "
            "It supports type hints, automatic validation, OpenAPI "
            "documentation and asynchronous request handlers."
        ),
    },
    {
        "title": "REST API",
        "category": "Backend",
        "content": (
            "A REST API exposes resources through HTTP endpoints and "
            "commonly uses methods such as GET, POST, PUT, PATCH and DELETE."
        ),
    },
    {
        "title": "HTTP GET",
        "category": "Backend",
        "content": (
            "HTTP GET is normally used to retrieve a representation "
            "of a resource without modifying the resource."
        ),
    },
    {
        "title": "HTTP POST",
        "category": "Backend",
        "content": (
            "HTTP POST is commonly used to submit data to a server "
            "or create a new resource."
        ),
    },
    {
        "title": "HTTP status codes",
        "category": "Backend",
        "content": (
            "HTTP status codes describe the result of a request. "
            "For example, 200 means success, 404 means not found "
            "and 500 indicates a server error."
        ),
    },
    {
        "title": "PostgreSQL transactions",
        "category": "Database",
        "content": (
            "A PostgreSQL transaction groups several database operations "
            "into a single logical unit. COMMIT makes all changes permanent, "
            "while ROLLBACK cancels them."
        ),
    },
    {
        "title": "PostgreSQL indexes",
        "category": "Database",
        "content": (
            "A PostgreSQL index can make database queries faster by allowing "
            "the database engine to locate rows without scanning the whole table."
        ),
    },
    {
        "title": "PostgreSQL primary key",
        "category": "Database",
        "content": (
            "A primary key uniquely identifies a row in a relational table. "
            "Primary key values must be unique and cannot be NULL."
        ),
    },
    {
        "title": "PostgreSQL foreign key",
        "category": "Database",
        "content": (
            "A foreign key creates a relationship between tables and can "
            "ensure that referenced rows exist in another table."
        ),
    },
    {
        "title": "PostgreSQL JSONB",
        "category": "Database",
        "content": (
            "PostgreSQL JSONB stores JSON data in a binary representation "
            "that supports indexing and efficient querying of JSON fields."
        ),
    },
    {
        "title": "MongoDB documents",
        "category": "Database",
        "content": (
            "MongoDB stores data as flexible BSON documents instead of "
            "requiring every record to follow a traditional relational table schema."
        ),
    },
    {
        "title": "MongoDB collections",
        "category": "Database",
        "content": (
            "MongoDB organizes documents into collections. "
            "A collection is conceptually similar to a table in a relational database."
        ),
    },
    {
        "title": "MongoDB indexes",
        "category": "Database",
        "content": (
            "MongoDB indexes improve query performance by reducing the number "
            "of documents that must be scanned."
        ),
    },
    {
        "title": "Docker containers",
        "category": "DevOps",
        "content": (
            "Docker containers package an application together with its "
            "runtime dependencies into an isolated environment."
        ),
    },
    {
        "title": "Docker images",
        "category": "DevOps",
        "content": (
            "A Docker image is an immutable template used to create containers. "
            "Images are usually built from Dockerfiles."
        ),
    },
    {
        "title": "Docker volumes",
        "category": "DevOps",
        "content": (
            "Docker volumes provide persistent storage that can survive "
            "container removal and recreation."
        ),
    },
    {
        "title": "Docker Compose",
        "category": "DevOps",
        "content": (
            "Docker Compose defines and runs multi-container applications "
            "using a YAML configuration file."
        ),
    },
    {
        "title": "React components",
        "category": "Frontend",
        "content": (
            "React applications are built from reusable components "
            "that describe parts of the user interface."
        ),
    },
    {
        "title": "React state",
        "category": "Frontend",
        "content": (
            "React state stores information that can change while a component "
            "is running. Updating state can cause the component to render again."
        ),
    },
    {
        "title": "React useEffect",
        "category": "Frontend",
        "content": (
            "The React useEffect hook is used to synchronize a component "
            "with external systems such as network requests, timers or subscriptions."
        ),
    },
    {
        "title": "Redux Toolkit",
        "category": "Frontend",
        "content": (
            "Redux Toolkit provides utilities for managing shared application state "
            "and reduces the boilerplate traditionally associated with Redux."
        ),
    },
    {
        "title": "RTK Query",
        "category": "Frontend",
        "content": (
            "RTK Query manages communication with server APIs and provides "
            "request caching, loading state and automatic cache invalidation."
        ),
    },
    {
        "title": "Git commits",
        "category": "Tools",
        "content": (
            "A Git commit records a snapshot of changes in a repository "
            "and stores it in the project's version history."
        ),
    },
    {
        "title": "Git branches",
        "category": "Tools",
        "content": (
            "A Git branch is an independent line of development that allows "
            "changes to be developed without immediately modifying another branch."
        ),
    },
    {
        "title": "Git merge",
        "category": "Tools",
        "content": (
            "Git merge combines changes from one development branch "
            "into another branch."
        ),
    },
]


def create_embedding(
    text: str,
) -> Vector:

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=text,
    )

    return Vector(
        response["embeddings"][0]
    )


def init_database() -> None:

    with psycopg.connect(
        DB_URL,
        autocommit=True,
    ) as conn:

        conn.execute(
            "CREATE EXTENSION IF NOT EXISTS vector"
        )

        register_vector(conn)

        conn.execute(
            "DROP TABLE IF EXISTS documents"
        )

        conn.execute(
            f"""
            CREATE TABLE documents (
                id BIGSERIAL PRIMARY KEY,
                title TEXT NOT NULL,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding VECTOR({EMBEDDING_DIMENSION}) NOT NULL
            )
            """
        )


def index_documents(
    documents: list[dict],
) -> None:

    texts = [
        document["content"]
        for document in documents
    ]

    response = ollama.embed(
        model=EMBEDDING_MODEL,
        input=texts,
    )

    embeddings = (
        response["embeddings"]
    )

    with psycopg.connect(
        DB_URL,
        autocommit=True,
    ) as conn:

        register_vector(conn)

        for document, embedding in zip(
            documents,
            embeddings,
        ):

            conn.execute(
                """
                INSERT INTO documents (
                    title,
                    category,
                    content,
                    embedding
                )
                VALUES (%s, %s, %s, %s)
                """,
                (
                    document["title"],
                    document["category"],
                    document["content"],
                    Vector(embedding),
                ),
            )


def semantic_search(
    query: str,
    limit: int = DEFAULT_TOP_K,
) -> list[tuple]:

    query_embedding = (
        create_embedding(query)
    )

    with psycopg.connect(
        DB_URL
    ) as conn:

        register_vector(conn)

        result = conn.execute(
            """
            SELECT
                id,
                title,
                category,
                content,
                embedding <=> %s
                    AS cosine_distance
            FROM documents
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (
                query_embedding,
                query_embedding,
                limit,
            ),
        )

        return result.fetchall()


def keyword_search(
    keyword: str,
) -> list[tuple]:

    pattern = f"%{keyword}%"

    with psycopg.connect(
        DB_URL
    ) as conn:

        result = conn.execute(
            """
            SELECT
                id,
                title,
                category,
                content
            FROM documents
            WHERE
                title ILIKE %s
                OR content ILIKE %s
            """,
            (
                pattern,
                pattern,
            ),
        )

        return result.fetchall()


def print_semantic_results(
    results: list[tuple],
) -> None:

    for (
        document_id,
        title,
        category,
        content,
        distance,
    ) in results:

        similarity = (
            1 - distance
        )

        print()
        print(
            f"[{document_id}] {title}"
        )

        print(
            f"Category: {category}"
        )

        print(
            f"Similarity: "
            f"{similarity:.4f}"
        )

        print(content)


def print_keyword_results(
    results: list[tuple],
) -> None:

    if not results:
        print(
            "No keyword results."
        )
        return

    for (
        document_id,
        title,
        category,
        content,
    ) in results:

        print()
        print(
            f"[{document_id}] {title}"
        )

        print(
            f"Category: {category}"
        )

        print(content)


def compare_search(
    keyword: str,
    semantic_query: str,
) -> None:

    print()
    print("=" * 80)

    print(
        f"KEYWORD: {keyword}"
    )

    print(
        f"SEMANTIC QUERY: "
        f"{semantic_query}"
    )

    print()
    print("-" * 80)
    print("KEYWORD SEARCH")
    print("-" * 80)

    keyword_results = (
        keyword_search(keyword)
    )

    print_keyword_results(
        keyword_results
    )

    print()
    print("-" * 80)
    print("SEMANTIC SEARCH")
    print("-" * 80)

    semantic_results = (
        semantic_search(
            semantic_query,
            limit=3,
        )
    )

    print_semantic_results(
        semantic_results
    )


def main() -> None:

    print(
        "Initializing database..."
    )

    init_database()

    print(
        "Indexing documents..."
    )

    index_documents(
        DOCUMENTS
    )

    print(
        f"Indexed "
        f"{len(DOCUMENTS)} documents."
    )


    compare_search(
        keyword="non-blocking",
        semantic_query=(
            "How can a Python program do other work "
            "while it is waiting for network operations?"
        ),
    )


    compare_search(
        keyword="speed up",
        semantic_query=(
            "How can I make PostgreSQL queries faster "
            "without scanning the entire table?"
        ),
    )


    compare_search(
        keyword="all or nothing",
        semantic_query=(
            "How can several database modifications "
            "either all succeed together "
            "or all be cancelled?"
        ),
    )


if __name__ == "__main__":
    main()