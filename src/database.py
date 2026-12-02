import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text

# Load environment variables
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))


def get_engine():
    """Create PostgreSQL connection engine."""

    connection_string = (
        f"postgresql+psycopg2://"
        f"{os.getenv('DB_USER')}:{os.getenv('DB_PASSWORD')}"
        f"@{os.getenv('DB_HOST')}:{os.getenv('DB_PORT')}"
        f"/{os.getenv('DB_NAME')}"
    )

    return create_engine(connection_string)


def test_connection():
    """Test PostgreSQL connection."""

    engine = get_engine()

    with engine.connect() as connection:
        result = connection.execute(
            text("SELECT current_database(), current_user")
        )

        print("Database connection successful!")
        print(result.fetchone())


if __name__ == "__main__":
    test_connection()