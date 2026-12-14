import os

import psycopg2
from dotenv import load_dotenv

load_dotenv()


def get_db_config(use_dbname: bool = True) -> dict[str, str | int]:
    """Build PostgreSQL connection config from environment variables."""
    db_key = "dbname" if use_dbname else "database"
    config: dict[str, str | int] = {
        "host": os.environ.get("host", "localhost"),
        "port": int(os.environ.get("port", "5432")),
        "user": os.environ.get("user", "postgres"),
        "password": os.environ.get("password", ""),
        db_key: os.environ.get("database", "data_agent_db"),
    }
    if sslmode := os.environ.get("sslmode"):
        config["sslmode"] = sslmode
    return config


class DatabaseUtil:
    """Utility class for PostgreSQL schema inspection and query execution."""

    def __init__(self, db_config: dict):
        self.db_config = db_config
        try:
            self.connection = psycopg2.connect(**db_config)
        except Exception as e:
            print(f"Error connecting to the database: {e}")
            self.connection = None

    def schema_details(self, schema_name: str = "public") -> str:
        """Fetch table, column, data type, and sample rows for a schema."""
        if not self.connection:
            return "Error fetching schema details: No database connection."

        schema_info_context = f"Database Schema: {schema_name}\n"
        cursor = None
        try:
            cursor = self.connection.cursor()
            cursor.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = %s;",
                (schema_name,),
            )
            tables_list = cursor.fetchall()
            # LEARNING
            # Even after selecting 1 column fetchall returns a list of tuples, so we need to unpack it.
            # tables_list = [
            #     ("users",),
            #     ("orders",),
            #     ("products",),
            # ]
            for (table_name,) in tables_list:
                schema_info_context += f"\nTable: {table_name}\n"

                cursor.execute(
                    "SELECT column_name, data_type FROM information_schema.columns "
                    "WHERE table_schema = %s AND table_name = %s;",
                    (schema_name, table_name),
                )
                for column_name, data_type in cursor.fetchall():
                    schema_info_context += f"  Column: {column_name}, Data Type: {data_type}\n"

                cursor.execute(f"SELECT * FROM {schema_name}.{table_name} LIMIT 5;")
                schema_info_context += "  Sample Data:\n"
                for row in cursor.fetchall():
                    schema_info_context += f"    {row}\n"

        except Exception as e:
            print(f"Error fetching schema details: {e}")
            schema_info_context = f"Error fetching schema details: {e}"
        finally:
            if cursor:
                cursor.close()
            if self.connection:
                self.connection.close()
                self.connection = None

        return schema_info_context

    def execute_sql(self, query: str) -> str | None:
        """Execute a SQL query and return stringified rows."""
        if not self.connection:
            return "Error executing query: No database connection."

        cursor = None
        try:
            cursor = self.connection.cursor()
            cursor.execute(query)
            result = cursor.fetchall() if cursor.description else []
            self.connection.commit()
            return str(result)
        except Exception as e:
            print(f"Error executing query: {e}")
            return f"Error executing query: {e}"
        finally:
            if cursor:
                cursor.close()
            if self.connection:
                self.connection.close()
                self.connection = None


if __name__ == "__main__":
    obj = DatabaseUtil(get_db_config())
    result = obj.schema_details("public")
    print(result)
