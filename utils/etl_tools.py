import os

import pandas as pd
import requests


class ETLTools:
    """Tools for API data extraction, inspection, and Pandas code execution."""

    def extract_load(self, url: str, output_folder: str, format: str) -> str:
        """
        Extracts data from an API endpoint and saves it to output_folder in the given format.
        """
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        target_dir = output_folder if os.path.isabs(output_folder) else os.path.join(project_root, output_folder)

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            fmt = format.lower()
            filename = os.path.join(target_dir, f"extracted_data.{fmt}")
            os.makedirs(target_dir, exist_ok=True)

            records = data["results"] if isinstance(data, dict) and "results" in data else data
            df = pd.json_normalize(records)

            if fmt == "csv":
                df.to_csv(filename, index=False)
            elif fmt == "json":
                df.to_json(filename, orient="records", lines=True)
            elif fmt == "parquet":
                df.to_parquet(filename, index=False)
            else:
                return f"Unsupported format: {format}"

            return f"Data successfully extracted and saved to {filename}"
        except requests.exceptions.RequestException as e:
            return f"Failed to extract data: {e}"

    def transform_load_context(self, file_path: str) -> str:
        """
        Reads the first 3 rows of a CSV, JSON, or Parquet file as context for transformation.
        """
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        resolved_path = file_path if os.path.isabs(file_path) else os.path.join(project_root, file_path)

        file_extension = os.path.splitext(resolved_path)[1].lower()
        if file_extension == ".csv":
            df = pd.read_csv(resolved_path)
        elif file_extension == ".json":
            df = pd.read_json(resolved_path, lines=True)
        elif file_extension == ".parquet":
            df = pd.read_parquet(resolved_path)
        else:
            return f"Unsupported file format: {file_extension}"

        return str(df.head(3))

    def execute_code(self, code: str) -> str:
        """
        Executes the provided Python/Pandas code and returns execution status.
        """
        try:
            exec(code, {"__builtins__": __builtins__})
            return "Code executed successfully."
        except Exception as e:
            return f"Failed to execute code: {e}"


if __name__ == "__main__":
    obj = ETLTools()
    print(obj.transform_load_context("data/extract/extracted_data.csv"))
