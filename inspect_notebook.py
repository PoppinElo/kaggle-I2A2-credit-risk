import json
import sys
from pathlib import Path


def print_notebook(notebook_path):
    notebook_path = Path(notebook_path)

    if not notebook_path.exists():
        print(f"ERROR: No existe el archivo: {notebook_path}")
        return

    with open(notebook_path, "r", encoding="utf-8") as file:
        notebook = json.load(file)

    print("=" * 90)
    print(f"NOTEBOOK: {notebook_path}")
    print(f"TOTAL DE CELDAS: {len(notebook['cells'])}")
    print("=" * 90)

    for i, cell in enumerate(notebook["cells"], start=1):
        cell_type = cell["cell_type"]

        print(f"\n{'=' * 90}")
        print(f"CELDA {i} | TIPO: {cell_type.upper()}")
        print("=" * 90)

        source = "".join(cell.get("source", []))

        print("\n--- CONTENIDO ---")
        print(source if source.strip() else "[Celda vacía]")

        if cell_type != "code":
            continue

        execution_count = cell.get("execution_count")
        print(f"\n--- EJECUCIÓN: {execution_count} ---")

        outputs = cell.get("outputs", [])

        if not outputs:
            print("[Sin resultados de ejecución]")
            continue

        print("\n--- RESULTADOS ---")

        for output in outputs:
            output_type = output.get("output_type")

            if output_type == "stream":
                print("".join(output.get("text", [])))

            elif output_type in ("execute_result", "display_data"):
                data = output.get("data", {})

                if "text/plain" in data:
                    print("".join(data["text/plain"]))

                elif "text/html" in data:
                    print("[Resultado HTML disponible, sin representación de texto]")

                if "image/png" in data or "image/jpeg" in data or "image/svg+xml" in data:
                    print("[La celda contiene un gráfico o imagen]")

            elif output_type == "error":
                print(f"ERROR: {output.get('ename')}")
                print(output.get("evalue"))

                for line in output.get("traceback", []):
                    print(line)

    print("\n" + "=" * 90)
    print("FIN DEL NOTEBOOK")
    print("=" * 90)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Uso: python inspect_notebook.py ruta/al/notebook.ipynb")
        sys.exit(1)

    print_notebook(sys.argv[1])
