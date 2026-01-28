import json
import random
from pathlib import Path

# ======================================================
# Muestreador de artículos (JSONL) — versión documentada
# ======================================================
"""
Este script:
1) Lee un archivo JSONL (una entrada JSON por línea), donde cada registro representa
   un artículo/fracción del código penal.
2) Cuenta cuántos registros/artículos hay.
3) Toma una muestra aleatoria de k registros.
4) Imprime un resumen por registro: artículo, páginas, path y un preview del texto.

Notas:
- Si tu JSONL es grande, este enfoque carga TODO a memoria (records = [...]).
- Abajo te dejo la misma lógica en versión "streaming" (sin cargar todo).
"""

# Ruta al JSONL (ajusta si lo necesitas)
jsonl_path = Path(
    r"C:\Users\cypri\Documents\github\Prueba_Labco\recursos_juridicos\salidas_penales\codigo_penal_cdmx.jsonl"
)

# --------------------------
# 1) Carga todos los registros
# --------------------------
# Si el archivo es grande, considera la versión "streaming" más abajo.
records = []
with jsonl_path.open("r", encoding="utf-8") as f:
    for line_num, line in enumerate(f, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"JSON inválido en línea {line_num}: {e}") from e

print("Total artículos:", len(records))

# --------------------------
# 2) Muestra aleatoria de k artículos
# --------------------------
k = 5
sample = random.sample(records, k=min(k, len(records)))

# --------------------------
# 3) Impresión de resultados
# --------------------------
for i, art in enumerate(sample, 1):
    # Extraemos campos con fallback por si algún registro viene incompleto
    articulo = art.get("articulo", "(sin articulo)")
    page_start = art.get("page_start", "(sin page_start)")
    page_end = art.get("page_end", "(sin page_end)")
    path = art.get("path", "(sin path)")
    texto = (art.get("texto") or "").strip()

    print("\n" + "=" * 90)
    print(f"[{i}] ARTÍCULO: {articulo} | páginas: {page_start}-{page_end}")
    print("PATH:", path)

    # Normaliza saltos de línea para que el preview sea legible en consola
    txt = texto.replace("\n", " ")
    print("TEXTO (preview 700 chars):")
    print(txt[:700] + ("..." if len(txt) > 700 else ""))


# ======================================================
# Alternativa (opcional): versión "streaming"
# ======================================================
"""
Si tu JSONL es enorme y no quieres cargar todo a memoria, puedes hacer muestreo
aleatorio en una sola pasada con "reservoir sampling" (muestra uniforme).

Descomenta y ejecuta este bloque en lugar del enfoque "records = []".
"""

# import json
# import random
# from pathlib import Path
#
# jsonl_path = Path(r"C:\Users\cypri\Documents\github\Prueba_Labco\recursos_juridicos\salidas_penales\codigo_penal_cdmx.jsonl")
#
# k = 5
# reservoir = []
# n = 0  # contador de registros válidos leídos
#
# with jsonl_path.open("r", encoding="utf-8") as f:
#     for line_num, line in enumerate(f, start=1):
#         line = line.strip()
#         if not line:
#             continue
#         try:
#             art = json.loads(line)
#         except json.JSONDecodeError as e:
#             raise ValueError(f"JSON inválido en línea {line_num}: {e}") from e
#
#         n += 1
#         if len(reservoir) < k:
#             reservoir.append(art)
#         else:
#             j = random.randint(1, n)
#             if j <= k:
#                 reservoir[j - 1] = art
#
# print("Total artículos:", n)
#
# for i, art in enumerate(reservoir, 1):
#     articulo = art.get("articulo", "(sin articulo)")
#     page_start = art.get("page_start", "(sin page_start)")
#     page_end = art.get("page_end", "(sin page_end)")
#     path = art.get("path", "(sin path)")
#     texto = (art.get("texto") or "").strip()
#
#     print("\n" + "=" * 90)
#     print(f"[{i}] ARTÍCULO: {articulo} | páginas: {page_start}-{page_end}")
#     print("PATH:", path)
#
#     txt = texto.replace("\n", " ")
#     print("TEXTO (preview 700 chars):")
#     print(txt[:700] + ("..." if len(txt) > 700 else ""))
