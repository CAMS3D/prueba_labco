import re
import json
import unicodedata
import random
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF


# ======================================================
# PDF -> JSONL (Códigos Penales) — versión documentada
# ======================================================
"""
Qué hace este script (visión general)
-----------------------------------
1) Lee uno o varios PDFs (por ejemplo: códigos penales en PDF) desde una carpeta INPUT_DIR.
2) Extrae el texto por páginas, lo parte por líneas y detecta encabezados jerárquicos:
   - LIBRO
   - TÍTULO
   - CAPÍTULO
   - SECCIÓN
   incluso cuando vienen con letras espaciadas (ej: "L I B R O  P R I M E R O").
3) Detecta y elimina encabezados/pies repetidos (header/footer) que aparecen en la mayoría de páginas.
4) Detecta el inicio de cada ARTÍCULO y acumula su texto hasta el siguiente ARTÍCULO o cambio de sección.
5) Guarda cada artículo como una línea JSON (JSONL), con:
   - jurisdiccion
   - path (ruta jerárquica: libro/titulo/capitulo/seccion/articulo)
   - articulo
   - page_start / page_end
   - texto
6) Para cada salida JSONL, hace un muestreo aleatorio "streaming" (reservoir sampling) sin cargar todo a memoria.

Dependencias
------------
- PyMuPDF: pip install pymupdf
- Este script asume PDFs con texto "seleccionable" (no escaneados como imagen).
  Si el PDF es imagen, necesitarías OCR (no incluido aquí).

Buenas prácticas
---------------
- El parser es heurístico: puede requerir ajustes por formato de PDF/jurisdicción.
- La detección de anexos se controla con `excluir_anexos=True`.
"""


# -----------------------------
# Utils: normalización de strings
# -----------------------------
def slugify(s: str) -> str:
    """
    Convierte un texto a un "slug" seguro para usar en rutas:
      "Libro Primero" -> "libro_primero"
      "Artículo 10 Bis" -> "articulo_10_bis"

    - Baja a minúsculas
    - Elimina acentos
    - Sustituye cualquier no-alfanumérico por "_"
    - Recorta "_" sobrantes
    """
    s = s.strip().lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s


def _strip_accents_upper(s: str) -> str:
    """
    Quita acentos y convierte a MAYÚSCULAS.
    Útil para comparar encabezados independientemente de tildes.
    """
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.upper()


def _compact_key(s: str) -> str:
    """
    Normaliza encabezados con letras espaciadas, por ejemplo:
      "L I B R O  P R I M E R O" -> "LIBROPRIMERO"

    Pasos:
    - Quita acentos
    - MAYÚSCULAS
    - Elimina todos los espacios
    """
    s = _strip_accents_upper(s)
    s = re.sub(r"\s+", "", s)
    return s


# -----------------------------
# Regex para encabezados jerárquicos (formato "normal")
# -----------------------------
RE_LIBRO_STD = re.compile(r"^\s*LIBRO\s+(.+?)\s*$", re.IGNORECASE)
RE_TITULO_STD = re.compile(r"^\s*T[IÍ]TULO\s+(.+?)\s*$", re.IGNORECASE)
RE_CAPITULO_STD = re.compile(r"^\s*CAP[IÍ]TULO\s+(.+?)\s*$", re.IGNORECASE)
RE_SECCION_STD = re.compile(r"^\s*SECCI[ÓO]N\s+(.+?)\s*$", re.IGNORECASE)


def match_heading(line: str, kind: str):
    """
    Detecta encabezados jerárquicos (LIBRO/TÍTULO/CAPÍTULO/SECCIÓN),
    tanto en forma "normal":
      "LIBRO PRIMERO"
    como con letras espaciadas:
      "L I B R O  P R I M E R O"

    Retorna:
      - El identificador del encabezado (lo que viene después de la palabra clave),
        por ejemplo: "PRIMERO", "SEGUNDO", "I", etc.
      - None si no coincide

    kind: uno de {"libro", "titulo", "capitulo", "seccion"}
    """
    line = line.strip()
    if not line:
        return None

    key = _compact_key(line)

    if kind == "libro":
        # Caso estándar: "LIBRO PRIMERO"
        m = RE_LIBRO_STD.match(line)
        if m:
            return m.group(1).strip()
        # Caso espaciado: "L I B R O P R I M E R O" -> key="LIBROPRIMERO"
        if key.startswith("LIBRO") and len(key) > 5:
            return key[5:]
        return None

    if kind == "titulo":
        m = RE_TITULO_STD.match(line)
        if m:
            return m.group(1).strip()
        if key.startswith("TITULO") and len(key) > 6:
            return key[6:]
        return None

    if kind == "capitulo":
        m = RE_CAPITULO_STD.match(line)
        if m:
            return m.group(1).strip()
        if key.startswith("CAPITULO") and len(key) > 8:
            return key[8:]
        return None

    if kind == "seccion":
        m = RE_SECCION_STD.match(line)
        if m:
            return m.group(1).strip()
        if key.startswith("SECCION") and len(key) > 7:
            return key[7:]
        return None

    raise ValueError(f"kind desconocido: {kind}")


# -----------------------------
# Regex para ARTÍCULOS y detección de anexos
# -----------------------------
RE_ARTICULO = re.compile(
    r"^\s*ART[ÍI]CULOS?\s+("
    r"(?:\d+(?:\s*(?:BIS|TER|QU[ÁA]TER|QUATER|SEXIES|SEPTIES|OCTIES|NONIES|DECIES))?)|"
    r"(?:\d+o\.?)|"
    r"(?:ÚNICO|UNICO)"
    r")\s*[-–—\.:]*\s*(.*)$",
    re.IGNORECASE,
)

RE_MODO_ANEXO = re.compile(
    r"^\s*(DECRETO|REFORMAS\s+Y\s+ADICIONES|TABLA\s+DE\s+ACCIONES)\b",
    re.IGNORECASE,
)


# -----------------------------
# Extracción de texto por página
# -----------------------------
def extract_pages_lines(pdf_path: str):
    """
    Abre el PDF y devuelve una lista:
      [(num_pagina_1_based, [linea1, linea2, ...]), ...]

    - Usa get_text("text") para extraer texto "plano".
    - Limpia líneas vacías.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for pno in range(doc.page_count):
        text = doc[pno].get_text("text")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        pages.append((pno + 1, lines))
    return pages


def detect_repeated_headers(pages, top_k=2, bottom_k=2, threshold=0.6):
    """
    Heurística para detectar encabezados/pies repetidos (header/footer).

    Estrategia:
    - Toma las primeras `top_k` líneas y últimas `bottom_k` líneas de cada página.
    - Cuenta ocurrencias globales.
    - Si una línea aparece en al menos `threshold` * número_de_paginas,
      se considera repetida y se puede excluir.

    Retorna: set([...]) de líneas repetidas.
    """
    top, bottom = [], []
    for _, lines in pages:
        top.extend(lines[:top_k])
        bottom.extend(lines[-bottom_k:] if len(lines) >= bottom_k else lines)

    cnt = Counter(top + bottom)
    n_pages = max(1, len(pages))
    return {line for line, c in cnt.items() if c / n_pages >= threshold}


# -----------------------------
# Parser principal: PDF -> JSONL
# -----------------------------
def parse_pdf_to_jsonl(pdf_path: str, out_jsonl: str, jurisdiccion: str, excluir_anexos: bool = True):
    """
    Convierte un PDF a un archivo JSONL (una línea por artículo).

    Parámetros
    ----------
    pdf_path : str
        Ruta al PDF de entrada.
    out_jsonl : str
        Ruta al JSONL de salida.
    jurisdiccion : str
        Etiqueta de jurisdicción (ej: "cdmx", "federal").
    excluir_anexos : bool
        Si True, descarta contenido que se detecte como "anexos" mediante RE_MODO_ANEXO.

    Output (por artículo)
    ---------------------
    {
      "jurisdiccion": "cdmx",
      "path": "/cdmx/codigo_penal/libro_primero/titulo_i/.../articulo_123",
      "articulo": "123",
      "page_start": 10,
      "page_end": 11,
      "texto": "..."
    }
    """
    pages = extract_pages_lines(pdf_path)
    repeated = detect_repeated_headers(pages)

    # Estado jerárquico actual (se actualiza al encontrar encabezados)
    state = {"libro": None, "titulo": None, "capitulo": None, "seccion": None}

    # "modo" cambia a "anexos" si detectamos secciones tipo decreto/reformas...
    modo = "codigo"

    # Artículo en progreso
    current_art = None          # dict {"articulo": ..., "path": ...}
    buffer = []                 # acumulador de líneas del artículo
    start_page = None           # página inicial del artículo

    def make_path(articulo_id: str) -> str:
        """
        Construye una ruta jerárquica estable, usando:
        jurisdiccion / codigo_penal / libro_* / titulo_* / capitulo_* / seccion_* / articulo_*
        """
        parts = [jurisdiccion, "codigo_penal"]
        for k in ["libro", "titulo", "capitulo", "seccion"]:
            if state[k]:
                parts.append(f"{k}_{slugify(state[k])}")
        parts.append(f"articulo_{slugify(articulo_id)}")
        return "/" + "/".join(parts)

    def flush_article(end_page: int):
        """
        Vuelca el artículo actual (si existe) al JSONL y reinicia buffers.

        end_page: última página donde se vio contenido del artículo (aprox).
        """
        nonlocal current_art, buffer, start_page
        if not current_art:
            return

        texto = " ".join(buffer).strip()
        rec = {
            "jurisdiccion": jurisdiccion,
            "path": current_art["path"],
            "articulo": current_art["articulo"],
            "page_start": start_page,
            "page_end": end_page,
            "texto": texto,
        }

        # Append seguro (una línea por registro)
        with open(out_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        current_art, buffer, start_page = None, [], None

    # Preparar salida: asegura carpeta y limpia el archivo de salida
    outp = Path(out_jsonl)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text("", encoding="utf-8")

    # Recorrer páginas y líneas
    for pno, lines in pages:
        for line in lines:
            # 1) Saltar header/pie repetido, PERO no si parece encabezado jerárquico
            if line in repeated:
                if not (
                    match_heading(line, "libro")
                    or match_heading(line, "titulo")
                    or match_heading(line, "capitulo")
                    or match_heading(line, "seccion")
                ):
                    continue

            # 2) Detectar inicio de anexos (si aplica)
            if excluir_anexos and RE_MODO_ANEXO.search(line):
                modo = "anexos"

            # 3) Detectar LIBRO (resetea jerarquía inferior)
            libro = match_heading(line, "libro")
            if libro:
                # En algunos PDFs (p.ej. CDMX), cuando reinicia LIBRO conviene volver a modo "codigo"
                modo = "codigo"
                flush_article(pno)
                state["libro"] = libro
                state["titulo"] = state["capitulo"] = state["seccion"] = None
                continue

            # Si estamos en anexos y los excluimos, ignoramos el resto
            if modo == "anexos" and excluir_anexos:
                continue

            # 4) Detectar TÍTULO
            titulo = match_heading(line, "titulo")
            if titulo:
                flush_article(pno)
                state["titulo"] = titulo
                state["capitulo"] = state["seccion"] = None
                continue

            # 5) Detectar CAPÍTULO
            cap = match_heading(line, "capitulo")
            if cap:
                flush_article(pno)
                state["capitulo"] = cap
                state["seccion"] = None
                continue

            # 6) Detectar SECCIÓN
            sec = match_heading(line, "seccion")
            if sec:
                flush_article(pno)
                state["seccion"] = sec
                continue

            # 7) Detectar inicio de ARTÍCULO
            m = RE_ARTICULO.match(line)
            if m:
                # Si ya había un artículo en curso, lo cerramos antes de iniciar el nuevo
                flush_article(pno)

                art_raw = m.group(1).strip()

                # Normaliza formato "10o." a "10O" (común en PDFs)
                art_raw = re.sub(r"^(\d+)\s*o\.?$", r"\1O", art_raw, flags=re.IGNORECASE)
                art_id = art_raw.upper()

                # El "resto" de la línea después del encabezado del artículo
                rest = m.group(2).strip()

                current_art = {"articulo": art_id, "path": make_path(art_id)}
                buffer = [rest] if rest else []
                start_page = pno
                continue

            # 8) Si hay artículo en curso, acumular la línea como parte del texto
            if current_art:
                buffer.append(line)

    # Al finalizar, si quedó un artículo abierto, cerrarlo con la última página del PDF
    if pages:
        flush_article(pages[-1][0])


# -----------------------------
# Muestreo aleatorio "streaming" (reservoir sampling)
# -----------------------------
def sample_jsonl_articles(jsonl_path: str, k: int = 5, seed: int = 123):
    """
    Devuelve una muestra aleatoria uniforme de k artículos de un JSONL, sin cargarlo completo.

    Implementa Reservoir Sampling:
    - Mantiene un "reservoir" de tamaño k.
    - Para el n-ésimo elemento:
        con probabilidad k/n, reemplaza un elemento aleatorio del reservoir.

    Retorna:
    - sample: lista de hasta k registros (dict)
    - n: número total de registros procesados
    """
    rnd = random.Random(seed)
    sample = []
    n = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            n += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON inválido en {jsonl_path} (línea {line_num}): {e}") from e

            if len(sample) < k:
                sample.append(rec)
            else:
                j = rnd.randint(1, n)
                if j <= k:
                    sample[j - 1] = rec

    return sample, n


# -----------------------------
# Helpers: inferir jurisdicción por nombre de archivo
# -----------------------------
def infer_jurisdiccion_from_name(stem: str) -> str:
    """
    Intenta inferir la jurisdicción a partir del nombre del archivo (stem).

    Ejemplos:
    - "codigo_penal_federal" -> "federal"
    - "codigo_penal_cdmx" -> "cdmx"
    - "codigo_penal_edomex" -> "edomex"
    - "codigo_penal_jalisco" -> "jalisco"

    Si no coincide, usa slugify(stem) como fallback.
    """
    s = stem.lower()
    if "federal" in s:
        return "federal"
    if "cdmx" in s or "ciudad" in s or "distrito" in s:
        return "cdmx"
    if "edomex" in s or "estado" in s:
        return "edomex"
    if "jalisco" in s:
        return "jalisco"
    return slugify(stem)


# -----------------------------
# Procesar todos los PDFs en una carpeta
# -----------------------------
def parse_all_pdfs_in_folder(input_dir: Path, output_dir: Path, excluir_anexos: bool = True):
    """
    Procesa todos los PDFs dentro de input_dir y genera un JSONL por PDF en output_dir.

    Por cada PDF:
    - infiere jurisdicción
    - corre parse_pdf_to_jsonl
    - imprime tamaño de salida y un muestreo aleatorio de 5 artículos

    input_dir: Path con PDFs
    output_dir: Path donde se guardarán JSONLs
    excluir_anexos: bool para recortar anexos/decretos
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(input_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No encontré PDFs en: {input_dir}")

    for pdf_path in pdfs:
        jurisd = infer_jurisdiccion_from_name(pdf_path.stem)
        out_jsonl = output_dir / f"{pdf_path.stem}.jsonl"

        print("\n====================================")
        print("PDF:", pdf_path)
        print("OUT:", out_jsonl)
        print("JURIS:", jurisd)

        # Ejecuta el parser
        parse_pdf_to_jsonl(
            pdf_path=str(pdf_path),
            out_jsonl=str(out_jsonl),
            jurisdiccion=jurisd,
            excluir_anexos=excluir_anexos,
        )

        # Estadísticas básicas de la salida
        size = out_jsonl.stat().st_size if out_jsonl.exists() else 0
        sample, n = sample_jsonl_articles(str(out_jsonl), k=5, seed=123)

        print("Bytes:", size)
        print("Artículos:", n)

        if n:
            print("— Muestra 5 al azar —")
            for i, rec in enumerate(sample, 1):
                txt = (rec.get("texto") or "").strip().replace("\n", " ")
                print(f"[{i}] {rec.get('articulo')} | p{rec.get('page_start')}-{rec.get('page_end')} | {rec.get('path')}")
                print("    ", txt[:220], "..." if len(txt) > 220 else "")
        else:
            print("⚠️  Salida vacía (posible PDF sin texto extraíble o regex no coincide).")


# -----------------------------
# Main (RUTAS FIJAS)
# -----------------------------
if __name__ == "__main__":
    # Carpeta de PDFs de entrada (ajústala a tu estructura)
    INPUT_DIR = Path(r"C:\Users\cypri\Documents\github\Prueba_Labco\recursos_juridicos\pdf")

    # Carpeta de salida JSONL (como pediste)
    OUTPUT_DIR = Path(r"C:\Users\cypri\Documents\github\Prueba_Labco\recursos_juridicos\salidas_penales")

    # Ejecuta en lote
    parse_all_pdfs_in_folder(INPUT_DIR, OUTPUT_DIR, excluir_anexos=True)
