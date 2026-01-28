# consultor_penal_cli.py
# ======================================================
# Consultor Penal (MX) — "todos los códigos" + Delito-first + BM25 + FAISS +
# Cross-Encoder verifier (local)
# ======================================================
"""
Consultor Penal (MX) — CLI de búsqueda documental sobre códigos penales en JSONL.

Qué hace (alto nivel)
---------------------
Este script implementa un motor de recuperación híbrido para consultar artículos
de códigos penales (federal / CDMX / Edomex / Jalisco o "todos"):

1) Delito-first (heurístico):
   - Detecta un "delito" probable a partir de la pregunta y un contexto.
   - Construye un filtro regex para restringir el universo de documentos.

2) Recuperación híbrida:
   - BM25 sobre tokens normalizados y expandido con sinónimos (recall).
   - Búsqueda semántica (embeddings + FAISS) con coseno aproximado vía IP.

3) Verificación / Re-ranking:
   - Cross-Encoder local (SentenceTransformers CrossEncoder) re-score sobre
     ventanas de contexto (documento ±N vecinos).
   - Heurísticas adicionales: señal de pena, gate de acción típica, penalización
     por enumeraciones, etc.

Formato esperado de entrada (JSONL)
-----------------------------------
Cada línea del JSONL debe ser un JSON con al menos:
- "articulo": str|int
- "texto": str
y opcionalmente:
- "jurisdiccion": str
- "path": str (fuente / ruta original)
- "page_start": int
- "page_end": int

Estructura de carpetas
----------------------
DATA_DIR:
  - codigo_penal_federal.jsonl
  - codigo_penal_cdmx.jsonl
  - codigo_penal_edomex.jsonl
  - codigo_penal_jalisco.jsonl
  - codigos_penales_todos.jsonl (opcional)
INDEX_DIR (por defecto: DATA_DIR/index):
  - federal/ (meta.jsonl, config.json, bm25.pkl, bm25_corpus_tokens.pkl, faiss.index)
  - cdmx/
  - edomex/
  - jalisco/
  - todos/

Requisitos
----------
pip install -U numpy tqdm rank-bm25 sentence-transformers faiss-cpu torch

Notas importantes
-----------------
- Esto NO es asesoría legal. Es un buscador orientativo.
- Los modelos se descargan la primera vez desde HuggingFace (cache local).
"""

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import pickle
import difflib
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
from tqdm import tqdm

# =========================
# RUTAS DEFAULT (TU RUTA)
# =========================
# Directorio donde se encuentran los JSONL con los artículos
DEFAULT_DATA_DIR = r"C:\Users\cypri\Documents\github\Prueba_Labco\recursos_juridicos\salidas_penales"
# Directorio raíz donde se guardan (o leen) los índices por jurisdicción
DEFAULT_INDEX_DIR = os.path.join(DEFAULT_DATA_DIR, "index")

# ---------- Config de archivos ----------
# Si eliges "todos", el script:
#   1) intenta usar "codigos_penales_todos.jsonl" si existe,
#   2) si no existe, concatena automáticamente los JSONL individuales disponibles.
DATA_FILES = {
    "federal": "codigo_penal_federal.jsonl",
    "cdmx": "codigo_penal_cdmx.jsonl",
    "edomex": "codigo_penal_edomex.jsonl",
    "jalisco": "codigo_penal_jalisco.jsonl",
    "todos": "codigos_penales_todos.jsonl",
}

# Bi-encoder (embeddings) y cross-encoder (verifier/reranker)
DEFAULT_BI_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# Stopwords mínimas (amplía si quieres)
STOPWORDS = set("""
a al algo algunas algunos ante antes como con contra cual cuales cuando de del desde donde
dos el ella ellas ellos en entre era erais eramos eran eres es esa esas ese eso esos esta
estaban estado estais estamos estan estar este esto estos fue fueron fui fuimos ha habia
habian haber hacia han hasta la las le les lo los mas me mi mis mucha muchas mucho muchos
muy nada ni no nos nuestra nuestras nuestro nuestros o os otra otras otro otros para pero
poco por porque que quien quienes se sea sean ser si sin sobre su sus te tu tus un una unas
unos y ya
""".split())

# Expansión ligera (recall) para BM25
# Objetivo: aumentar cobertura cuando el usuario usa variantes o sinónimos.
SYN_EXPANSIONS = {
    "robar": ["robo", "hurtar", "apoderamiento", "apoderarse"],
    "robo": ["hurtar", "apoderamiento", "apoderarse", "apoderamiento indebido"],
    "asalto": ["robo", "violencia", "intimidacion", "amenazas", "transeunte", "via", "publica"],
    "asaltar": ["robo", "violencia", "intimidacion", "amenazas", "transeunte", "via", "publica"],
    "secuestro": ["privacion", "libertad", "retencion", "rescate", "cautiverio", "plagio"],
    "privacion": ["libertad", "retencion", "cautiverio"],
    "violacion": ["acceso", "carnal", "abuso", "sexual"],
    "homicidio": ["privar", "vida", "matar", "asesinar"],
    "asesinato": ["homicidio", "privar", "vida"],
    "lesiones": ["daño", "corporal", "alteracion", "salud", "herida"],
    "arma": ["fuego", "blanca", "cuchillo", "pistola", "revolver"],
    "disparo": ["arma", "fuego", "lesiones", "herida"],
    "balazo": ["disparo", "arma", "fuego", "lesiones", "herida"],
    "amenaza": ["intimidacion", "violencia"],
    "extorsion": ["exigir", "dinero", "amenaza", "cobro", "piso"],
    "muerte": ["privar", "vida", "homicidio"],
    "menor": ["menores", "infante", "adolescente", "niño", "nina"],
    "calle": ["via", "publica", "transeunte", "transito", "publico"],
    "transporte": ["metro", "metrobús", "autobus", "microbus", "camion", "taxi"],
}

# Señales para detectar fragmentos de pena (heurística, no parser legal)
KEYWORDS_PENA = [
    "prisión", "prision", "multa", "años", "meses", "días", "dias",
    "se impondrá", "se impondra", "pena", "sanción", "sancion",
    "se aplicará", "se aplicara", "se sancionará", "se sancionara"
]

# ---- Boilerplate (para evitar que “ganen” frases DOF) ----
# Idea: muchas fuentes legales traen encabezados/reformas/fe de erratas; eso ensucia
# los “matches” por similitud de frases. Se penaliza/omite en best_sentence_match.
BOILERPLATE_RE = re.compile(
    r"\b(dof|diario\s+oficial|art[íi]culo\s+reformado|p[áa]rrafo\s+adicionado|fe\s+de\s+erratas|"
    r"ultima\s+reforma|última\s+reforma|reformado|adicionado|denominacion\s+reformada)\b",
    flags=re.IGNORECASE
)

# ======================================================
# 1) Delito detection (heurístico)
# ======================================================
# Mapea etiqueta_de_delito -> lista de triggers (palabras/frases)
DELICT_TRIGGERS: Dict[str, List[str]] = {
    "robo": ["robo", "robar", "asalto", "asaltar", "hurtar", "apoderamiento", "despojo"],
    "secuestro": ["secuestro", "secuestrar", "privacion de la libertad", "privacion ilegal de la libertad",
                 "retencion", "rescate", "cautiverio", "plagio"],
    "homicidio": ["homicidio", "asesinato", "asesinar", "matar", "privar de la vida"],
    "feminicidio": ["feminicidio"],
    "violacion": ["violacion", "violar", "acceso carnal", "abuso sexual", "violencia sexual"],
    "lesiones": ["lesiones", "lesion", "daño corporal", "alteracion en la salud", "herida"],
    "extorsion": ["extorsion", "extorsionar", "cobro de piso", "exigir dinero", "amenaza para cobrar"],
    "amenazas": ["amenazas", "amenaza", "intimidacion", "amagar"],
    "violencia_familiar": ["violencia familiar", "violencia domestica", "maltrato", "golpear en casa"],
    "abuso_sexual": ["abuso sexual", "tocamientos", "hostigamiento sexual", "acoso sexual"],
    "narcomenudeo": ["narcomenudeo", "posesion", "venta", "comercializacion", "dosis", "droga", "estupefaciente"],
}

# “Acción típica” por delito (gating / corroboración)
# Idea: si el texto del artículo contiene verbos/acciones típicas, sube score.
DELICT_ACTION_PATTERNS = {
    "secuestro": r"\b(privac\w*\s+de\s+la\s+libertad|prive?\s+de\s+la\s+libertad|reteng\w*|rescate|cautiverio|plagio)\b",
    "robo": r"\b(apoderam\w*|apoderarse|rob\w*|hurt\w*|despojar|apoderamiento)\b",
    "homicidio": r"\b(privar\s+de\s+la\s+vida|homicid\w*|matar\w*|asesin\w*)\b",
    "feminicidio": r"\b(feminicid\w*)\b",
    "violacion": r"\b(violac\w*|acceso\s+carnal)\b",
    "lesiones": r"\b(lesion\w*|danio\s+corporal|alteracion\s+en\s+la\s+salud|herida)\b",
    "extorsion": r"\b(extors\w*|exigir\s+dinero|cobro\s+de\s+piso)\b",
    "amenazas": r"\b(amenaz\w*|intimid\w*|amagar)\b",
    "violencia_familiar": r"\b(violencia\s+familiar|maltrato|golpear|agredir)\b",
    "abuso_sexual": r"\b(abuso\s+sexual|acoso\s+sexual|hostigamiento\s+sexual|tocamiento)\b",
    "narcomenudeo": r"\b(narcomenudeo|estupefacient|psicotropic|droga|dosis|posesion|comercializacion)\b",
}

# ======================================================
# Utilidades de texto
# ======================================================
def strip_accents(s: str) -> str:
    """
    Remueve diacríticos (acentos) usando NFD, para normalización robusta.
    Ej: 'prisión' -> 'prision'
    """
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


def normalize_text(s: str) -> str:
    """
    Normaliza texto para matching:
    - lower
    - sin acentos
    - elimina puntuación (deja letras/dígitos/ñ/ü/espacios)
    - colapsa espacios
    """
    s = strip_accents((s or "").lower())
    s = re.sub(r"[^a-z0-9ñü\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize(s: str) -> List[str]:
    """
    Tokeniza texto normalizado y filtra stopwords y tokens muy cortos.
    """
    s = normalize_text(s)
    toks = s.split()
    toks = [t for t in toks if t not in STOPWORDS and len(t) > 2]
    return toks


def expand_tokens(tokens: List[str]) -> List[str]:
    """
    Expande tokens con sinónimos/variantes (recall) para BM25.
    """
    out = list(tokens)
    for t in tokens:
        out.extend(SYN_EXPANSIONS.get(t, []))
    return out


def shorten(s: str, n=220) -> str:
    """
    Acorta un texto a n caracteres (para previews en CLI).
    """
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def split_sentences(text: str) -> List[str]:
    """
    Segmenta texto en 'frases' usando delimitadores simples (.?!;:)
    Útil para extraer snippets de pena o mejores coincidencias.
    """
    t = re.sub(r"\s+", " ", (text or "")).strip()
    if not t:
        return []
    parts = re.split(r"(?<=[\.\?\!\;\:])\s+", t)
    return [p.strip() for p in parts if p.strip()]


def extract_penalty_snippets(text: str, max_snips=3, max_len=360) -> List[str]:
    """
    Extrae hasta max_snips frases que contienen indicios de pena (prisión/multa/años/etc).
    Heurística: busca KEYWORDS_PENA en frases normalizadas.
    """
    parts = split_sentences(text)
    hits = []
    for p in parts:
        if len(p) < 25:
            continue
        p_norm = strip_accents(p.lower())
        if any(strip_accents(k.lower()) in p_norm for k in KEYWORDS_PENA):
            hits.append(p[:max_len].rstrip())

    # Deduplicación aproximada por normalización
    seen = set()
    out = []
    for h in hits:
        key = normalize_text(h)
        if key in seen:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= max_snips:
            break
    return out


def penalty_signal(text: str) -> float:
    """
    Puntaje [0,1] de "señal de pena" (heurístico).
    Suma componentes si detecta prision/multa/duraciones/frases típicas.
    """
    t = normalize_text(text)
    sig = 0.0
    if "prision" in t or "prisión" in (text or ""):
        sig += 0.4
    if "multa" in t:
        sig += 0.2
    if re.search(r"\b\d+\s+(anos|año|meses|dias|días)\b", t):
        sig += 0.2
    if "se impondra" in t or "se impondrá" in (text or ""):
        sig += 0.2
    return min(1.0, sig)


def is_boilerplate_sentence(s: str) -> bool:
    """
    Marca frases típicas de metadatos/editorial (enumeraciones DOF, reformas, etc.)
    para evitar que dominen el scoring por similitud.
    """
    return bool(BOILERPLATE_RE.search(s or ""))


def best_sentence_match_score(query: str, text: str, max_sents: int = 45) -> Tuple[float, str]:
    """
    Busca la frase del documento más similar al query (SequenceMatcher ratio).
    Omite boilerplate. Retorna (score, frase_mejor_match).
    """
    qn = normalize_text(query)
    sents = split_sentences(text)[:max_sents]
    best = 0.0
    best_sent = ""
    for s in sents:
        if is_boilerplate_sentence(s):
            continue
        sn = normalize_text(s)
        if not sn:
            continue
        sc = difflib.SequenceMatcher(None, qn, sn).ratio()
        if sc > best:
            best = sc
            best_sent = s
    return best, best_sent


def enumeration_penalty(delito_label: str, text: str) -> float:
    """
    Penalización suave si el término del delito aparece en contextos muy enumerativos
    (muchas comas cerca), para evitar falsos positivos "listado de delitos".
    """
    t = normalize_text(text)
    key = normalize_text(delito_label)
    if not key:
        return 0.0
    idx = t.find(key)
    if idx < 0:
        return 0.0
    win = t[max(0, idx - 120): idx + 160]
    commas = win.count(",")
    if commas >= 2:
        return 0.10 + 0.03 * min(6, commas)
    return 0.0


def action_gate_score(delito_label: str, text: str) -> float:
    """
    Suma un pequeño bonus si el texto contiene patrón de "acción típica" del delito.
    """
    pat = DELICT_ACTION_PATTERNS.get(delito_label)
    if not pat:
        return 0.0
    rx = re.compile(pat, flags=re.IGNORECASE)
    return 0.12 if rx.search(text or "") else 0.0


def minmax(x: np.ndarray) -> np.ndarray:
    """
    Normaliza un vector a [0,1] con min-max. Si es constante, devuelve ceros.
    """
    if x.size == 0:
        return x
    mn = float(np.min(x))
    mx = float(np.max(x))
    if mx - mn < 1e-12:
        return np.zeros_like(x, dtype="float32")
    return ((x - mn) / (mx - mn + 1e-12)).astype("float32")


# ======================================================
# Delito detection & regex
# ======================================================
def select_delict(user_query: str, contexto: str) -> str:
    """
    Selecciona un delito probable (label) por triggers en (consulta + contexto).
    Heurística:
      - match directo de triggers: +3
      - match por tokens presentes: +2
      - match por patrón de acción típica: +2
    Retorna label o "" si no detecta.
    """
    q = normalize_text((user_query or "") + " " + (contexto or ""))
    if not q:
        return ""

    best_label = ""
    best_score = 0

    for label, trig in DELICT_TRIGGERS.items():
        score = 0
        for t in trig:
            tn = normalize_text(t)
            if not tn:
                continue
            if tn in q:
                score += 3
            else:
                toks = tn.split()
                if toks and all(tok in q for tok in toks):
                    score += 2

        pat = DELICT_ACTION_PATTERNS.get(label)
        if pat and re.search(pat, q, flags=re.IGNORECASE):
            score += 2

        if score > best_score:
            best_score = score
            best_label = label

    return best_label if best_score > 0 else ""


def delict_regex(delito_label: str) -> re.Pattern:
    """
    Construye un regex "amplio" para filtrar documentos que contengan el delito.
    - Si trigger es frase: usa \\bpal1\\s+pal2\\b
    - Si trigger es palabra: usa prefijo (primeros 6 chars) para permitir variantes: 'rob...' -> 'rob\\w*'
    Si no hay delito o no existe: regex que matchea todo.
    """
    if not delito_label or delito_label not in DELICT_TRIGGERS:
        return re.compile(r".*", flags=re.IGNORECASE)

    pats = []
    for t in DELICT_TRIGGERS[delito_label]:
        tn = normalize_text(t)
        if not tn:
            continue
        if " " in tn:
            pats.append(r"\b" + r"\s+".join(map(re.escape, tn.split())) + r"\b")
        else:
            if len(tn) >= 6:
                pats.append(rf"\b{re.escape(tn[:6])}\w*\b")
            else:
                pats.append(rf"\b{re.escape(tn)}\b")

    if not pats:
        return re.compile(r".*", flags=re.IGNORECASE)

    return re.compile("|".join(pats), flags=re.IGNORECASE)


# ======================================================
# Query builder (mínimo contexto + señal de pena)
# ======================================================
def build_topic_query(user_query: str, contexto: str, delito_label: str) -> str:
    """
    Construye un query enriquecido para el motor híbrido:
    - Incluye 'Contexto: ...' si aplica
    - Añade palabras clave relacionadas con pena (prisión/multa/...)
    - Añade el delito detectado
    - Añade sub-heurísticas según contexto (arma/muerte/menor)
    """
    base = (user_query or "").strip()
    ctx = (contexto or "").strip()

    if ctx and normalize_text(ctx) not in {"no", "ninguno", "na"}:
        base = f"{base}. Contexto: {ctx}"

    extras = ["pena", "prision", "multa", "se impondra", "se aplicara"]
    if delito_label:
        extras.append(delito_label)

    c = normalize_text(ctx)
    if any(k in c for k in ["arma", "fuego", "balazo", "disparo", "pistola"]):
        extras += ["arma de fuego", "disparo", "lesiones"]
    if any(k in c for k in ["muerte", "murio", "asesin", "homicid", "privar de la vida"]):
        extras += ["muerte", "homicidio", "privar de la vida"]
    if any(k in c for k in ["menor", "niñ", "adolesc", "infante"]):
        extras += ["menor de edad", "menores"]

    return f"{base}. " + " ".join(extras)


# ======================================================
# IO JSONL
# ======================================================
def load_jsonl(path: str, jurisdiction: str = "") -> List[Dict[str, Any]]:
    """
    Lee un archivo JSONL (una entrada JSON por línea).
    Si jurisdiction se indica, filtra por obj['jurisdiccion'] == jurisdiction.
    """
    recs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if jurisdiction and obj.get("jurisdiccion") != jurisdiction:
                continue
            recs.append(obj)
    return recs


def get_data_paths_for_jur(data_dir: str, jur: str) -> List[str]:
    """
    Resuelve rutas JSONL a cargar según jurisdicción.

    - Para jur != 'todos': devuelve [ruta_jsonl] si existe.
    - Para 'todos': si existe codigos_penales_todos.jsonl lo usa;
      si no, concatena automáticamente los JSONL individuales disponibles.
    """
    if jur != "todos":
        fname = DATA_FILES.get(jur, "")
        if not fname:
            return []
        p = os.path.join(data_dir, fname)
        return [p] if os.path.exists(p) else []

    # jur == "todos"
    todos_path = os.path.join(data_dir, DATA_FILES["todos"])
    if os.path.exists(todos_path):
        return [todos_path]

    paths = []
    for k in ["federal", "cdmx", "edomex", "jalisco"]:
        f = DATA_FILES.get(k, "")
        if not f:
            continue
        p = os.path.join(data_dir, f)
        if os.path.exists(p):
            paths.append(p)
    return paths


# ======================================================
# Index store
# ======================================================
@dataclass
class Doc:
    """
    Representa un documento indexable (un artículo o fragmento).

    doc_for_index:
      Texto "enriquecido" usado para BM25 y embeddings (incluye jurisdicción,
      artículo, ruta, etc.).
    """
    doc_id: int
    jurisdiccion: str
    articulo: str
    texto: str
    texto_norm: str
    page_start: int
    page_end: int
    path: str
    doc_for_index: str


class RetrievalIndex:
    """
    Contenedor del índice híbrido:
      - BM25 (rank-bm25) sobre tokens.
      - FAISS (IndexFlatIP) sobre embeddings normalizados.
      - Meta JSONL con documentos (Doc).

    Persistencia:
      index_dir/meta.jsonl
      index_dir/config.json
      index_dir/bm25.pkl
      index_dir/bm25_corpus_tokens.pkl
      index_dir/faiss.index
    """

    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        self.meta_path = os.path.join(index_dir, "meta.jsonl")
        self.config_path = os.path.join(index_dir, "config.json")
        self.bm25_path = os.path.join(index_dir, "bm25.pkl")
        self.bm25_tokens_path = os.path.join(index_dir, "bm25_corpus_tokens.pkl")
        self.faiss_path = os.path.join(index_dir, "faiss.index")

        self.docs: List[Doc] = []
        self.bm25 = None
        self.bm25_corpus_tokens: List[List[str]] = []
        self.faiss = None
        self.model_name = DEFAULT_BI_MODEL
        self.embed_dim = 0
        self._bi_model = None  # lazy

    def exists(self) -> bool:
        """
        Verifica si el índice ya existe en disco (todos los artefactos requeridos).
        """
        return all(os.path.exists(p) for p in [
            self.meta_path, self.config_path, self.bm25_path,
            self.bm25_tokens_path, self.faiss_path
        ])

    @staticmethod
    def _require(pkg: str, install_hint: str):
        """
        Import guard con mensaje accionable.
        """
        try:
            __import__(pkg)
        except Exception as e:
            raise RuntimeError(f"Falta dependencia: {pkg}. Instala con: {install_hint}") from e

    def load(self):
        """
        Carga índice desde disco:
        - config (modelo, embed_dim)
        - meta (Docs)
        - bm25 tokens + objeto bm25
        - faiss index

        Backward-compatible:
        - Soporta config vieja con 'model_name'
        - Reconstruye self.docs preservando el mapeo doc_id == posición.
        """
        with open(self.config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        self.model_name = (
            cfg.get("bi_model_name")
            or cfg.get("model_name")
            or DEFAULT_BI_MODEL
        )
        self.embed_dim = int(cfg.get("embed_dim", 0) or 0)

        # Meta: back-compat, y mantener el mapeo doc_id == posición
        temp: Dict[int, Doc] = {}
        max_id = -1
        with open(self.meta_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                did = int(o["doc_id"])
                max_id = max(max_id, did)

                texto = o.get("texto", "")
                articulo = str(o.get("articulo", "")).strip()

                temp[did] = Doc(
                    doc_id=did,
                    jurisdiccion=o.get("jurisdiccion", ""),
                    articulo=articulo,
                    texto=texto,
                    texto_norm=o.get("texto_norm", normalize_text(texto)),
                    page_start=int(o.get("page_start", -1)),
                    page_end=int(o.get("page_end", -1)),
                    path=o.get("path", ""),
                    doc_for_index=o.get("doc_for_index", f"Articulo {articulo}. {o.get('path','')}. {texto}"),
                )

        docs: List[Optional[Doc]] = []
        if max_id >= 0:
            docs = [None] * (max_id + 1)
            for did, d in temp.items():
                if 0 <= did < len(docs):
                    docs[did] = d
            for i in range(len(docs)):
                if docs[i] is None:
                    # Placeholder para ids faltantes (evita desalineación)
                    docs[i] = Doc(
                        doc_id=i,
                        jurisdiccion="",
                        articulo="",
                        texto="",
                        texto_norm="",
                        page_start=-1,
                        page_end=-1,
                        path="",
                        doc_for_index="",
                    )

        self.docs = [d for d in docs] if docs else list(temp.values())

        with open(self.bm25_tokens_path, "rb") as f:
            self.bm25_corpus_tokens = pickle.load(f)
        with open(self.bm25_path, "rb") as f:
            self.bm25 = pickle.load(f)

        self._require("faiss", "pip install faiss-cpu")
        import faiss  # type: ignore
        self.faiss = faiss.read_index(self.faiss_path)

    def _get_bi_model(self):
        """
        Lazy-load del SentenceTransformer (bi-encoder).
        """
        if self._bi_model is None:
            self._require("sentence_transformers", "pip install sentence-transformers")
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._bi_model = SentenceTransformer(self.model_name)
        return self._bi_model

    def build(self, docs: List[Doc], bi_model_name: str = DEFAULT_BI_MODEL, batch_size: int = 64):
        """
        Construye índice y lo persiste en disco.

        Pasos:
          1) Tokenización + BM25 (rank_bm25.BM25Okapi)
          2) Embeddings + normalización L2
          3) FAISS IndexFlatIP (similaridad coseno usando IP de vectores normalizados)
          4) Escribe meta.jsonl + config.json

        batch_size controla encoding por lotes para embeddings.
        """
        os.makedirs(self.index_dir, exist_ok=True)
        self.docs = docs
        self.model_name = bi_model_name

        # ---------- BM25 ----------
        self._require("rank_bm25", "pip install rank-bm25")
        from rank_bm25 import BM25Okapi  # type: ignore

        print("\n[1/3] Construyendo BM25…")
        corpus_tokens = []
        for d in tqdm(self.docs, desc="Tokenizando", unit="doc"):
            toks = expand_tokens(tokenize(d.doc_for_index))
            corpus_tokens.append(toks)
        self.bm25_corpus_tokens = corpus_tokens
        self.bm25 = BM25Okapi(corpus_tokens)

        with open(self.bm25_tokens_path, "wb") as f:
            pickle.dump(self.bm25_corpus_tokens, f)
        with open(self.bm25_path, "wb") as f:
            pickle.dump(self.bm25, f)

        # ---------- Embeddings + FAISS ----------
        print("\n[2/3] Generando embeddings (bi-encoder)…")
        self._require("sentence_transformers", "pip install sentence-transformers")
        from sentence_transformers import SentenceTransformer  # type: ignore
        model = SentenceTransformer(bi_model_name)

        texts = [d.doc_for_index for d in self.docs]

        embeddings = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Embeddings", unit="batch"):
            batch = texts[i:i + batch_size]
            emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            embeddings.append(emb)
        E = np.vstack(embeddings).astype("float32")

        # Normalización L2 para convertir IP en coseno
        norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
        E = E / norms
        self.embed_dim = int(E.shape[1])

        print("\n[3/3] Construyendo FAISS index…")
        self._require("faiss", "pip install faiss-cpu")
        import faiss  # type: ignore

        index = faiss.IndexFlatIP(self.embed_dim)
        index.add(E)
        faiss.write_index(index, self.faiss_path)
        self.faiss = index

        # ---------- Meta ----------
        with open(self.meta_path, "w", encoding="utf-8") as f:
            for d in self.docs:
                f.write(json.dumps({
                    "doc_id": d.doc_id,
                    "jurisdiccion": d.jurisdiccion,
                    "articulo": d.articulo,
                    "texto": d.texto,
                    "texto_norm": d.texto_norm,
                    "page_start": d.page_start,
                    "page_end": d.page_end,
                    "path": d.path,
                    "doc_for_index": d.doc_for_index,
                }, ensure_ascii=False) + "\n")

        # Config: escribe ambos (bi_model_name y model_name) para compatibilidad futura
        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump({
                "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "bi_model_name": self.model_name,
                "model_name": self.model_name,
                "embed_dim": self.embed_dim,
                "doc_count": len(self.docs),
            }, f, ensure_ascii=False, indent=2)

    # ---------- BM25 + FAISS helpers ----------
    def bm25_scores(self, query: str) -> np.ndarray:
        """
        Puntajes BM25 para query (con expansión ligera de tokens).
        Retorna vector float32 de tamaño len(docs).
        """
        q_toks = expand_tokens(tokenize(query))
        scores = self.bm25.get_scores(q_toks)
        return np.asarray(scores, dtype="float32")

    def faiss_hits(self, query: str, k: int = 200) -> Dict[int, float]:
        """
        Retorna top-k vecinos por FAISS:
          {doc_id: score_ip}
        Donde score_ip es IP entre vectores L2-normalizados (≈ coseno).
        """
        model = self._get_bi_model()
        q = model.encode([query], convert_to_numpy=True).astype("float32")
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)

        D, I = self.faiss.search(q, k)
        out: Dict[int, float] = {}
        for doc_id, score in zip(I[0], D[0]):
            if int(doc_id) < 0:
                continue
            out[int(doc_id)] = float(score)
        return out


# ======================================================
# Cross-Encoder verifier (reranker)
# ======================================================
# Cache de CrossEncoder para no reinstanciar en cada consulta
_CE_CACHE: Dict[str, Any] = {}

def _get_cross_encoder(model_name: str):
    """
    Lazy-load + cache de CrossEncoder (SentenceTransformers).
    """
    if model_name in _CE_CACHE:
        return _CE_CACHE[model_name]
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
    except Exception as e:
        raise RuntimeError("Falta sentence-transformers (CrossEncoder). Instala con: pip install sentence-transformers") from e
    ce = CrossEncoder(model_name)
    _CE_CACHE[model_name] = ce
    return ce


def get_context_window(idx: RetrievalIndex, doc_id: int, window: int = 1, max_chars: int = 2200) -> str:
    """
    Construye un pasaje para el Cross-Encoder:
      concatena [doc_id-window, ..., doc_id+window]
    Nota: en modo "todos", vecinos pueden ser de otras jurisdicciones.
    """
    start = max(0, doc_id - window)
    end = min(len(idx.docs) - 1, doc_id + window)
    chunks = []
    for i in range(start, end + 1):
        d = idx.docs[i]
        if not d or not (d.texto or "").strip():
            continue
        chunks.append(f"[{d.jurisdiccion}] Articulo {d.articulo}. {d.texto}")
    out = " ".join(chunks)
    out = re.sub(r"\s+", " ", out).strip()
    return out[:max_chars]


def cross_encoder_scores(query: str, passages: List[str], model_name: str, batch_size: int = 16) -> List[float]:
    """
    Score del Cross-Encoder para pares (query, passage).
    Retorna scores normalizados a [0,1] por min-max en el batch.
    """
    ce = _get_cross_encoder(model_name)
    pairs = [(query, p) for p in passages]
    scores = ce.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    scores = np.asarray(scores, dtype="float32")
    if scores.size == 0:
        return []
    mn, mx = float(scores.min()), float(scores.max())
    if mx - mn < 1e-9:
        return [0.0 for _ in scores]
    return list(((scores - mn) / (mx - mn + 1e-12)).tolist())


# ======================================================
# Estrategia: Delito-first -> filtro -> candidatos -> verifier
# (3 pasadas: filtro / retrieval / corroboración)
# ======================================================
def search_delict_first(
    idx: RetrievalIndex,
    user_query: str,
    contexto: str,
    top_n: int = 10,
    k_sem: int = 900,
    min_filtered: int = 8,
    ce_model: str = DEFAULT_CE_MODEL,
    ctx_window: int = 1,
    debug: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Pipeline principal de búsqueda:

    1) Detecta delito y construye regex de filtro.
    2) Filtra docs por delito (estricto; si pocos, relaja con tokens; si vacío, fallback general).
    3) Recuperación híbrida (BM25 + FAISS) restringida a docs filtrados.
    4) Re-ranking / verificación:
       - Cross-Encoder sobre ventana de contexto
       - + heurísticas (action gate, penalty signal, best sentence match, enum penalty)
    5) Retorna top_n filas + diccionario de debug opcional.

    Salida (rows):
      Cada row contiene métricas y score final, incluyendo:
        doc_id, score, bm25, sem, ce, best_sent_score, best_sent, act_gate,
        enum_pen, pen_sig, delito
    """
    delito = select_delict(user_query, contexto)
    rx = delict_regex(delito)

    q_topic = build_topic_query(user_query, contexto, delito)

    # --- PASO 1: filtro estricto por delito ---
    filtered_ids = [d.doc_id for d in idx.docs if d and rx.search(d.texto_norm)]
    relaxed = False
    relax_note = ""

    # fallback: si detectamos delito pero hay pocos matches, relaja por tokens
    if delito and len(filtered_ids) < min_filtered:
        relaxed = True
        trig = DELICT_TRIGGERS.get(delito, [])[:10]
        alt_pats = []
        for t in trig:
            tn = normalize_text(t)
            for tok in tn.split():
                if tok and len(tok) >= 4:
                    alt_pats.append(rf"\b{re.escape(tok[:4])}\w*\b")
        if alt_pats:
            rx2 = re.compile("|".join(sorted(set(alt_pats))), flags=re.IGNORECASE)
            filtered_ids = [d.doc_id for d in idx.docs if d and rx2.search(d.texto_norm)]
            relax_note = f"Relajado por tokens de triggers ({delito})"

    # si vacío, sin filtro (modo general)
    if len(filtered_ids) == 0:
        rx = re.compile(r".*", flags=re.IGNORECASE)
        filtered_ids = list(range(len(idx.docs)))
        delito = delito or ""
        relaxed = True
        relax_note = relax_note or "Sin matches; fallback a búsqueda general (sin filtro por delito)."

    # --- PASO 2: retrieval restringido al filtro ---
    bm = idx.bm25_scores(q_topic)

    # mask: docs fuera del filtro obtienen -inf para no competir en argsort
    mask = np.full_like(bm, -1e9, dtype="float32")
    mask[np.array(filtered_ids, dtype=int)] = 0.0
    bm_f = bm + mask

    # candidatos BM25 (top 900 dentro del filtro)
    top_bm = np.argsort(bm_f)[::-1]
    cand = []
    for i in top_bm:
        ii = int(i)
        if ii in filtered_ids:
            cand.append(ii)
        if len(cand) >= 900:
            break

    # candidatos semánticos (FAISS)
    sem_map = idx.faiss_hits(q_topic, k=k_sem)
    for doc_id in sem_map.keys():
        if doc_id in filtered_ids:
            cand.append(int(doc_id))
        if len(cand) >= 1200:
            break

    candidates = sorted(set(cand))
    if not candidates:
        candidates = filtered_ids[: min(200, len(filtered_ids))]

    # normaliza bm25 solo sobre candidatos
    bm_vals = np.array([bm_f[i] for i in candidates], dtype="float32")
    bm_n = minmax(bm_vals)

    # --- PASO 3: verifier (Cross-Encoder + contexto + heurísticas) ---
    passages = [get_context_window(idx, doc_id=i, window=ctx_window) for i in candidates]
    ce_sc = cross_encoder_scores(q_topic, passages, model_name=ce_model, batch_size=16)

    rows: List[Dict[str, Any]] = []
    for j, doc_id in enumerate(candidates):
        d = idx.docs[doc_id]
        sem = sem_map.get(doc_id, float("nan"))
        sem_val = 0.0 if (sem != sem) else float(sem)

        sent_sc, sent_best = best_sentence_match_score(q_topic, d.texto, max_sents=45)

        act = action_gate_score(delito, d.texto) if delito else 0.0
        enum_pen = enumeration_penalty(delito, d.texto) if delito else 0.0
        pen_sig = penalty_signal(d.texto)
        ce_val = float(ce_sc[j]) if j < len(ce_sc) else 0.0

        # Score final (híbrido + verificación + heurísticas)
        score = (
            0.40 * float(bm_n[j]) +
            0.18 * sem_val +
            0.42 * ce_val +
            0.10 * float(sent_sc) +
            act +
            0.06 * pen_sig -
            enum_pen
        )

        rows.append({
            "doc_id": int(doc_id),
            "score": float(score),
            "bm25": float(bm_f[doc_id]),
            "sem": float(sem) if (sem == sem) else float("nan"),
            "ce": float(ce_val),
            "best_sent_score": float(sent_sc),
            "best_sent": sent_best,
            "act_gate": float(act),
            "enum_pen": float(enum_pen),
            "pen_sig": float(pen_sig),
            "delito": delito,
        })

    rows.sort(key=lambda x: x["score"], reverse=True)
    out = rows[:top_n]

    dbg = {}
    if debug:
        dbg = {
            "delito_detectado": delito or "(no detectado)",
            "query_topic": q_topic,
            "filtered_count": len(filtered_ids),
            "relaxed": relaxed,
            "relax_note": relax_note,
            "candidate_count": len(candidates),
            "ce_model": ce_model,
            "ctx_window": ctx_window,
            "regex": rx.pattern,
        }
    return out, dbg


# ======================================================
# CLI / Wizard
# ======================================================
def ask_nonempty(prompt: str) -> str:
    """
    Solicita input en CLI hasta que sea no vacío.
    """
    while True:
        val = input(prompt).strip()
        if val:
            return val
        print("Entrada vacía. Intenta de nuevo.")


def parse_jurisdiction(raw: str) -> str:
    """
    Normaliza la jurisdicción ingresada por el usuario.
    Retorna: 'federal'|'cdmx'|'edomex'|'jalisco'|'todos' o '' si no reconoce.
    """
    s = normalize_text(raw)
    if "todos" in s or "todas" in s or s in {"all", "any"}:
        return "todos"
    if "federal" in s or s in {"fed", "fede"}:
        return "federal"
    if "cdmx" in s or ("ciudad" in s and "mexico" in s) or s in {"df"}:
        return "cdmx"
    if "jalisco" in s:
        return "jalisco"
    if "edomex" in s or ("estado" in s and "mexico" in s) or s in {"edo", "edo mex", "edo. mex"}:
        return "edomex"
    return ""


def ask_jurisdiction() -> str:
    """
    Prompt interactivo para seleccionar jurisdicción.
    """
    while True:
        raw = input("¿A nivel FEDERAL, CDMX, Jalisco, EdoMex o TODOS? ").strip()
        jur = parse_jurisdiction(raw)
        if jur in {"federal", "cdmx", "edomex", "jalisco", "todos"}:
            return jur
        print("No entendí. Opciones: federal, cdmx, jalisco, edomex, todos.")


def ask_contexto() -> str:
    """
    Prompt interactivo para obtener contexto (máx 250 chars).
    El contexto ayuda al delito-first y al query builder.
    """
    while True:
        raw = input(
            "Contexto (máx 250 caracteres; ej: violencia, arma, lesiones, muerte, menor, etc.). "
            "Si no hay, escribe 'no': "
        ).strip()
        if not raw:
            raw = "no"
        if len(raw) <= 250:
            return raw
        print(f"Te pasaste por {len(raw) - 250} caracteres. Resúmelo más.")


def show_summary(state: Dict[str, str]):
    """
    Imprime un resumen de la configuración actual de la consulta.
    """
    print("\n" + "=" * 72)
    print("RESUMEN DE TU CONSULTA")
    print("=" * 72)
    print(f"- Consulta:     {state['consulta']}")
    print(f"- Jurisdicción: {state['jurisdiccion'].upper()}")
    print(f"- Contexto:     {state['contexto']}")
    print("=" * 72)


def pick_menu() -> str:
    """
    Menú del wizard.
    """
    print("\n¿Qué deseas hacer?")
    print("  [1] Confirmar y buscar en el/los código(s) penal(es)")
    print("  [2] Cambiar la pregunta inicial")
    print("  [3] Cambiar la jurisdicción")
    print("  [4] Cambiar contexto")
    print("  [0] Salir")
    while True:
        choice = input("Opción: ").strip()
        if choice in {"0", "1", "2", "3", "4"}:
            return choice
        print("Opción inválida.")


def build_or_load_index(data_dir: str, index_root: str, jur: str, bi_model: str, force_rebuild: bool) -> RetrievalIndex:
    """
    Carga índice existente si está presente y no se fuerza rebuild.
    Si no, lee JSONL(s) de la jurisdicción, construye Docs y crea el índice.

    Parámetros:
      data_dir: carpeta con JSONL
      index_root: carpeta raíz para índices
      jur: jurisdicción
      bi_model: modelo sentence-transformers para embeddings
      force_rebuild: si True, reconstruye aunque exista
    """
    data_paths = get_data_paths_for_jur(data_dir, jur)
    if not data_paths:
        if jur == "todos":
            raise FileNotFoundError(
                f"No encontré ningún JSONL para 'todos'.\n"
                f"Esperaba: {os.path.join(data_dir, DATA_FILES['todos'])} o alguno de: "
                f"{', '.join(DATA_FILES[k] for k in ['federal','cdmx','edomex','jalisco'])}\n"
                f"Revisa la carpeta: {data_dir}"
            )
        else:
            expected = os.path.join(data_dir, DATA_FILES.get(jur, ""))
            raise FileNotFoundError(
                f"No encontré el JSONL para {jur}.\n"
                f"Esperaba: {expected}\n"
                f"Revisa nombres o la carpeta data-dir."
            )

    index_dir = os.path.join(index_root, jur)
    idx = RetrievalIndex(index_dir=index_dir)

    if idx.exists() and not force_rebuild:
        print(f"\nIndex encontrado: {index_dir}")
        idx.load()
        return idx

    print(f"\nConstruyendo index en: {index_dir}")
    print("Leyendo JSONL:")
    for p in data_paths:
        print(f"  - {p}")

    # Cargar y concatenar (si aplica)
    recs: List[Dict[str, Any]] = []
    for p in data_paths:
        recs.extend(load_jsonl(p))

    # Construir docs
    docs: List[Doc] = []
    for i, r in enumerate(recs):
        articulo = str(r.get("articulo", "")).strip()
        texto = str(r.get("texto", "")).strip()
        path = str(r.get("path", "")).strip()
        jurisd = str(r.get("jurisdiccion", jur)).strip() or jur

        texto_norm = normalize_text(texto)
        # Texto enriquecido: ancla por jurisdicción + artículo + ruta
        doc_for_index = f"[{jurisd}] Articulo {articulo}. Ruta {path}. Texto: {texto}"

        docs.append(Doc(
            doc_id=i,
            jurisdiccion=jurisd,
            articulo=articulo,
            texto=texto,
            texto_norm=texto_norm,
            page_start=int(r.get("page_start", -1)),
            page_end=int(r.get("page_end", -1)),
            path=path,
            doc_for_index=doc_for_index,
        ))

    idx.build(docs=docs, bi_model_name=bi_model)
    return idx


def _fmt_sem(x: float) -> str:
    """
    Helper de impresión para score semántico (FAISS). Maneja NaN.
    """
    return "NA" if (x != x) else f"{x:.3f}"


def print_results(idx: RetrievalIndex, results: List[Dict[str, Any]], dbg: Dict[str, Any]):
    """
    Imprime resultados al usuario (modo CLI), incluyendo:
      - metadatos del filtro y modelo (debug)
      - top resultados con métricas y snippet de pena (si existe)
      - fuente y páginas (si existen)
    """
    print("\n" + "=" * 72)
    print("RESULTADOS (orientativo; no es asesoría legal)")
    print("=" * 72)

    if dbg:
        print(f"Delito detectado:  {dbg.get('delito_detectado')}")
        print(f"Filtro (regex):    {shorten(dbg.get('regex',''), 120)}")
        print(f"Docs tras filtro:  {dbg.get('filtered_count')}")
        if dbg.get("relaxed"):
            print(f"Filtro relajado:   Sí ({dbg.get('relax_note','')})")
        print(f"Query (topic):     {shorten(dbg.get('query_topic',''), 160)}")
        print(f"Candidatos:        {dbg.get('candidate_count')}")
        print(f"Verifier:          {dbg.get('ce_model')} (ctx_window={dbg.get('ctx_window')})")
        print("-" * 72)

    for rank, row in enumerate(results, start=1):
        d = idx.docs[row["doc_id"]]
        snips = extract_penalty_snippets(d.texto, max_snips=3)

        print(
            f"[{rank}] Artículo: {d.articulo} | Jur: {d.jurisdiccion} | "
            f"Score: {row['score']:.4f} | BM25: {row['bm25']:.3f} | Sem: {_fmt_sem(row['sem'])} | "
            f"CE: {row.get('ce',0.0):.3f} | BestSent: {row['best_sent_score']:.3f} | "
            f"ActGate: {row.get('act_gate',0.0):.2f} | EnumPen: {row.get('enum_pen',0.0):.2f}"
        )
        if row.get("best_sent"):
            print(f"    Mejor coincidencia de frase: {shorten(row['best_sent'], 140)}")

        print(f"    Texto (preview): {shorten(d.texto, 320)}")

        if snips:
            print("    Fragmentos posibles de pena:")
            for s in snips:
                print(f"      - {shorten(s, 320)}")

        if d.path:
            print(f"    Fuente: {d.path} (pág. {d.page_start}–{d.page_end})")
        print("-" * 72)

    print("Tip: si el resultado aún no coincide, agrega 1 detalle clave en 'Contexto' "
          "(arma, lesiones, muerte, menor, rescate, etc.).")


def interactive_chat(args):
    """
    Wizard interactivo:
      - pide consulta, jurisdicción, contexto
      - permite editar parámetros básicos
      - ejecuta build/load + búsqueda + print
    """
    print("\nConsultor Penal (MX) — TODOS + Delito-first + BM25 + FAISS + Verifier (Cross-Encoder)")
    print("Aviso: esto es una herramienta de búsqueda, NO asesoría legal.\n")
    print(f"DATA_DIR:  {args.data_dir}")
    print(f"INDEX_DIR: {args.index_dir}\n")

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"No existe la carpeta data-dir: {args.data_dir}")

    state = {
        "consulta": ask_nonempty("¿En qué te puedo ayudar? "),
        "jurisdiccion": ask_jurisdiction(),
        "contexto": ask_contexto(),
    }

    while True:
        show_summary(state)
        choice = pick_menu()

        if choice == "0":
            print("Saliendo.")
            return

        if choice == "2":
            state["consulta"] = ask_nonempty("¿En qué te puedo ayudar? ")
            continue

        if choice == "3":
            state["jurisdiccion"] = ask_jurisdiction()
            continue

        if choice == "4":
            state["contexto"] = ask_contexto()
            continue

        if choice == "1":
            jur = state["jurisdiccion"]

            idx = build_or_load_index(
                data_dir=args.data_dir,
                index_root=args.index_dir,
                jur=jur,
                bi_model=args.bi_model,
                force_rebuild=args.rebuild,
            )

            results, dbg = search_delict_first(
                idx=idx,
                user_query=state["consulta"],
                contexto=state["contexto"],
                top_n=args.top_n,
                k_sem=args.k_sem,
                min_filtered=args.min_filtered,
                ce_model=args.ce_model,
                ctx_window=args.ctx_window,
                debug=args.debug,
            )

            print_results(idx, results, dbg)

            nxt = input("\n¿Quieres hacer otra consulta? (s/n): ").strip().lower()
            if nxt.startswith("s"):
                state = {
                    "consulta": ask_nonempty("\n¿En qué te puedo ayudar? "),
                    "jurisdiccion": ask_jurisdiction(),
                    "contexto": ask_contexto(),
                }
                continue
            else:
                print("Listo.")
                return


def main():
    """
    Entry-point:
      - define argumentos CLI
      - corre wizard
      - maneja errores comunes
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="Carpeta con los JSONL (códigos penales).")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR,
                        help="Carpeta raíz para índices.")
    parser.add_argument("--bi-model", default=DEFAULT_BI_MODEL,
                        help="Modelo bi-encoder para embeddings + FAISS.")
    parser.add_argument("--ce-model", default=DEFAULT_CE_MODEL,
                        help="Modelo cross-encoder para verificación (rerank).")
    parser.add_argument("--rebuild", action="store_true",
                        help="Forzar reconstrucción del index.")
    parser.add_argument("--top-n", type=int, default=10,
                        help="Resultados finales a mostrar.")
    parser.add_argument("--k-sem", type=int, default=900,
                        help="Top-k candidates por FAISS.")
    parser.add_argument("--min-filtered", type=int, default=8,
                        help="Mínimo de docs esperados tras filtro estricto; si no, relaja.")
    parser.add_argument("--ctx-window", type=int, default=1,
                        help="Ventana de recontextualización ±N artículos.")
    parser.add_argument("--debug", action="store_true",
                        help="Mostrar info de debug (delito detectado, filtro, etc.).")
    args = parser.parse_args()

    try:
        interactive_chat(args)
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    except Exception as e:
        print("\nERROR:", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
