"""Preprocesado de texto para TF-IDF (y, opcionalmente, Word2Vec).

Responsable: Marco.
Usado por: notebook 02 (TF-IDF). Dani puede reutilizarlo en el 03 si entrena
Word2Vec con el texto preprocesado. Los Transformers (notebook 04) NO lo usan:
según el enunciado, los embeddings contextuales usan el texto sin preprocesar.

Pipeline (enunciado, Apéndice A.1), en este orden:
  1. Tokenización con spaCy (`en_core_web_sm`, sin parser ni NER, que no hacen falta).
  2. Minúsculas.
  3. Se eliminan puntuación, números, tokens de 1-2 caracteres y stopwords en inglés.
  4. Lematización (formas de diccionario: networks/networking -> network).
  5. La poda por frecuencia de documento (min_df / max_df) NO se hace aquí, sino
     en el TfidfVectorizer, porque depende del conjunto de entrenamiento.

Lematizar 32.000 resúmenes tarda varios minutos, así que el resultado se guarda
en data/cache/ (ignorado por git) y las siguientes ejecuciones lo leen de disco.
"""
from pathlib import Path

import joblib

from .data import ROOT

CACHE_DIR = ROOT / "data" / "cache"
SPACY_MODEL = "en_core_web_sm"


def _keep(tok):
    """Criterio de filtrado de un token de spaCy (pasos 3 del pipeline)."""
    return tok.is_alpha and not tok.is_stop and len(tok) > 2


def lemmatize_texts(texts, batch_size=256, n_process=1):
    """Devuelve, para cada texto, la lista de lemas en minúsculas que superan el filtro.

    n_process=1 por defecto: en Windows, el multiproceso de spaCy dentro de un
    notebook suele fallar. En Linux/macOS se puede subir a 2-4 para ir más rápido.
    """
    import spacy
    from tqdm.auto import tqdm

    nlp = spacy.load(SPACY_MODEL, disable=["parser", "ner"])
    texts = ["" if not isinstance(t, str) else t for t in texts]
    docs = nlp.pipe(texts, batch_size=batch_size, n_process=n_process)
    return [[t.lemma_.lower() for t in doc if _keep(t)]
            for doc in tqdm(docs, total=len(texts), desc="spaCy")]


def load_or_build_tokens(df, text_col="summary", cache_name="tokens_spacy.joblib",
                         rebuild=False, **kwargs):
    """Lemas de cada proyecto como dict {projectID: [lemas]}, con caché en disco.

    Se calcula sobre TODOS los proyectos etiquetados de una vez. Esto no supone
    fuga de información: cada documento se procesa de forma independiente, sin
    usar estadísticas de otros documentos.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / cache_name
    if path.exists() and not rebuild:
        cached = joblib.load(path)
        missing = set(df["projectID"]) - set(cached)
        if not missing:
            return cached
        print(f"Caché incompleta ({len(missing)} proyectos nuevos): se recalcula.")
    tokens = lemmatize_texts(df[text_col].tolist(), **kwargs)
    cached = dict(zip(df["projectID"], tokens))
    joblib.dump(cached, path)
    return cached


def tokens_to_text(tokens):
    """Une la lista de lemas en un único string separado por espacios.

    TfidfVectorizer espera texto; como ya está limpio, basta con partir por espacios
    (ver `token_pattern` en el notebook 02).
    """
    return " ".join(tokens)
