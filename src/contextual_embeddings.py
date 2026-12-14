"""Extracción y almacenamiento de embeddings contextuales de CORDIS."""

import gc
import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

MODELOS = {
    "bert": ("google-bert/bert-base-uncased",
             "86b5e0934494bd15c9632b12f734a8a67f723594"),
    "scibert": ("allenai/scibert_scivocab_uncased",
                "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"),
}


def leer_json(ruta):
    """Lee un archivo JSON."""
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def guardar_json(ruta, contenido):
    """Guarda un JSON sin sobrescribir: si ya existe, exige que el contenido sea el mismo."""
    ruta = Path(ruta)
    if ruta.exists():
        if leer_json(ruta) != contenido:
            raise ValueError(f"El archivo contiene otra configuración: {ruta}")
        return
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("x", encoding="utf-8") as archivo:
        json.dump(contenido, archivo, indent=2, ensure_ascii=False, allow_nan=False)


def firma(contenido):
    """SHA-256 de un diccionario, independiente del orden de sus claves."""
    return hashlib.sha256(
        json.dumps(contenido, sort_keys=True).encode("utf-8")
    ).hexdigest()


def sha256_archivo(ruta):
    """SHA-256 de un archivo, leído por fragmentos de 1 MiB para no cargarlo entero en memoria."""
    resumen = hashlib.sha256()
    with Path(ruta).open("rb") as archivo:
        for fragmento in iter(lambda: archivo.read(1024 * 1024), b""):
            resumen.update(fragmento)
    return resumen.hexdigest()


def huella_dataset(datos):
    """SHA-256 de los identificadores, textos y etiquetas, en su orden.

    Permite detectar si unos embeddings guardados se calcularon con otros datos.
    """
    resumen = hashlib.sha256()
    for pid, texto, etiqueta in datos[
        ["projectID", "summary", "label_l2"]
    ].itertuples(index=False, name=None):
        registro = json.dumps(
            [str(pid), texto, str(etiqueta)],
            ensure_ascii=False, separators=(",", ":"),
        )
        resumen.update((registro + "\n").encode("utf-8"))
    return resumen.hexdigest()


def verificar_particiones(df, particiones, splits_dir):
    """Comprueba que las particiones son las comunes del equipo.

    Deben coincidir con los CSV de `splits_dir`, no solaparse, cubrir todo `df`,
    contener las 39 clases y no tener textos vacíos.
    """
    assert df["projectID"].is_unique
    clases = set(df["label_l2"])
    assert len(clases) == 39
    vistos = set()
    for nombre, datos in particiones.items():
        ids = datos["projectID"]
        assert ids.is_unique
        esperados = pd.read_csv(Path(splits_dir) / f"{nombre}.csv")["projectID"]
        assert set(ids) == set(esperados), f"Split distinto: {nombre}"
        assert vistos.isdisjoint(ids), f"Solapamiento en {nombre}"
        assert set(datos["label_l2"]) == clases
        assert datos["summary"].map(
            lambda texto: isinstance(texto, str) and bool(texto.strip())
        ).all()
        vistos.update(ids)
    assert vistos == set(df["projectID"])


def analizar_longitudes(train, max_length=512, batch_size=128):
    """Mide la longitud en tokens de los textos de train con cada tokenizador.

    Incluye los dos tokens especiales. Sirve para decidir la longitud máxima y
    estimar cuánto contenido se pierde al truncar.
    """
    from transformers import AutoTokenizer

    filas = []
    textos = train["summary"].tolist()
    for nombre, (model_id, revision) in MODELOS.items():
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        longitudes = []
        for inicio in range(0, len(textos), batch_size):
            entrada = tokenizer(
                textos[inicio:inicio + batch_size],
                truncation=False, padding=False,
                return_attention_mask=False, return_token_type_ids=False,
            )
            longitudes.extend(map(len, entrada["input_ids"]))
        n = np.asarray(longitudes)
        perdidos = np.maximum(n - max_length, 0)
        filas.append({
            "modelo": nombre, "media": n.mean(), "mediana": np.median(n),
            "p95": np.percentile(n, 95), "p99": np.percentile(n, 99),
            "maximo": int(n.max()),
            "n_mayor_256": int((n > 256).sum()),
            "porcentaje_mayor_256": 100 * (n > 256).mean(),
            "n_mayor_512": int((n > max_length).sum()),
            "porcentaje_mayor_512": 100 * (n > max_length).mean(),
            "tokens_perdidos": int(perdidos.sum()),
            # n - 2: se descuentan [CLS] y [SEP], que no son contenido.
            "porcentaje_contenido_perdido": 100 * perdidos.sum() / (n - 2).sum(),
        })
    return pd.DataFrame(filas)


def pool_documentos(hidden, attention_mask, special_tokens_mask):
    """Devuelve dos vectores por documento: el de [CLS] y la media de sus tokens.

    La media solo incluye tokens de contenido: excluye padding, [CLS] y [SEP].
    """
    mascara = (
        attention_mask.to(device=hidden.device, dtype=torch.bool)
        & ~special_tokens_mask.to(device=hidden.device, dtype=torch.bool)
    )
    cantidades = mascara.sum(dim=1)
    if (cantidades == 0).any().item():
        raise ValueError("Hay un documento sin tokens de contenido")
    # Los tokens excluidos se ponen a 0 para que no sumen; se divide entre los válidos.
    contenido = hidden.masked_fill(~mascara.unsqueeze(-1), 0.0)
    return hidden[:, 0, :], contenido.sum(dim=1) / cantidades.unsqueeze(-1)


@torch.inference_mode()
def extraer_bloque(datos, modelo, tokenizer, batch_size=8, max_length=512):
    """Calcula los vectores CLS y mean de los documentos de `datos`.

    El modelo debe estar en modo evaluación y con los pesos congelados.
    """
    assert len(datos) > 0 and datos["projectID"].is_unique
    assert tokenizer.padding_side == "right"
    assert not modelo.training
    assert not any(p.requires_grad for p in modelo.parameters())
    dispositivo = next(modelo.parameters()).device
    cls = np.empty((len(datos), modelo.config.hidden_size), dtype=np.float32)
    mean = np.empty_like(cls)
    for inicio in range(0, len(datos), batch_size):
        fin = min(inicio + batch_size, len(datos))
        entrada = tokenizer(
            datos["summary"].iloc[inicio:fin].tolist(),
            truncation=True, max_length=max_length, padding=True,
            return_tensors="pt", return_special_tokens_mask=True,
        )
        especiales = entrada.pop("special_tokens_mask").to(dispositivo)
        entrada = {k: v.to(dispositivo) for k, v in entrada.items()}
        assert (entrada["input_ids"][:, 0] == tokenizer.cls_token_id).all().item()
        hidden = modelo(**entrada).last_hidden_state
        cls_lote, mean_lote = pool_documentos(
            hidden, entrada["attention_mask"], especiales
        )
        cls[inicio:fin] = cls_lote.float().cpu().numpy()
        mean[inicio:fin] = mean_lote.float().cpu().numpy()
    assert np.isfinite(cls).all() and np.isfinite(mean).all()
    return {
        "projectID": datos["projectID"].to_numpy(copy=True),
        "cls": cls, "mean": mean,
    }


def leer_bloque(ruta, ids, metadata):
    """Lee un bloque guardado y comprueba que es válido antes de reutilizarlo.

    Valida la configuración (firma), los identificadores y su orden, la forma y el
    tipo de los vectores. Devuelve (bloque, segundos de extracción).
    """
    with np.load(ruta, allow_pickle=False) as archivo:
        assert set(archivo.files) == {
            "projectID", "cls", "mean", "firma_metadatos", "segundos_extraccion"
        }
        assert archivo["firma_metadatos"].item() == firma(metadata)
        bloque = {k: archivo[k] for k in ["projectID", "cls", "mean"]}
        segundos = float(archivo["segundos_extraccion"].item())
    np.testing.assert_array_equal(bloque["projectID"], ids)
    for pooling in ["cls", "mean"]:
        assert bloque[pooling].shape == (len(ids), metadata["dimension"])
        assert bloque[pooling].dtype == np.dtype("float32")
        assert np.isfinite(bloque[pooling]).all()
    assert np.isfinite(segundos) and segundos >= 0
    return bloque, segundos


def extraer_particiones(nombre, particiones, carpeta, device=None):
    """Extrae los embeddings de cada partición y los guarda en bloques de 1.024 documentos.

    Los bloques ya guardados se validan y se reutilizan, de modo que una sesión de
    Colab interrumpida puede continuar donde se quedó.
    """
    from transformers import AutoModel, AutoTokenizer

    model_id, revision = MODELOS[nombre]
    carpeta = Path(carpeta) / nombre
    metadata = {
        "formato": 1, "modelo": model_id, "revision_modelo": revision,
        "max_length": 512,
        "poolings": ["cls_ultima_capa", "mean_sin_especiales_ni_padding"],
        "dtype": "float32", "batch_size": 8, "documentos_por_bloque": 1024,
        "commit_codigo": "069b9c773042c5864821080bef6dcf527c3ef365",
        "huellas": {
            s: huella_dataset(particiones[s]) for s in ["train", "val"]
        },
        "versiones": {
            p: version(p) for p in ["numpy", "pandas", "torch", "transformers"]
        },
        "revision_tokenizer": revision, "dimension": 768,
        "padding": "dinamico_por_batch", "padding_side": "right",
        "truncation_side": "right", "dtype_modelo": "torch.float32",
    }
    guardar_json(carpeta / "metadata.json", metadata)
    dispositivo = device or ("cuda" if torch.cuda.is_available() else "cpu")
    modelo = tokenizer = None
    try:
        for split, datos in particiones.items():
            total = 0.0
            for inicio in range(0, len(datos), 1024):
                bloque_datos = datos.iloc[inicio:inicio + 1024]
                fin = inicio + len(bloque_datos)
                ruta = carpeta / f"{split}_{inicio:06d}_{fin:06d}.npz"
                ids = bloque_datos["projectID"].to_numpy()
                if ruta.exists():
                    _, segundos = leer_bloque(ruta, ids, metadata)
                else:
                    # El modelo solo se carga si queda algún bloque por calcular.
                    if modelo is None:
                        tokenizer = AutoTokenizer.from_pretrained(
                            model_id, revision=revision
                        )
                        modelo = AutoModel.from_pretrained(
                            model_id, revision=revision
                        ).to(dispositivo)
                        modelo.requires_grad_(False)
                        modelo.eval()
                        assert modelo.config.hidden_size == 768
                    # La GPU trabaja en asíncrono: se sincroniza para medir bien el tiempo.
                    if str(dispositivo).startswith("cuda"):
                        torch.cuda.synchronize()
                    comienzo = time.perf_counter()
                    bloque = extraer_bloque(bloque_datos, modelo, tokenizer)
                    segundos = time.perf_counter() - comienzo
                    with ruta.open("xb") as archivo:
                        np.savez_compressed(
                            archivo, **bloque,
                            firma_metadatos=np.asarray(firma(metadata)),
                            segundos_extraccion=np.asarray(segundos),
                        )
                    # Relee el bloque recién escrito para comprobar que se guardó bien.
                    leer_bloque(ruta, ids, metadata)
                total += segundos
                print(f"{nombre} {split}: {fin}/{len(datos)}")
            print(f"{nombre} {split}: {total:.2f} s de extracción acumulada")
    # Libera la memoria aunque haya un error, para poder cargar el siguiente modelo.
    finally:
        del modelo, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def cargar_particion(carpeta, nombre, split, datos):
    """Une los bloques guardados de una partición, en el mismo orden que `datos`."""
    carpeta = Path(carpeta) / nombre
    metadata = leer_json(carpeta / "metadata.json")
    assert metadata["modelo"] == MODELOS[nombre][0]
    assert metadata["revision_modelo"] == MODELOS[nombre][1]
    if split in metadata["huellas"]:
        assert huella_dataset(datos) == metadata["huellas"][split]
    partes = []
    for inicio in range(0, len(datos), metadata["documentos_por_bloque"]):
        fin = min(inicio + metadata["documentos_por_bloque"], len(datos))
        ruta = carpeta / f"{split}_{inicio:06d}_{fin:06d}.npz"
        bloque, _ = leer_bloque(
            ruta, datos["projectID"].iloc[inicio:fin].to_numpy(), metadata
        )
        partes.append(bloque)
    return {
        k: np.concatenate([p[k] for p in partes], axis=0)
        for k in ["projectID", "cls", "mean"]
    }


def leer_npz(ruta, datos):
    """Lee la matriz de embeddings entregada y comprueba su SHA-256, identificadores y forma."""
    ruta = Path(ruta)
    metadata = leer_json(ruta.parent / "metadata.json")
    assert sha256_archivo(ruta) == metadata["archivos"][ruta.name]["sha256"]
    with np.load(ruta, allow_pickle=False) as archivo:
        assert set(archivo.files) == {"projectID", "embeddings"}
        ids, X = archivo["projectID"], archivo["embeddings"]
    np.testing.assert_array_equal(ids, datos["projectID"].to_numpy())
    assert len(np.unique(ids)) == len(datos)
    assert X.shape == (len(datos), 768) and X.dtype == np.dtype("float32")
    assert np.isfinite(X).all()
    return X


def exportar_entrega(carpeta, seleccion, particiones, destino):
    """Guarda en un NPZ por partición la representación seleccionada, sin estandarizar.

    Escribe también `metadata.json`, con el SHA-256 de cada archivo.
    """
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    nombre, pooling = seleccion["modelo"], seleccion["pooling"]
    archivos = {}
    for split, datos in particiones.items():
        bloque = cargar_particion(carpeta, nombre, split, datos)
        ruta = destino / f"{nombre}_{split}.npz"
        contenido = {
            "projectID": bloque["projectID"], "embeddings": bloque[pooling]
        }
        if not ruta.exists():
            with ruta.open("xb") as archivo:
                np.savez_compressed(archivo, **contenido)
        with np.load(ruta, allow_pickle=False) as archivo:
            assert set(archivo.files) == set(contenido)
            for k, valor in contenido.items():
                np.testing.assert_array_equal(archivo[k], valor)
                assert archivo[k].dtype == valor.dtype
        archivos[ruta.name] = {
            "forma_embeddings": list(contenido["embeddings"].shape),
            "dtype_projectID": str(contenido["projectID"].dtype),
            "sha256": sha256_archivo(ruta),
        }
    metadata = {
        "modelo": MODELOS[nombre][0], "revision_modelo": MODELOS[nombre][1],
        "revision_tokenizer": MODELOS[nombre][1], "pooling": pooling,
        "max_length": 512, "dimension": 768, "dtype": "float32",
        "estandarizados": False, "claves_npz": ["projectID", "embeddings"],
        "seleccion": seleccion, "archivos": archivos,
    }
    guardar_json(destino / "metadata.json", metadata)
    return metadata



def figuras_embeddings(resultados, destino):
    """Genera las figuras de selección de embeddings y de búsqueda de la regresión logística."""
    import matplotlib.pyplot as plt

    resultados, destino = Path(resultados), Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    tabla = pd.read_csv(
        resultados / "transformers/embeddings/comparacion_embeddings_val.csv"
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    x, ancho = np.arange(2), 0.35
    for desplazamiento, pooling in [(-ancho / 2, "cls"), (ancho / 2, "mean")]:
        valores = [
            float(tabla[(tabla.modelo == m) & (tabla.pooling == pooling)].macro_f1.iloc[0])
            for m in ["bert", "scibert"]
        ]
        barras = ax.bar(x + desplazamiento, valores, ancho, label=pooling)
        ax.bar_label(barras, fmt="%.4f", padding=3)
    ax.set_xticks(x, ["BERT", "SciBERT"])
    ax.set_ylim(0, 0.34)
    ax.set_ylabel("Macro-F1 de validación")
    ax.set_title("Embeddings congelados: misma regresión logística")
    ax.legend()
    fig.tight_layout()
    fig.savefig(destino / "isa_embeddings_val.png", dpi=200)
    plt.close(fig)

    busqueda = pd.read_csv(resultados / "bert_mean_logreg_val_search.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for ponderada, etiqueta in [(False, "Sin ponderación"), (True, "balanced")]:
        mascara = busqueda.logisticregression__class_weight.eq("balanced")
        parte = busqueda[mascara if ponderada else ~mascara].sort_values("logisticregression__C")
        ax.plot(parte.logisticregression__C, parte.val_macro_f1, "o-", label=etiqueta)
    ax.set_xscale("log")
    ax.set_xlabel("C, escala logarítmica")
    ax.set_ylabel("Macro-F1 de validación")
    ax.set_title("BERT mean: búsqueda de regresión logística")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(destino / "isa_logreg_val_search.png", dpi=200)
    plt.close(fig)

