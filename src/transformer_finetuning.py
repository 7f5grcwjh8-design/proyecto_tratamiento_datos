"""Preparación, entrenamiento y recuperación del fine-tuning de CORDIS."""

import gc
import math
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .contextual_embeddings import MODELOS, guardar_json, leer_json, huella_dataset
from .metrics import compute_metrics
from .results import save_predictions


def preparar_datasets(particiones):
    """Tokeniza las particiones y codifica las etiquetas como enteros 0..K-1.

    Devuelve (datasets, tokenizer, codigos); `codigos[i]` es el código EuroSciVoc de
    la clase i y permite deshacer la codificación. El padding se aplica después, por lote.
    """
    from datasets import Dataset, DatasetDict
    from transformers import AutoTokenizer

    model_id, revision = MODELOS["bert"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    codigos = np.array(
        sorted(int(c) for c in particiones["train"]["label_l2"].unique()),
        dtype=np.int64,
    )
    label2id = {str(c): i for i, c in enumerate(codigos)}
    datasets = DatasetDict()
    for split, datos in particiones.items():
        labels = [label2id[str(c)] for c in datos["label_l2"]]
        np.testing.assert_array_equal(
            codigos[labels], datos["label_l2"].to_numpy()
        )
        datasets[split] = Dataset.from_dict({
            "projectID": datos["projectID"].tolist(),
            "text": datos["summary"].tolist(), "labels": labels,
        })
    def tokenizar(lote):
        """Tokeniza un lote y lo trunca a 512 posiciones."""
        return tokenizer(lote["text"], truncation=True, max_length=512, padding=False)
    datasets = datasets.map(
        tokenizar, batched=True, batch_size=128, remove_columns=["text"]
    )
    for split, datos in particiones.items():
        np.testing.assert_array_equal(
            np.asarray(datasets[split]["projectID"]), datos["projectID"].to_numpy()
        )
        assert all(2 <= len(ids) <= 512 for ids in datasets[split]["input_ids"])
    return datasets, tokenizer, codigos


def crear_perdida(pesos=None):
    """Crea la entropía cruzada para el Trainer, ponderada por clase si se dan `pesos`."""
    def perdida(outputs, labels, num_items_in_batch=None):
        """Suma la pérdida del microbatch y la divide entre los ejemplos del lote acumulado."""
        logits = outputs.logits.float()
        weight = None if pesos is None else pesos.to(logits.device)
        suma = F.cross_entropy(logits, labels, weight=weight, reduction="sum")
        # Con acumulación de gradientes se divide entre el lote completo, no el microbatch.
        divisor = labels.numel() if num_items_in_batch is None else num_items_in_batch
        return suma / divisor
    return perdida


def metricas_trainer(evaluacion):
    """Calcula las métricas comunes del proyecto a partir de los logits del Trainer."""
    logits = evaluacion.predictions
    if isinstance(logits, tuple):
        logits = logits[0]
    return compute_metrics(evaluacion.label_ids, np.argmax(logits, axis=-1))


def restaurar_checkpoint(modelo, carpeta):
    """Carga en `modelo` los pesos de un checkpoint y comprueba todos los tensores.

    Los checkpoints guardan las capas LayerNorm con los nombres antiguos (gamma y
    beta) en vez de weight y bias. Sin renombrarlos, esos pesos no se restaurarían.
    """
    from safetensors.torch import load_file

    archivos = sorted(Path(carpeta).glob("model*.safetensors"))
    if not archivos:
        raise FileNotFoundError(f"No hay pesos safetensors en {carpeta}")
    pesos = {}
    for ruta in archivos:
        for nombre, tensor in load_file(str(ruta), device="cpu").items():
            nombre = nombre.replace(".LayerNorm.gamma", ".LayerNorm.weight")
            nombre = nombre.replace(".LayerNorm.beta", ".LayerNorm.bias")
            if nombre in pesos:
                raise ValueError(f"Clave de pesos duplicada: {nombre}")
            pesos[nombre] = tensor
    # strict=True: falla si falta o sobra algún peso, en vez de dejarlo sin restaurar.
    modelo.load_state_dict(pesos, strict=True)
    for nombre, tensor in modelo.state_dict().items():
        assert torch.equal(tensor.detach().cpu(), pesos[nombre]), nombre
    modelo.eval()


def cargar_checkpoint(carpeta):
    """Reconstruye el modelo desde su configuración y restaura sus pesos."""
    from transformers import AutoConfig, AutoModelForSequenceClassification

    config = AutoConfig.from_pretrained(carpeta, local_files_only=True)
    modelo = AutoModelForSequenceClassification.from_config(config)
    restaurar_checkpoint(modelo, carpeta)
    return modelo


def entrenar_experimento(nombre, ponderada, datasets, tokenizer, codigos,
                         particiones, carpeta, reanudar=False):
    """Entrena un experimento de fine-tuning y guarda el mejor modelo según macro-F1 de validación.

    `ponderada` es la única diferencia entre FT1 (False) y FT2 (True). No mezcla
    ejecuciones distintas en una carpeta y permite reanudar una interrumpida.
    Devuelve el resumen del entrenamiento.
    """
    from transformers import (
        AutoModelForSequenceClassification, Trainer, TrainingArguments,
        EarlyStoppingCallback, set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise RuntimeError("Este entrenamiento está preparado para Colab con CUDA")
    carpeta = Path(carpeta) / nombre
    model_id, revision = MODELOS["bert"]
    labels = np.asarray(datasets["train"]["labels"])
    frecuencias = np.bincount(labels, minlength=len(codigos))
    assert (frecuencias > 0).all()
    # Pesos "balanced": N / (K * n_c), calculados solo con train.
    pesos = torch.tensor(len(labels) / (len(codigos) * frecuencias), dtype=torch.float32)
    configuracion = {
        "modelo": model_id, "revision": revision, "ponderada": ponderada,
        "codigos": codigos.tolist(), "pesos": pesos.tolist(),
        "huellas": {s: huella_dataset(particiones[s]) for s in ["train", "val"]},
        "epocas": 3, "batch": 8, "acumulacion": 4,
        "learning_rate": 2e-5, "weight_decay": 0.01, "semilla": 42,
        "versiones": {
            p: version(p) for p in ["torch", "transformers", "datasets", "accelerate"]
        },
    }
    ruta_config = carpeta / "configuracion.json"
    if carpeta.exists() and any(carpeta.iterdir()):
        if not ruta_config.exists() or leer_json(ruta_config) != configuracion:
            raise ValueError(f"Usa otra carpeta: {carpeta} contiene otra ejecución")
        if (carpeta / "resumen.json").exists():
            print(f"{nombre} ya terminó; se reutiliza su resumen.")
            return leer_json(carpeta / "resumen.json")
        if not reanudar and any(p.name != "configuracion.json" for p in carpeta.iterdir()):
            raise ValueError("Hay una ejecución incompleta; indica reanudar=True")
    checkpoint = get_last_checkpoint(str(carpeta)) if reanudar else None
    if reanudar and checkpoint is None:
        raise FileNotFoundError("No hay checkpoint desde el que reanudar")
    guardar_json(ruta_config, configuracion)
    # Actualizaciones por época: lotes de 8 con acumulación de 4 (lote efectivo de 32).
    actualizaciones = math.ceil(math.ceil(len(labels) / 8) / 4)
    argumentos = TrainingArguments(
        output_dir=str(carpeta), learning_rate=2e-5,
        num_train_epochs=3, per_device_train_batch_size=8,
        per_device_eval_batch_size=8, gradient_accumulation_steps=4,
        # Warmup durante el 10 % de las actualizaciones totales.
        weight_decay=0.01, warmup_steps=math.ceil(0.1 * actualizaciones * 3),
        optim="adamw_torch", lr_scheduler_type="linear", fp16=True, bf16=False,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="macro_f1",
        greater_is_better=True, logging_steps=50, seed=42, data_seed=42,
        report_to="none", push_to_hub=False, remove_unused_columns=True,
    )
    guardar_json(carpeta / "argumentos.json", {
        k: v for k, v in argumentos.to_dict().items() if k != "logging_dir"
    })
    label2id = {str(c): i for i, c in enumerate(codigos)}
    id2label = {i: str(c) for i, c in enumerate(codigos)}
    modelo = trainer = None
    try:
        set_seed(42)
        modelo = AutoModelForSequenceClassification.from_pretrained(
            model_id, revision=revision, num_labels=len(codigos),
            label2id=label2id, id2label=id2label,
            problem_type="single_label_classification",
        )
        if checkpoint:
            restaurar_checkpoint(modelo, checkpoint)
        from transformers import DataCollatorWithPadding
        trainer = Trainer(
            model=modelo, args=argumentos,
            train_dataset=datasets["train"], eval_dataset=datasets["val"],
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_loss_func=crear_perdida(pesos if ponderada else None),
            compute_metrics=metricas_trainer,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        comienzo = time.perf_counter()
        resultado = trainer.train(resume_from_checkpoint=checkpoint)
        segundos = time.perf_counter() - comienzo
        assert trainer.state.best_metric is not None
        # La restauración automática avisó de nombres LayerNorm distintos: se recarga y verifica.
        restaurar_checkpoint(trainer.model, trainer.state.best_model_checkpoint)
        trainer.save_model(str(carpeta / "modelo_seleccionado"))
        tokenizer.save_pretrained(carpeta / "modelo_seleccionado")
        trainer.save_state()
        pd.DataFrame(trainer.state.log_history).to_csv(
            carpeta / "historial.csv", index=False
        )
        resumen = {
            "experimento": nombre,
            "mejor_macro_f1_val": float(trainer.state.best_metric),
            "mejor_checkpoint": trainer.state.best_model_checkpoint,
            "duracion_entrenamiento_segundos": segundos,
            "metricas_train": resultado.metrics,
            "checkpoint_restaurado_y_verificado": True, "test_evaluado": False,
        }
        guardar_json(carpeta / "resumen.json", resumen)
        return resumen
    finally:
        del trainer, modelo
        gc.collect()
        torch.cuda.empty_cache()


def seleccionar_experimento(carpeta, destino):
    """Elige entre FT1 y FT2 por macro-F1 de validación y guarda la comparación."""
    carpeta, destino = Path(carpeta), Path(destino)
    resumenes = [
        leer_json(carpeta / nombre / "resumen.json")
        for nombre in ["FT1_estandar", "FT2_ponderada"]
    ]
    tabla = pd.DataFrame([{
        "experimento": r["experimento"],
        "macro_f1_val": r["mejor_macro_f1_val"],
        "checkpoint": r["mejor_checkpoint"],
        "segundos_entrenamiento": r["duracion_entrenamiento_segundos"],
    } for r in resumenes]).sort_values("macro_f1_val", ascending=False)
    mejor = tabla.iloc[0]
    decision = {
        "experimento": str(mejor["experimento"]), "modelo_base": MODELOS["bert"][0],
        "revision_base": MODELOS["bert"][1],
        "checkpoint": str(mejor["checkpoint"]),
        "modelo_guardado": str(carpeta / mejor["experimento"] / "modelo_seleccionado"),
        "macro_f1_val": float(mejor["macro_f1_val"]),
        "criterio": "mayor macro-F1 de validacion",
        "test_utilizado_para_seleccionar": False,
    }
    guardar_json(destino / "seleccion_ft.json", decision)
    tabla.to_csv(destino / "comparacion_ft_val.csv", index=False)
    return tabla, decision


def guardar_predicciones(carpeta_modelo, decision, datasets, tokenizer,
                         codigos, particiones, destino):
    """Predice validación y test con el modelo elegido y guarda los CSV.

    Solo calcula métricas de validación, para comprobar que se reproduce el macro-F1
    del entrenamiento. Las de test se calculan en el notebook 05.
    """
    from transformers import Trainer, TrainingArguments, DataCollatorWithPadding

    destino = Path(destino)
    nombre = "bert_ft_ponderada" if decision["experimento"] == "FT2_ponderada" else "bert_ft_estandar"
    rutas = [destino / f"preds_{nombre}_{s}.csv" for s in ["val", "test"]]
    rutas.append(destino / f"{nombre}_metadata.json")
    if any(p.exists() for p in rutas):
        raise FileExistsError("Ya hay predicciones en el destino; usa otra carpeta")
    modelo = trainer = None
    try:
        modelo = cargar_checkpoint(carpeta_modelo)
        assert [modelo.config.id2label[i] for i in range(len(codigos))] == list(map(str, codigos))
        args = TrainingArguments(
            output_dir=str(destino), per_device_eval_batch_size=8,
            fp16=torch.cuda.is_available(), report_to="none",
            remove_unused_columns=True,
        )
        trainer = Trainer(
            model=modelo, args=args, processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
        )
        metricas_val, tiempos = None, {}
        for split in ["val", "test"]:
            datos = particiones[split]
            np.testing.assert_array_equal(
                np.asarray(datasets[split]["projectID"]), datos["projectID"].to_numpy()
            )
            salida = trainer.predict(datasets[split].remove_columns(["labels"]))
            logits = salida.predictions
            if isinstance(logits, tuple):
                logits = logits[0]
            assert logits.shape == (len(datos), len(codigos))
            assert np.isfinite(logits).all()
            # De índice de clase a código EuroSciVoc original.
            pred = codigos[np.argmax(logits, axis=-1)]
            tiempos[split] = salida.metrics
            if split == "val":
                metricas_val = {
                    k: float(v) for k, v in compute_metrics(datos["label_l2"], pred).items()
                }
                # Debe coincidir con el macro-F1 que obtuvo el modelo al entrenar.
                assert np.isclose(
                    metricas_val["macro_f1"], decision["macro_f1_val"], atol=1e-6, rtol=0
                )
            ruta = save_predictions(
                nombre, split, datos["projectID"], datos["label_l2"], pred,
                results_dir=destino,
            )
            recuperado = pd.read_csv(ruta)
            for k, valor in [
                ("projectID", datos["projectID"]), ("y_true", datos["label_l2"]),
                ("y_pred", pred),
            ]:
                np.testing.assert_array_equal(recuperado[k], valor)
        informe = {
            "seleccion": decision, "codigos_clases_por_indice": codigos.tolist(),
            "max_length": 512, "padding": "dinamico",
            "metricas_val": metricas_val, "estadisticas_inferencia": tiempos,
            "checkpoint_restaurado_y_verificado": True,
            "metricas_test_calculadas": False,
        }
        guardar_json(rutas[-1], informe)
        return informe
    finally:
        del trainer, modelo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()



def figuras_finetuning(resultados, destino):
    """Genera las curvas de entrenamiento y el resumen de modelos en validación."""
    import matplotlib.pyplot as plt

    resultados, destino = Path(resultados), Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    resumen = [{
        "modelo": "BERT mean + LR",
        **leer_json(resultados / "bert_mean_logreg_metadata.json")["metricas_val"],
    }]
    for columna, nombre in enumerate(["FT1_estandar", "FT2_ponderada"]):
        historial = pd.read_csv(
            resultados / f"transformers/finetuning/{nombre}/historial.csv"
        )
        ev = historial[historial.eval_macro_f1.notna()]
        tr = historial[historial.loss.notna()]
        axes[0, 0].plot(ev.epoch, ev.eval_macro_f1, "o-", label=nombre)
        axes[0, 1].plot(ev.epoch, ev.eval_accuracy, "o-", label=nombre)
        ax = axes[1, columna]
        ax.plot(tr.epoch, tr.loss, label="Train por ventana")
        ax.plot(ev.epoch, ev.eval_loss, "o--", label="Validación por época")
        ax.set_title(f"Pérdida: {nombre}")
        ax.set_ylabel("Pérdida")
        mejor = ev.loc[ev.eval_macro_f1.idxmax()]
        resumen.append({
            "modelo": nombre, "accuracy": mejor.eval_accuracy,
            "macro_f1": mejor.eval_macro_f1, "weighted_f1": mejor.eval_weighted_f1,
        })
    axes[0, 0].set_title("Macro-F1 de validación")
    axes[0, 1].set_title("Accuracy de validación")
    for ax in axes.flat:
        ax.set_xlabel("Época")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.suptitle("Fine-tuning: las pérdidas tienen distinta ponderación")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(destino / "isa_finetuning_curvas.png", dpi=200)
    plt.close(fig)

    tabla = pd.DataFrame(resumen).set_index("modelo")
    ax = tabla[["accuracy", "macro_f1", "weighted_f1"]].plot.bar(
        figsize=(10, 5), rot=0, ylim=(0, 0.7)
    )
    ax.set_ylabel("Puntuación en validación")
    ax.set_title("Modelos de Isa: resultados observados en validación")
    ax.figure.tight_layout()
    ax.figure.savefig(destino / "isa_modelos_val.png", dpi=200)
    plt.close(ax.figure)

