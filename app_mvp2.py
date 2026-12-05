import hashlib
import os
import sqlite3
from datetime import datetime, timezone

import streamlit as st
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-Model"
FAKE_IDX = 0  # Según id2label {0: 'Fake', 1: 'Real'}
DB_PATH = "mvp_triaje.db"

st.set_page_config(
    page_title="MVP Triaje y Respuesta Post-Filtración",
    layout="wide",
)


def formatear_porcentaje(prob: float) -> str:
    """Formatea una probabilidad (0.0 a 1.0) en porcentaje consistente en toda la app."""
    return f"{prob * 100:.2f} %"


def calcular_sha256(data: bytes) -> str:
    """Calcula el hash SHA-256 en hexadecimal sobre los bytes en memoria."""
    return hashlib.sha256(data).hexdigest()


def init_db(db_path: str = DB_PATH) -> None:
    """Crea la tabla local anónima sin campos de identidad personal y asegura hash_sha256."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS registros_triaje (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            modelo TEXT NOT NULL,
            prob_fake REAL NOT NULL,
            prob_real REAL NOT NULL,
            clasificacion_orientativa TEXT NOT NULL,
            estado_imagen TEXT NOT NULL,
            pasos_registrados TEXT NOT NULL,
            nota_operativa TEXT,
            hash_sha256 TEXT
        )
        """
    )
    cur.execute("PRAGMA table_info(registros_triaje)")
    columnas_existentes = {fila[1] for fila in cur.fetchall()}
    if "hash_sha256" not in columnas_existentes:
        cur.execute("ALTER TABLE registros_triaje ADD COLUMN hash_sha256 TEXT")
    conn.commit()
    conn.close()


def guardar_registro(
    modelo: str,
    prob_fake: float,
    prob_real: float,
    clasificacion: str,
    estado_imagen: str,
    pasos: list[str],
    nota: str,
    hash_sha256: str,
    db_path: str = DB_PATH,
) -> int:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cur.execute(
        """
        INSERT INTO registros_triaje (
            timestamp_utc, modelo, prob_fake, prob_real,
            clasificacion_orientativa, estado_imagen, pasos_registrados,
            nota_operativa, hash_sha256
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            modelo,
            round(prob_fake, 4),
            round(prob_real, 4),
            clasificacion,
            estado_imagen,
            " | ".join(pasos) if pasos else "Ninguno marcado",
            nota.strip(),
            hash_sha256,
        ),
    )
    conn.commit()
    row_id = cur.lastrowid
    conn.close()
    return int(row_id)


def listar_registros(db_path: str = DB_PATH, limit: int = 20):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, timestamp_utc, clasificacion_orientativa, prob_fake,
               estado_imagen, pasos_registrados, nota_operativa, hash_sha256
        FROM registros_triaje
        ORDER BY id DESC
        LIMIT ?
        """,
        (limit,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows


@st.cache_resource
def cargar_modelo(model_id: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id).to(device)
    model.eval()
    return processor, model, device


def predecir_imagen(pil_img: Image.Image, processor, model, device):
    rgb_img = pil_img.convert("RGB")
    inputs = processor(images=rgb_img, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0)
    p_fake = float(probs[FAKE_IDX].item())
    p_real = float(probs[1 - FAKE_IDX].item())
    etiqueta = "Sintética / Manipulada (orientativo)" if p_fake >= 0.5 else "Real (orientativo)"
    return p_fake, p_real, etiqueta


init_db()

st.title("Prototipo MVP: Triaje Técnico Orientativo y Guía Post-Filtración")
st.warning(
    "**Advertencia de alcance y margen de error:** Este prototipo no emite un peritaje forense ni "
    "asesoramiento jurídico. En pruebas sobre 1.000 imágenes balanceadas, el modelo base alcanzó "
    "81,4 % de exactitud original (con 35,4 % de falsos negativos en sintéticas) y entre 82,4 % y "
    "85,6 % bajo compresión JPEG (`q=40` y `q=75`), donde suben los falsos positivos al comprimir "
    "la imagen. Las imágenes reenviadas por mensajería o redes suelen estar comprimidas o recortadas."
)

col_izq, col_der = st.columns([1.15, 1])

with col_izq:
    st.subheader("1. Verificación orientativa de imagen")
    archivo = st.file_uploader(
        "Seleccioná una imagen facial (JPG, PNG o WEBP). No se guarda la imagen en la base de datos.",
        type=["jpg", "jpeg", "png", "webp"],
    )
    estado_imagen = st.selectbox(
        "Estado percibido de la imagen",
        [
            "Posible reenvío por chat / red social (probable compresión JPEG)",
            "Captura de pantalla o recorte",
            "Archivo sin reenvío aparente",
            "No determinado",
        ],
    )

    if archivo is not None:
        raw_bytes = archivo.getvalue()
        img = Image.open(archivo)
        st.image(img, caption="Imagen cargada (procesada en memoria, no persistida)", width=280)

        if st.button("Ejecutar análisis orientativo", type="primary"):
            with st.spinner("Evaluando imagen y calculando hash SHA-256..."):
                img_hash = calcular_sha256(raw_bytes)
                processor, model, device = cargar_modelo(MODEL_ID)
                p_fake, p_real, etiqueta = predecir_imagen(img, processor, model, device)

            st.session_state["ultimo_resultado"] = {
                "p_fake": p_fake,
                "p_real": p_real,
                "etiqueta": etiqueta,
                "estado_imagen": estado_imagen,
                "hash_sha256": img_hash,
            }

    if "ultimo_resultado" in st.session_state:
        res = st.session_state["ultimo_resultado"]
        pct_fake_str = formatear_porcentaje(res["p_fake"])
        pct_real_str = formatear_porcentaje(res["p_real"])

        m1, m2 = st.columns(2)
        m1.metric("Probabilidad orientativa FAKE", pct_fake_str)
        m2.metric("Probabilidad orientativa REAL", pct_real_str)
        st.info(
            f"**Lectura orientativa (umbral 0,50):** {res['etiqueta']} — "
            f"Probabilidad FAKE: **{pct_fake_str}**"
        )
        st.caption(f"Hash SHA-256 de la imagen (usuario): `{res['hash_sha256']}`")

        st.subheader("2. Registro local anónimo de seguimiento (SQLite)")
        st.caption("No ingreses nombres, DNI, correos, teléfonos ni datos identificatorios de personas.")
        pasos = st.multiselect(
            "Acciones ya realizadas o previstas",
            [
                "Evitar reenviar o replicar la imagen",
                "Conservar respaldo local básico del contexto/fecha sin difundir",
                "Dar aviso a un adulto referente / familia",
                "Informar a autoridad escolar o equipo de orientación",
                "Solicitar reporte/baja en la plataforma o canal correspondiente",
            ],
        )
        nota = st.text_input(
            "Nota operativa breve (opcional, sin datos personales)",
            placeholder="Ej.: reenviada en grupo escolar, se derivó a preceptoria/dirección",
        )

        if st.button("Guardar registro anónimo"):
            reg_id = guardar_registro(
                modelo=MODEL_ID,
                prob_fake=res["p_fake"],
                prob_real=res["p_real"],
                clasificacion=res["etiqueta"],
                estado_imagen=res["estado_imagen"],
                pasos=pasos,
                nota=nota,
                hash_sha256=res["hash_sha256"],
            )
            st.success(f"Registro guardado localmente en SQLite con ID #{reg_id} (sin datos personales).")

with col_der:
    st.subheader("3. Ruta operativa post-filtración")
    st.markdown(
        """
- **No difundir ni reenviar:** Reenviar la imagen amplifica el daño y dificulta frenar su circulación.
- **Resguardar contexto básico:** Anotá fecha, hora aproximada, plataforma o canal donde apareció y enlace/origen si existe, evitando exponer datos innecesarios.
- **Activar red adulta e institucional:** Comunicar el hecho a una persona adulta de confianza, familia o autoridad escolar para evitar que quede minimizado como "broma".
- **Recordar los límites técnicos y legales:** Un puntaje del modelo no sustituye una pericia ni resuelve por sí solo los vacíos normativos cuando el montaje afecta el honor sin contenido sexual explícito o involucra menores; la intervención institucional y familiar es central.
        """
    )

st.divider()
st.subheader("Vista de administración — Hash SHA-256 y trazabilidad local")
if "ultimo_resultado" in st.session_state:
    res_admin = st.session_state["ultimo_resultado"]
    st.markdown(
        f"- **Último Hash SHA-256 calculado (administrador):** `{res_admin['hash_sha256']}`\n"
        f"- **Probabilidad orientativa FAKE:** **{formatear_porcentaje(res_admin['p_fake'])}** "
        f"| **Clasificación:** {res_admin['etiqueta']}"
    )
else:
    st.caption("Ejecutá un análisis sobre una imagen para visualizar aquí el último hash SHA-256 calculado.")

st.subheader("Historial local anónimo (últimos 20 registros en SQLite)")
registros = listar_registros(DB_PATH, limit=20)
if registros:
    st.dataframe(
        [
            {
                "ID": r[0],
                "Fecha/Hora UTC": r[1],
                "Clasificación orientativa": r[2],
                "Prob. Fake": formatear_porcentaje(float(r[3])),
                "Estado imagen": r[4],
                "Pasos marcados": r[5],
                "Nota": r[6],
                "Hash SHA-256": r[7] if r[7] else "No registrado",
            }
            for r in registros
        ],
        use_container_width=True,
    )
else:
    st.caption("Aún no hay registros guardados en `mvp_triaje.db`.")