
import streamlit as st
import streamlit_webrtc
import mediapipe as mp
import cv2
import av
import time
import threading
import os

from collections import deque

# --------------------------------------------------
# 1. CONFIGURACION DE LA APLICACION
# --------------------------------------------------

st.set_page_config(
    page_title="Ejercicios Faciales",
    page_icon="😊",
    layout="centered"
)

st.title("Detector de Ejercicios Faciales")
st.write("Reconocimiento facial mediante MediaPipe.")

# --------------------------------------------------
# 2. UMBRALES PERSONALIZADOS
# --------------------------------------------------

umbrales = {
    "mouthSmileLeft": 0.50,
    "mouthSmileRight": 0.50,
    "jawOpen": 0.30,
    "browInnerUp": 0.55,
    "eyeBlinkLeft": 0.45,
    "eyeBlinkRight": 0.40,
    "mouthPucker": 0.50
}

# --------------------------------------------------
# 3. CONFIGURACION DE LOS EJERCICIOS
# --------------------------------------------------

ejercicios = {
    "sonreir": ["mouthSmileLeft", "mouthSmileRight"],
    "abrir_boca": ["jawOpen"],
    "levantar_cejas": ["browInnerUp"],
    "cerrar_ojos": ["eyeBlinkLeft", "eyeBlinkRight"],
    "fruncir_labios": ["mouthPucker"]
}

nombres = {
    "sonreir": "Sonreir",
    "abrir_boca": "Abrir boca",
    "levantar_cejas": "Levantar cejas",
    "cerrar_ojos": "Cerrar ojos",
    "fruncir_labios": "Fruncir labios"
}

# --------------------------------------------------
# 4. CLASE PARA PROCESAR LA CAMARA
# --------------------------------------------------

class DetectorFacial:

    def __init__(self):

        self.lock = threading.Lock()

        # Historial de detecciones de cada ejercicio
        self.historial = {
            nombre: deque(maxlen=5)
            for nombre in ejercicios
        }

        # Contadores de repeticiones
        self.conteos = {
            nombre: 0
            for nombre in ejercicios
        }

        # Estado de cada ejercicio
        self.activos = {
            nombre: False
            for nombre in ejercicios
        }

        # Localizamos el modelo facial
        ruta_modelo = os.path.join(
            os.path.dirname(__file__),
            "face_landmarker.task"
        )

        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(
                "No se encontro face_landmarker.task"
            )

        # Configuramos MediaPipe para procesar video
        opciones = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=ruta_modelo
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True
        )

        self.detector = (
            mp.tasks.vision.FaceLandmarker
            .create_from_options(opciones)
        )

        self.ultimo_tiempo = 0

    # --------------------------------------------------
    # 5. RECONOCER LOS EJERCICIOS
    # --------------------------------------------------

    def reconocer(self, valores, nombre):

        expresiones = ejercicios[nombre]

        resultados = [
            valores.get(expresion, 0) >= umbrales[expresion]
            for expresion in expresiones
        ]

        return all(resultados)

    # --------------------------------------------------
    # 6. ACTUALIZAR EL CONTEO
    # --------------------------------------------------

    def actualizar_conteo(self, nombre, detectado):

        historial = self.historial[nombre]
        historial.append(detectado)

        positivos = sum(historial)

        movimiento = positivos >= 3

        if movimiento and not self.activos[nombre]:

            self.conteos[nombre] += 1
            self.activos[nombre] = True

        elif not movimiento:

            self.activos[nombre] = False

    # --------------------------------------------------
    # 7. PROCESAR CADA FOTOGRAMA
    # --------------------------------------------------

    def procesar(self, frame):

        imagen = frame.to_ndarray(format="bgr24")

        imagen_rgb = cv2.cvtColor(
            imagen,
            cv2.COLOR_BGR2RGB
        )

        imagen_mp = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=imagen_rgb
        )

        # Creamos una marca de tiempo creciente
        tiempo_actual = time.monotonic_ns() // 1_000_000

        tiempo_actual = max(
            tiempo_actual,
            self.ultimo_tiempo + 1
        )

        self.ultimo_tiempo = tiempo_actual

        resultado = self.detector.detect_for_video(
            imagen_mp,
            tiempo_actual
        )

        if resultado.face_blendshapes:

            valores = {
                expresion.category_name: expresion.score
                for expresion in resultado.face_blendshapes[0]
            }

            with self.lock:

                for nombre in ejercicios:

                    detectado = self.reconocer(
                        valores,
                        nombre
                    )

                    self.actualizar_conteo(
                        nombre,
                        detectado
                    )

                # Mostrar resultados sobre el video
                y = 35

                for nombre, cantidad in self.conteos.items():

                    texto = (
                        f"{nombres[nombre]}: {cantidad}"
                    )

                    cv2.putText(
                        imagen,
                        texto,
                        (15, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2
                    )

                    y += 35

        else:

            cv2.putText(
                imagen,
                "No se detecta un rostro",
                (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            imagen,
            format="bgr24"
        )


# --------------------------------------------------
# 8. CREAR EL DETECTOR
# --------------------------------------------------

if "detector_facial" not in st.session_state:

    try:
        st.session_state.detector_facial = DetectorFacial()

    except Exception as error:
        st.error(f"Error al iniciar MediaPipe: {error}")
        st.stop()

detector_facial = st.session_state.detector_facial

# --------------------------------------------------
# 9. ACTIVAR LA CAMARA
# --------------------------------------------------

st.subheader("Camara en tiempo real")

st.write(
    "Presiona START y permite el acceso a tu camara."
)

streamlit_webrtc.webrtc_streamer(
    key="camara-facial",
    video_frame_callback=detector_facial.procesar,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    rtc_configuration={
        "iceServers": [
            {"urls": ["stun:stun.l.google.com:19302"]}
        ]
    },
    async_processing=True
)

st.info(
    "Las repeticiones se muestran directamente sobre el video."
)

st.caption(
    "Las imagenes se procesan en memoria y no se guardan."
)
