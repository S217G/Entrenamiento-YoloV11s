import cv2
from ultralytics import YOLO
from flask import Flask, Response
import os

#os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
model = YOLO('best.pt')
rtmp_url = "rtmp://rtmp-server:1935/live/balatro"

app = Flask(__name__)

def generate_frames():
    cap = cv2.VideoCapture(rtmp_url)
    frame_count = 0 
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # PROCESAR SOLO 1 DE CADA 3 CUADROS para liberar a la CPU
        frame_count += 1
        if frame_count % 3 != 0:
            continue

        # Recortamos la imagen para que la IA no procese los bordes innecesarios
        # Esto ahorra mucha CPU en tu laptop.
        h_orig, w_orig, _ = frame.shape
        roi_top = int(h_orig * 0.45)    # Ignora el 45% superior (Jokers y puntaje)
        roi_bottom = int(h_orig * 0.88) # Ignora el 12% inferior (Botones)
        frame_roi = frame[roi_top:roi_bottom, :]

        # Inferencia
        results = model.predict(frame_roi, conf=0.42, iou=0.5, device=0, verbose=False)
        # En lugar de usar results[0].plot(), dibujamos nosotros para filtrar cuadros pequeños
        annotated_frame = frame.copy() # Usamos el original para mostrar todo el juego

        for r in results:
            for box in r.boxes:
                # Obtener coordenadas del cuadro (relativas al ROI)
                x1, y1, x2, y2 = box.xyxy[0]
                w_box = x2 - x1
                h_box = y2 - y1
                conf = box.conf[0]
                cls = int(box.cls[0])
                label = model.names[cls]

                # SOLO DIBUJAR SI EL CUADRO TIENE UN TAMAÑO MÍNIMO (Evita errores del fondo)
                if w_box > 25 and h_box > 40: 
                    # Ajustamos la coordenada Y sumándole el recorte que hicimos arriba
                    y1_real = int(y1 + roi_top)
                    y2_real = int(y2 + roi_top)
                    x1_real = int(x1)
                    x2_real = int(x2)

                    # Dibujar el rectángulo en el frame original
                    cv2.rectangle(annotated_frame, (x1_real, y1_real), (x2_real, y2_real), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"{label} {conf:.2f}", (x1_real, y1_real - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)