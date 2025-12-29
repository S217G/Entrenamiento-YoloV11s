FROM ultralytics/ultralytics:latest

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Instalar dependencias para visualización y OpenCV
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    python3-tk

# INSTALAR FLASK
RUN pip install flask

COPY . .

# Comando por defecto
CMD ["python", "detect.py"]