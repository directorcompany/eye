import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

# === НАСТРОЙКИ ===
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
MODEL_DIR = 'model'
IMG_SIZE = (224, 224)
CLASS_LABELS = ['cataract', 'diabetic_retinopathy', 'glaucoma', 'normal']

# === ИНИЦИАЛИЗАЦИЯ FLASK ===
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# === ЗАГРУЗКА МОДЕЛИ ===
print("[INFO] Загружается модель...")
model = tf.saved_model.load(MODEL_DIR)
infer = model.signatures["serving_default"]
input_key = list(infer.structured_input_signature[1].keys())[0]
output_key = list(infer(tf.random.normal((1, *IMG_SIZE, 3))).keys())[0]
print("[INFO] Модель загружена.")

# === ХЕЛПЕР ===
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict(image_path):
    img = image.load_img(image_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    input_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    output = infer(**{input_key: input_tensor})
    probs = output[output_key].numpy()[0]
    predicted_index = np.argmax(probs)
    predicted_class = CLASS_LABELS[predicted_index]
    confidence = probs[predicted_index]
    return predicted_class, confidence, probs

# === МАРШРУТЫ ===
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='Файл не был загружен.')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='Файл не выбран.')
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            predicted_class, confidence, probs = predict(filepath)

            return render_template(
                'index.html',
                image_path=filepath,
                predicted_class=predicted_class,
                confidence=confidence,
                probs=zip(CLASS_LABELS, probs)
            )
    return render_template('index.html')

# === ЗАПУСК ===
if __name__ == '__main__':
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    app.run(debug=True)