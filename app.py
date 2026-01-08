# ...existing code...
from flask import *
from flask_mysqldb import *
import librosa
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model
from werkzeug.utils import secure_filename
import os
import logging

# Basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Check optional dependencies used by librosa (resampy)
try:
    import resampy  # noqa: F401
except Exception:
    logger.warning("Optional dependency 'resampy' not installed. Install with: python -m pip install resampy")

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB
UPLOAD_FOLDER = os.path.join('static', 'tests')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

app.secret_key = "speech emotion recognization"

# MySQL config - update credentials if needed
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'rules'
app.config['MYSQL_DB'] = 'speech_emotion_recognization'
mysql = MySQL(app)

try:
    cursor = mysql.connection.cursor()
    cursor.execute("SELECT 1")
    logger.info("MySQL Connection Successful")
except Exception as e:
    logger.error(f"MySQL Connection Error: {e}")

ALLOWED_EXTENSIONS = {'wav', 'mp3'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/signup')
def signup():
    return render_template('signup.html')


@app.route('/insertvalues', methods=['POST'])
def insertvalues():
    cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    uname = request.form.get('username')
    pwd = request.form.get('password')
    email = request.form.get('email')

    cursor.execute("insert into signup values(%s,%s,%s)", (uname, email, pwd))
    mysql.connection.commit()
    return 'insert success. Please login again by going back to login page'


@app.route('/loginvalidation', methods=['POST'])
def loginvalidation():
    cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
    user = request.form.get('username')
    pwd = request.form.get('password')
    cursor.execute("select * from signup where username=%s and password=%s", (user, pwd))
    if cursor.fetchone():
        return render_template("upload.html")
    else:
        return 'login fail'


# Upload / prediction route
@app.route('/submit', methods=['POST'])
def submit():
    if 'wavfile' not in request.files:
        logger.debug("No file part in request")
        return 'No file uploaded', 400

    file = request.files['wavfile']
    if file.filename == '':
        logger.debug("No file selected")
        return 'No file selected', 400

    if not allowed_file(file.filename):
        logger.debug("Invalid file format: %s", file.filename)
        return 'Invalid file format. Please upload WAV or MP3 file', 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

    try:
        logger.info("Attempting to save file to: %s", save_path)
        file.save(save_path)
        logger.info("File saved successfully: %s", save_path)
    except Exception as e:
        logger.exception("Error saving file")
        return f'Error uploading file: {str(e)}', 500

    # Run prediction
    try:
        prediction = ANN_print_prediction(save_path)
        return render_template("prediction.html", prediction=prediction, audio_path=save_path)
    except Exception as e:
        logger.exception("Error in prediction")
        return f'Error processing audio: {str(e)}', 500


# Feature extraction with fallback if resampling / resampy not available
def extract_feature(audio_path):
    try:
        # Preferred: librosa will resample to sr=22050 using resampy (faster)
        audio_data, sample_rate = librosa.load(audio_path, sr=22050, res_type="kaiser_fast")
    except Exception as e:
        logger.warning("librosa.load(sr=22050) failed (%s). Retrying with sr=None (no resampling).", e)
        audio_data, sample_rate = librosa.load(audio_path, sr=None)
    feature = librosa.feature.mfcc(y=audio_data, sr=sample_rate, n_mfcc=40)
    feature_scaled = np.mean(feature.T, axis=0)
    return np.array([feature_scaled])


def ANN_print_prediction(audio_path):
    if Model1_ANN is None:
        raise RuntimeError("Model not loaded. Check server logs for load errors.")
    if le is None:
        raise RuntimeError("Label encoder not initialized.")

    prediction_feature = extract_feature(audio_path)
    preds = Model1_ANN.predict(prediction_feature)
    predicted_vector = np.argmax(preds, axis=-1)
    predicted_class = le.inverse_transform(predicted_vector)
    return predicted_class[0]


# Load model and label encoder with clear logging and safe failure
Model1_ANN = None
le = None
try:
    final = pd.read_pickle("extracted_df.pkl")
    y = np.array(final["Emotions"].tolist())
    le = LabelEncoder()
    le.fit_transform(y)
    logger.info("Label encoder loaded and fitted.")
except Exception as e:
    logger.exception("Failed to load or fit label encoder (extracted_df.pkl)")

try:
    Model1_ANN = load_model("Model1.h5")
    logger.info("Keras model loaded successfully.")
except Exception as e:
    logger.exception("Failed to load Model1.h5. Prediction will not work until model is available.")

@app.route('/performance')
def performance():
    return render_template('performance.html')


if __name__ == '__main__':
    app.run(debug=True)
