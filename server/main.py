# import os
# os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
# os.environ['MKL_THREADING_LAYER']='GNU'
# os.environ['MKL_SERVICE_FORCE_INTEL']='1'
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import os
import logging

logging.basicConfig(level=logging.INFO)

# Allow a mock mode for quick dev without downloading large transformer models.
# Set environment variable MOCK_MODE=1 to enable.
MOCK_MODE = os.environ.get('MOCK_MODE', '0') == '1'

pipe = None
llm_pipeline = None
classifier = None
if MOCK_MODE:
    logging.info("MOCK_MODE enabled: endpoints will return mocked responses and models will not be loaded.")
else:
    # Try to create pipelines but handle failures gracefully (models may be large/offline)
    try:
        # Import transformers lazily so mock mode doesn't require the package to be installed
        from transformers import pipeline as hf_pipeline
        pipe = hf_pipeline("image-classification", model="dewifaj/alzheimer_mri_classification")
        llm_pipeline = hf_pipeline("text-generation", model="microsoft/biogpt")
        classifier = hf_pipeline(model="lxyuan/vit-xray-pneumonia-classification")
        logging.info("Loaded transformer pipelines")
    except Exception as e:
        logging.warning(f"Could not load transformer pipelines at import time: {e}")
        logging.warning("The server will still start but model endpoints will return an error until models are available.")

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER



@app.route("/hello")
def sayHi():
    return "<p>Hello, World!</p>"


@app.route("/upload-photo", methods=["POST"])
def receivePhoto():
    file = request.files['image']
    if file:
        print("upload intp")
        filename = secure_filename(file.filename)
        if not filename:
            filename = 'image'
        filename = filename if os.path.splitext(filename)[1] else filename + '.jpg'
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        return jsonify({'message': 'Image uploaded successfully',
                        'status': "success"}), 200
    else:
        return jsonify({'error': 'File type not allowed'}), 400

@app.route("/process-image", methods=["GET"])
def processImage():
    print("starting process image")
    # If mock mode is enabled, return a fake result for quick dev/test
    if MOCK_MODE:
        return jsonify({"result": [{"label": "Pneumonia", "score": 0.87}]}), 200
    if classifier is None:
        return jsonify({"error": "Model not loaded"}), 500
    # look for a recent file in uploads
    uploads_dir = app.config['UPLOAD_FOLDER']
    target = os.path.join(uploads_dir, 'image.jpg')
    if not os.path.exists(target):
        # try any file
        files = [os.path.join(uploads_dir, f) for f in os.listdir(uploads_dir) if os.path.isfile(os.path.join(uploads_dir,f))]
        if not files:
            return jsonify({"error": "No uploaded images found"}), 400
        target = files[0]
    result = classifier(target)
    return jsonify({"result": result})

@app.route("/upload-photo-MRI", methods=["POST"])
def receivePhotoMRI():
    file = request.files['image']
    if file:
        filename = secure_filename(file.filename)
        if not filename:
            filename = 'image'
        filename = filename if os.path.splitext(filename)[1] else filename + '.jpg'
        mri_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'MRI')
        os.makedirs(mri_dir, exist_ok=True)
        save_path = os.path.join(mri_dir, filename)
        file.save(save_path)
        return jsonify({'message': 'Image uploaded successfully',
                        'status': "success"}), 200
    else:
        return jsonify({'error': 'File type not allowed'}), 400

@app.route("/process-image-MRI", methods=["GET"])
def processImageMRI():
    print("starting process image MRI")
    if MOCK_MODE:
        return jsonify({"result": [{"label": "mild demented", "score": 0.78}]}), 200
    if pipe is None:
        return jsonify({"error": "MRI model not loaded"}), 500
    mri_dir = os.path.join(app.config['UPLOAD_FOLDER'], 'MRI')
    target = os.path.join(mri_dir, 'image.jpg')
    if not os.path.exists(target):
        files = [os.path.join(mri_dir, f) for f in os.listdir(mri_dir) if os.path.isfile(os.path.join(mri_dir,f))] if os.path.exists(mri_dir) else []
        if not files:
            return jsonify({"error": "No MRI images found"}), 400
        target = files[0]
    result = pipe(target)
    return jsonify({"result": result})

@app.route("/get-advice", methods=["GET"])
def get_advice():
    """
    Generate medical advice based on patient info and analysis results.
    """
    try:
        # data = request.json
        # Extract and format patient details from request
         # # Extract data from request
        # name = data.get('name')
        # age = data.get('age')
        # gender = data.get('gender')
        # symptoms = data.get('symptoms')
        # mri_results = data.get('mri_results')
        # xray_results = data.get('xray_results')

        name = "krish"
        age = 30
        gender = "male"
        symptoms = "chest pain, shortness of breath"
        mri_results ="mild demented"
        xray_results = "90% pneumonia"
        # Construct prompt
        findings = f"X-ray: {xray_results}; MRI: {mri_results}"
        categories = ["Precautions", "food", "exercise"]
        # Dictionary to store results
        advice_results = {}
        
        # Generate advice for each category
        for category in categories:
            # If mock mode, bypass LLM and return canned advice
            if MOCK_MODE or llm_pipeline is None:
                if category == 'Precautions':
                    advice_results[category] = 'Keep rested; avoid strenuous activity; monitor symptoms; seek immediate help if breathing worsens; follow prescribed medications.'
                elif category == 'food':
                    advice_results[category] = 'Hydrating fluids, lean proteins, fruits with vitamin C, easily digestible meals, avoid processed foods.'
                elif category == 'exercise':
                    advice_results[category] = 'Gentle walking, breathing exercises, light stretching; avoid heavy lifting until cleared.'
            else:
                prompt = f"Given a {age}-year-old {gender} patient with symptoms: {symptoms} and findings: {mri_results}, {xray_results}, show me "
                if category == "Precautions":
                    prompt += ".5 precautionary advices that patient has to follow in this condition are"
                elif category == "food":
                    prompt += ".5 foods that might support speedy recovery are"
                elif category == "exercise":
                    prompt += ".5 suitable exercises or daily routine plans that patient has to follow in this condition are"

                result = llm_pipeline(prompt,
                                    max_length=200,
                                    do_sample=True,
                                    num_return_sequences=1)

                generated_text = result[0]['generated_text'].replace(prompt, "").strip()
                advice_results[category] = generated_text

            logging.info(advice_results)
        return jsonify({"status": "success", "advice": advice_results}), 200

    except Exception as e:
        print("error_aa_gyi")
        return jsonify({"status": "error", "message": str(e)}), 500


def ensure_dirs():
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(os.path.join(app.config['UPLOAD_FOLDER'], 'MRI'), exist_ok=True)


if __name__ == '__main__':
    ensure_dirs()
    # Run on all interfaces so emulator or device can reach it. Port 5000 is default for Flask.
    app.run(host='0.0.0.0', port=5000, debug=True)
