
from flask import Flask, render_template, request
import os
import cv2
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = 'static/uploads'
PROCESSED_FOLDER = 'static/processed'

# CREATE FOLDERS
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload():

    image = request.files['image']

    if image:

        # SAVE ORIGINAL IMAGE
        original_path = os.path.join(
            UPLOAD_FOLDER,
            image.filename
        )

        image.save(original_path)

        # READ IMAGE
        img = cv2.imread(original_path)

        # RESIZE FOR CONSISTENCY
        img = cv2.resize(img, (700, 500))

        # COPY IMAGE
        processed = img.copy()

        # GRAYSCALE
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # BLUR
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # EDGE DETECTION
        edges = cv2.Canny(blur, 50, 150)

        # FIND CONTOURS
        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        defect_count = 0

        # DRAW DETECTION BOXES
        for contour in contours:

            area = cv2.contourArea(contour)

            if area > 150:

                x, y, w, h = cv2.boundingRect(contour)

                cv2.rectangle(
                    processed,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 255),
                    2
                )

                cv2.putText(
                    processed,
                    'Defect Detected',
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2
                )

                defect_count += 1

        # STATUS PANEL
        cv2.rectangle(
            processed,
            (10, 10),
            (330, 140),
            (40, 40, 40),
            -1
        )

        cv2.putText(
            processed,
            'AI FABRIC INSPECTION',
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.putText(
            processed,
            f'Defects Found: {defect_count}',
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            processed,
            'Inspection Status: COMPLETE',
            (20, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # SAVE PROCESSED IMAGE
        processed_filename = 'processed_' + image.filename

        processed_path = os.path.join(
            PROCESSED_FOLDER,
            processed_filename
        )

        cv2.imwrite(processed_path, processed)

        return render_template(
            'result.html',
            original_image=original_path,
            processed_image=processed_path
        )

    return "No Image Uploaded"

if __name__ == '__main__':
    app.run(
        host='0.0.0.0',
        port=5000,
        debug=True
    )