import cv2
from ultralytics import YOLO
import easyocr

# Load YOLO model (license plate detector)
model = YOLO("runs/detect/train3/weights/best.pt")

# Initialize EasyOCR reader
reader = easyocr.Reader(['en'])

# Load test image
image_path = r"License-Plate-Recognition-11\valid\images\030aeb1dac498d8f_jpg.rf.4d36b882e54e0353c4a7ac179fd898ba.jpg"
img = cv2.imread(image_path)

# Run detection
results = model(image_path)

for result in results:
    boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])

        # Crop license plate
        plate_img = img[y1:y2, x1:x2]

        # Run OCR on the cropped plate
        ocr_result = reader.readtext(plate_img)

        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Show OCR text
        for (bbox, text, prob) in ocr_result:
            cv2.putText(img, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 153), 2)
            print(f"Detected Plate: {text} (Confidence: {prob:.2f})")

# Show final image
cv2.imshow("License Plate Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
