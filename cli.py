import argparse
import cv2
from src.inference import PlateDetector, annotate


def run_image(weights: str, image_path: str, output_path: str, conf: float) -> None:
	img = cv2.imread(image_path)
	if img is None:
		raise FileNotFoundError(f"Cannot read image: {image_path}")
	det = PlateDetector(weights)
	boxes = det.detect_plates(img, conf=conf)
	labels = []
	for (x1, y1, x2, y2) in boxes:
		crop = img[y1:y2, x1:x2]
		res = det.read_plate_text(crop)
		labels.append(res[0] if res else "")
	annotated = annotate(img, boxes, labels)
	cv2.imwrite(output_path, annotated)
	print(f"Saved: {output_path}")


def main():
	parser = argparse.ArgumentParser(description="License Plate Reader CLI")
	sub = parser.add_subparsers(dest="command", required=True)
	p_img = sub.add_parser("image", help="Process a single image")
	p_img.add_argument("--weights", default="runs/detect/train3/weights/best.pt")
	p_img.add_argument("--image", required=True)
	p_img.add_argument("--out", default="output.jpg")
	p_img.add_argument("--conf", type=float, default=0.35)
	args = parser.parse_args()
	if args.command == "image":
		run_image(args.weights, args.image, args.out, args.conf)


if __name__ == "__main__":
	main()
