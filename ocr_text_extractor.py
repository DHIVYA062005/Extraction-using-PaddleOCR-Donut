from paddleocr import PaddleOCR

ocr = PaddleOCR(use_angle_cls=True, lang='en')
image_path = "E:\New folder\paddlegp\image2.png"

results = ocr.predict(image_path)

texts = results[0]['rec_texts']
scores = results[0]['rec_scores']

for text, score in zip(texts, scores):
    print(f"Text: {text}, Confidence: {score:.2f}")

print("\nFull recognized text:")
print("\n".join(texts))
