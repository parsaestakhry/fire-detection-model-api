from ultralytics import YOLO

model = YOLO("./models/best.pt")

results = model.predict(source="./test.jpg", conf=0.05, save=True)
