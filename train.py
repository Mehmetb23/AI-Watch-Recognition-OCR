from ultralytics import YOLO

# YOLO'nun hızlı ve hafif olan 'nano' modelini indirip başlatıyoruz
model = YOLO("yolo11n.pt")

# Eğitimi başlatıyoruz
print("Eski veriler silindi. 200 Turluk (Epoch) CPU eğitimi başlıyor...")
results = model.train(
    data="dataset/data.yaml",
    epochs=200,                # Senin istediğin gibi 200 tur
    imgsz=640,
    device="cpu"               # Hatayı çözmek için tekrar cpu'ya döndük
)