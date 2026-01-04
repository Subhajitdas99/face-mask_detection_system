import cv2

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera index 0 not working")
else:
    print("✅ Camera index 0 working")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Frame not received")
        break

    cv2.imshow("Camera Test", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

