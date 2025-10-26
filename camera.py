import cv2
import sys
import time

# Путь к вашему каскаду
cascade_path = '/drone/dronedetector.xml'
drone_cascade = cv2.CascadeClassifier(cascade_path)

if drone_cascade.empty():
    print("Ошибка: Не удалось загрузить каскадный классификатор!")
    sys.exit()

# Для веб-камеры
cap = cv2.VideoCapture(1)  # 1 - индекс камеры

# Проверка подключения камеры
if not cap.isOpened():
    print("Ошибка: Не удалось подключиться к камере! Попробуйте индекс 0.")
    sys.exit()

# Устанавливаем очень низкое разрешение для максимальной скорости
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

# Создаем окно
window_name = 'Drone Detection - Press Q to quit'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
cv2.resizeWindow(window_name, 640, 360)

print("Запуск детекции... Нажмите 'Q' для выхода")

# Переменные для вычисления FPS
prev_time = time.time()
frame_count = 0
fps = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Ошибка: Не удалось получить кадр с камеры!")
        break

    # Конвертация в grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Детекция дронов с параметрами для максимальной скорости
    drones = drone_cascade.detectMultiScale(
        gray,
        scaleFactor=1.05,  # Большой шаг для скорости
        minNeighbors=40,  # Высокое значение для уменьшения ложных срабатываний
        minSize=(30, 30),  # Меньший размер для низкого разрешения
        maxSize=(150, 150),  # Ограничение для исключения больших прямоугольников
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    # Отрисовка результатов
    drone_count = 0
    for (x, y, w, h) in drones:
        drone_count += 1
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 1)  # Тонкий прямоугольник для скорости

    # Вычисление FPS
    frame_count += 1
    current_time = time.time()
    if current_time - prev_time >= 1.0:
        fps = frame_count / (current_time - prev_time)
        frame_count = 0
        prev_time = current_time

    # Отображение FPS
    cv2.putText(frame, f'FPS: {fps:.2f}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Показываем результат
    cv2.imshow(window_name, frame)

    # Выход по нажатию Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Завершение работы...")
        break

# Освобождаем ресурсы
cap.release()
cv2.destroyAllWindows()
print(f"Программа завершена. Средний FPS: {fps:.2f}")