# heh
import cv2
import numpy as np
import os
import glob
from ultralytics import YOLO



def get_cropped_mask(image_path): # кропает по bounding rect
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # Возвращаем оригинальный, неискаженный кусок с силуэтом
    return thresh[y:y + h, x:x + w]



def save_result1(image, filename="result.jpg", output_dir="results"): # сохраняет в папку
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    full_path = os.path.join(output_dir, filename)
    cv2.imwrite(full_path, image)


# Эта функция нужна ТОЛЬКО для подготовки картинки для YOLO
def resize(img, target_size=512):
    h, w = img.shape[:2]

    # Вычисляем коэффициент масштабирования по большей стороне
    scale = target_size / max(h, w)

    # Новые пропорциональные размеры
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target_size, target_size, 3) if len(img.shape) == 3 else (target_size, target_size), dtype=np.uint8)

    x_offset = (target_size - new_w) // 2
    y_offset = target_size - new_h

    if len(img.shape) == 3:
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    else:
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def process_ship_image(image, yolo_model):
    # Передаем classes=[8], чтобы YOLO искала только корабли (или лодки)
    results = yolo_model(image, classes=[8])

    result_image = image.copy()
    binary_mask = np.zeros(image.shape[:2], dtype=np.uint8)

    if results[0].masks is not None:
        for contour_points in results[0].masks.xy:
            contour = np.array(contour_points, dtype=np.int32)
            cv2.fillPoly(binary_mask, [contour], 255)
            cv2.polylines(result_image, [contour], isClosed=True, color=(0, 255, 0), thickness=2)

    return result_image, binary_mask



# -------------------------------------------- часть 2 со сравнением

def get_normalized_mask(image_path, target_size=(512, 128)):
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return cv2.resize(thresh, target_size, interpolation=cv2.INTER_NEAREST) # Прямое растягивание до нужных ширины и высоты

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    cropped = thresh[y:y + h, x:x + w] # растяжение
    normalized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_NEAREST)

    return normalized


def get_height_profile(mask):  # фактически строит график верха и низа маски

    H, W = mask.shape

    has_white = np.any(mask > 0, axis=0)
    top_indices = np.argmax(mask > 0, axis=0)  # возвращает индекс первого белого пикселя сверху
    bottom_indices = H - 1 - np.argmax(mask[::-1] > 0, axis=0)

    heights_top = np.where(has_white, H - top_indices,0)  # считается высота снизу вверх, чем ближе к верху картинки, тем больше высота
    heights_bottom = np.where(has_white, H - bottom_indices, 0)

    return np.stack((heights_top, heights_bottom), axis=-1) / H


def calculate_hybrid_score(mask1, mask2, num_sections=8, w_iou=0.5, w_profile=0.5): # оценка сравнения графиков из get_height_profile по кусочкам

    H, W = mask1.shape
    section_width = W // num_sections

    prof1 = get_height_profile(mask1)
    prof2 = get_height_profile(mask2)

    section_scores = []

    for i in range(num_sections):
        start_x = i * section_width
        end_x = (i + 1) * section_width if i < num_sections - 1 else W

        sec1 = mask1[:, start_x:end_x]
        sec2 = mask2[:, start_x:end_x]

        intersection = np.logical_and(sec1, sec2).sum()
        union = np.logical_or(sec1, sec2).sum()

        if union == 0:
            iou_score = 1.0  # Обе секции пустые
        else:
            iou_score = intersection / union

        p1_sec = prof1[start_x:end_x]
        p2_sec = prof2[start_x:end_x]

        mae = np.mean(np.abs(p1_sec - p2_sec)) # Считаем среднюю абсолютную ошибку между графиками линий
        profile_score = 1.0 - mae  # Переводим ошибку в метрику схожести (чем меньше ошибка, тем ближе к 1)

        hybrid_section_score = (w_iou * iou_score) + (w_profile * profile_score)
        section_scores.append(hybrid_section_score)

    return np.mean(section_scores)


def find_best_match(target_image_path, db_folder='dataset', num_sections=8, top_n=3): # ищет совпадния

    target_raw = get_cropped_mask(target_image_path)
    results = []

    db_images = glob.glob(os.path.join(db_folder, '*.*'))
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp')

    for db_img_path in db_images:
        if not db_img_path.lower().endswith(valid_extensions):
            continue

        db_mask = get_cropped_mask(db_img_path)
        if db_mask is None:
            continue

        h_ref, w_ref = db_mask.shape # размеры эталона

        # Деформируем текущую маску под размеры эталона
        target_ready = cv2.resize(target_raw, (w_ref, h_ref), interpolation=cv2.INTER_NEAREST)
        target_ready_flipped = cv2.flip(target_ready, 1)

        score_straight = calculate_hybrid_score(target_ready, db_mask, num_sections)
        score_flipped = calculate_hybrid_score(target_ready_flipped, db_mask, num_sections)

        current_best = max(score_straight, score_flipped)
        flip_flag = current_best == score_flipped

        results.append((current_best, os.path.basename(db_img_path), flip_flag))

    results.sort(key=lambda x: x[0], reverse=True)

    return results[:top_n]





def draw_mask_difference(target_mask, reference_mask, flip_flag): # отрисовка результата

    if flip_flag:
        target_mask = cv2.flip(target_mask, 1)

    # Превращаем в булевы матрицы
    t_bin = target_mask > 127
    r_bin = reference_mask > 127

    # Создаем цветной холст и закрашиваем
    diff_visual = np.zeros((target_mask.shape[0], target_mask.shape[1], 3), dtype=np.uint8)
    diff_visual[t_bin & r_bin] = [255, 255, 255]  # совпадение (Белый)
    diff_visual[t_bin & ~r_bin] = [0, 255, 0]  # лишнее в цели (Зеленый)
    diff_visual[~t_bin & r_bin] = [0, 0, 255]  # недостающее в цели (Красный)

    return diff_visual




if __name__ == "__main__":

    yolo_model = YOLO('yolo26x-seg.pt')
    IMAGE_PATH = "tests/12322 0.png"  # МЕНЯТЬ ЭТО ДЛЯ СМЕНЫ ИЗОБРАЖЕНИЯ

    image2 = cv2.imread(IMAGE_PATH)
    image = resize(image2, target_size=640)

    fuck, b_mask = process_ship_image(image, yolo_model)

    save_result1(b_mask, "bin_mask.jpg", "MAIN RESULT") # сохранение бин маски

    TARGET_IMAGE = "MAIN RESULT/bin_mask.jpg"
    DATASET_FOLDER = "dataset"

    top_matches = find_best_match(TARGET_IMAGE, DATASET_FOLDER, num_sections=15, top_n=3)

    for i, (score, filename, f_flag) in enumerate(top_matches, start=1): # основной вывод результата
        print(f"{i}. {filename} | Точность: {score * 100:.2f}% | Угол: {filename[-6:-4]}")
    print(f'Оргинальный файл: {IMAGE_PATH.split('/')[-1]}') # для тестов - комментим

    best_score, best_file, best_f_flag = top_matches[0]
    ideal_mask = get_cropped_mask(os.path.join(DATASET_FOLDER, best_file))
    raw_b_mask = get_cropped_mask(TARGET_IMAGE)

    # натягиваем маску на размеры эталона для финальной картинки
    h_ideal, w_ideal = ideal_mask.shape
    final_b_mask = cv2.resize(raw_b_mask, (w_ideal, h_ideal), interpolation=cv2.INTER_NEAREST)

    draw_result = draw_mask_difference(final_b_mask, ideal_mask, best_f_flag)
    ref_img = cv2.imread(os.path.join(DATASET_FOLDER, best_file))

    # cv2.imshow('Bin mask', b_mask)
    cv2.imshow('AI Contour', fuck)
    cv2.imshow('Reference', ideal_mask)
    cv2.imshow('Source mask', final_b_mask)
    cv2.imshow('Difference', draw_result)

    cv2.waitKey(0)
    cv2.destroyAllWindows()
