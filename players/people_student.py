"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from deep_sort_realtime.deepsort_tracker import DeepSort
from players.people_metrics import iou

def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    queries = np.asarray(queries, dtype=float)
    gallery = np.asarray(gallery, dtype=float)

    if (
        queries.ndim != 2
        or gallery.ndim != 2
        or queries.shape[1] != gallery.shape[1]
    ):
        raise ValueError("Неверная размерность признаков")

    if not np.isfinite(queries).all() or not np.isfinite(gallery).all():
        raise ValueError("Некорректные значения признаков")

    q_norm = np.linalg.norm(queries, axis=1, keepdims=True)
    g_norm = np.linalg.norm(gallery, axis=1, keepdims=True)

    if np.any(q_norm == 0) or np.any(g_norm == 0):
        raise ValueError("Обнаружен нулевой вектор")

    q = queries / q_norm
    g = gallery / g_norm

    distances = 1 - np.einsum("qd,gd->qg", q, g)

    return np.clip(distances, 0, 2)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """
    distances = cosine_distances(queries, gallery)
    gallery_ids = np.asarray(gallery_ids, dtype=int)

    result = np.full(len(queries), -1, dtype=int)

    if len(gallery) == 0:
        return result

    closest = distances.argmin(axis=1)
    best_distances = distances[np.arange(len(queries)), closest]

    accepted = best_distances <= threshold

    result[accepted] = gallery_ids[closest[accepted]]

    return result


def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Формат каждого трека с примером приведён в docs/API.md.

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """
    frames = data["frames"]
    rows = []

    if len(frames) == 0:
        return rows

    stride = frames[1] - frames[0] if len(frames) > 1 else 2
    max_age = math.ceil(max_age_s * fps / stride)

    tracker = DeepSort(
        max_age=max_age,
        n_init=3,
        max_cosine_distance=cosine_threshold,
        max_iou_distance=0.7,
        nn_budget=50,
        embedder=None
    )

    for frame in frames:
        indices = np.flatnonzero(data["det_frame"] == frame)

        detections = []

        for i in indices:
            x1, y1, x2, y2 = data["bbox"][i]

            detections.append((
                [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                float(data["confidence"][i]),
                "person"
            ))

        tracks = tracker.update_tracks(
            detections,
            embeds=data["embeddings"][indices],
            others=indices.tolist()
        )

        result = []

        for track in tracks:
            observed = track.time_since_update == 0

            bbox = track.to_ltrb(orig=observed)

            if (
                not np.isfinite(bbox).all()
                or bbox[2] <= bbox[0]
                or bbox[3] <= bbox[1]
            ):
                bbox = None
            else:
                bbox = bbox.tolist()

            detection_index = (
                int(track.get_det_supplementary())
                if observed else None
            )

            result.append({
                "track_id": track.track_id,
                "bbox": bbox,
                "confirmed": bool(track.is_confirmed()),
                "observed": observed,
                "missed_steps": int(track.time_since_update),
                "detection_index": detection_index
            })

        rows.append({
            "frame": int(frame),
            "time_s": float(frame / fps),
            "tracks": result
        })

    return rows


def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """
    active = {}
    next_id = 1
    rows = []

    for step, frame in enumerate(data["frames"]):
        indices = np.flatnonzero(data["det_frame"] == frame)

        # Удаляем устаревшие треки
        active = {
            tid: track
            for tid, track in active.items()
            if (frame - track["last_frame"]) / fps <= max_age_s
        }

        track_ids = list(active)
        matched = set()

        # Сопоставляем треки и детекции по IoU
        if track_ids and len(indices):
            old_boxes = [active[tid]["bbox"] for tid in track_ids]
            new_boxes = data["bbox"][indices]

            overlaps = iou(old_boxes, new_boxes)

            cost = np.where(
                overlaps >= iou_threshold,
                1 - overlaps,
                1e6
            )

            rr, cc = linear_sum_assignment(cost)

            for r, c in zip(rr, cc):
                if overlaps[r, c] < iou_threshold:
                    continue

                tid = track_ids[r]
                index = int(indices[c])

                active[tid] = {
                    "bbox": data["bbox"][index].tolist(),
                    "last_frame": int(frame),
                    "last_step": step,
                    "detection_index": index
                }

                matched.add(index)

        # Создаём треки для остальных обнаружений
        for index in indices:
            index = int(index)

            if index in matched:
                continue

            active[next_id] = {
                "bbox": data["bbox"][index].tolist(),
                "last_frame": int(frame),
                "last_step": step,
                "detection_index": index
            }

            next_id += 1

        # Формируем результат текущего кадра
        result = []

        for tid, track in active.items():
            missed = step - track["last_step"]
            observed = missed == 0

            result.append({
                "track_id": str(tid),
                "bbox": track["bbox"].copy(),
                "confirmed": True,
                "observed": observed,
                "missed_steps": missed,
                "detection_index": (
                    track["detection_index"] if observed else None
                )
            })

        rows.append({
            "frame": int(frame),
            "time_s": float(frame / fps),
            "tracks": result
        })

    return rows


def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    width, height = image_size
    cols, lines = grid_size

    statistics = {}
    previous = {}

    for row in rows:
        current = {}

        for track in row["tracks"]:
            if not track["confirmed"] or not track["observed"]:
                continue

            if track["bbox"] is None:
                continue

            tid = str(track["track_id"])

            x1, y1, x2, y2 = track["bbox"]

            # Середина нижней стороны рамки
            point = np.array([(x1 + x2) / 2, y2])

            if tid not in statistics:
                statistics[tid] = {
                    "observed_frames": 0,
                    "distance_px": 0.0,
                    "max_speed_px_s": 0.0,
                    "intervals": 0,
                    "heatmap": np.zeros((lines, cols), dtype=int)
                }

            item = statistics[tid]
            item["observed_frames"] += 1

            # Путь между соседними наблюдениями
            if tid in previous:
                distance = float(np.linalg.norm(point - previous[tid]))
                speed = distance * fps

                item["distance_px"] += distance
                item["intervals"] += 1

                item["max_speed_px_s"] = max(
                    item["max_speed_px_s"], speed
                )

            # Добавляем позицию на тепловую карту
            col = int(np.clip(point[0] / width * cols, 0, cols - 1))
            line = int(np.clip(point[1] / height * lines, 0, lines - 1))

            item["heatmap"][line, col] += 1
            current[tid] = point

        # Не соединяем траектории через пропущенные наблюдения
        previous = current

    for item in statistics.values():
        item["observed_time_s"] = item["observed_frames"] / fps

        intervals = item.pop("intervals")

        item["mean_speed_px_s"] = (
            item["distance_px"] * fps / intervals
            if intervals else 0.0
        )

        item["heatmap"] = item["heatmap"].tolist()

    return statistics
