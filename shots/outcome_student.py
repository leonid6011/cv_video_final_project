"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

import numpy as np
from torch import nn
from .kalman import KalmanCV
import torch


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)

class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind="gru"):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): «last», «mean» или «gru». Для «last» можно
                использовать готовый FrameBaseline.
        """
        super().__init__()

        if kind not in ("last", "mean", "gru"):
            raise ValueError("Неизвестный тип модели")

        self.kind = kind

        if kind in ("last", "mean"):
            self.baseline = FrameBaseline()
        else:
            self.projection = nn.Sequential(
                nn.Linear(70, 32),
                nn.ReLU()
            )

            self.gru = nn.GRU(
                input_size=32,
                hidden_size=32,
                batch_first=True
            )

            self.head = nn.Linear(32, 1)

    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """
        if self.kind == "last":
            return self.baseline(features)

        if self.kind == "mean":
            pooled = features.mean(dim=1)
            return self.baseline.net(pooled).squeeze(-1)

        projected = self.projection(features)
        _, hidden = self.gru(projected)

        return self.head(hidden[-1]).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    X = []
    y = []

    for end in range(length - 1, len(features), 2):
        end_time = time_s[end]

        for attempt in attempts:
            outcome = attempt["outcome"]

            if outcome not in ("made", "missed"):
                continue

            reference = attempt["reference_time_s"]

            if reference + 0.8 <= end_time <= reference + 1.8:
                window = features[end - length + 1:end + 1]

                X.append(window)
                y.append(float(outcome == "made"))

                break

    if not X:
        return (
            np.empty((0, length, features.shape[1]), dtype=np.float32),
            np.empty(0, dtype=np.float32)
        )

    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32)

def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs — число эпох, lr — шаг обучения, seed.

    Возвращает:
        dict: curve — список {epoch, train_loss, validation_brier};
            best_epoch — номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    torch.manual_seed(config["seed"])

    model = model.cpu()

    tx = torch.as_tensor(train_data[0], dtype=torch.float32)
    ty = torch.as_tensor(train_data[1], dtype=torch.float32)

    vx = torch.as_tensor(validation_data[0], dtype=torch.float32)
    vy = torch.as_tensor(validation_data[1], dtype=torch.float32)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"]
    )

    criterion = nn.BCEWithLogitsLoss()

    batch_size = 64
    patience = 20

    curve = []
    best_brier = float("inf")
    best_epoch = 0
    best_weights = None

    generator = torch.Generator()
    generator.manual_seed(config["seed"])

    for epoch in range(1, config["epochs"] + 1):
        model.train()

        permutation = torch.randperm(len(tx), generator=generator)

        total_loss = 0.0

        for start in range(0, len(tx), batch_size):
            indices = permutation[start:start + batch_size]

            optimizer.zero_grad()

            logits = model(tx[indices])
            loss = criterion(logits, ty[indices])

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(indices)

        train_loss = total_loss / len(tx)

        model.eval()

        with torch.no_grad():
            probabilities = torch.sigmoid(model(vx))
            brier = ((probabilities - vy) ** 2).mean().item()

        curve.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_brier": brier
        })

        if brier < best_brier:
            best_brier = brier
            best_epoch = epoch

            best_weights = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }

        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_weights)
    model.eval()

    return {
        "curve": curve,
        "best_epoch": best_epoch
    }


def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект —
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты — в пикселях, скорости — в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    rows = []
    kalman = None
    last_time = None
    last_seen = None

    rim_width = rim[2] - rim[0]
    measurement_noise = max(4.0, 0.1 * rim_width)
    acceleration_noise = 50.0 * rim_width
    max_gap = 0.5
    gate = 25.0

    for frame, time_s, objects in detections:
        observed = False
        new_track = False
        candidates = []

        for obj in objects:
            if obj["class_name"] != "ball":
                continue

            confidence = float(obj["confidence"])

            if confidence < 0.2:
                continue

            box = np.asarray(obj["box"], dtype=float)
            center = (box[:2] + box[2:]) / 2
            candidates.append((center, confidence))

        if kalman is not None and time_s - last_seen > max_gap:
            kalman = None

        if kalman is not None:
            kalman.predict(dt=time_s - last_time)

        if kalman is None and candidates:
            center, _ = max(candidates, key=lambda item: item[1])

            kalman = KalmanCV(
                center=center,
                process_var=acceleration_noise ** 2,
                measurement_var=measurement_noise ** 2
            )

            kalman.P = np.diag([
                measurement_noise ** 2,
                measurement_noise ** 2,
                (10 * rim_width) ** 2,
                (10 * rim_width) ** 2
            ])

            observed = True
            new_track = True

        elif kalman is not None and candidates:
            S = kalman.H @ kalman.P @ kalman.H.T + kalman.R

            best_center = None
            best_score = float("inf")

            for center, confidence in candidates:
                innovation = center - kalman.H @ kalman.x
                distance = innovation @ np.linalg.solve(S, innovation)

                if distance > gate:
                    continue

                score = distance - 2 * np.log(confidence)

                if score < best_score:
                    best_score = score
                    best_center = center

            if best_center is not None:
                kalman.update(best_center)
                observed = True

        if observed:
            last_seen = time_s

        if kalman is None:
            x = y = vx = vy = None
            forecast_x = forecast_y = None
        else:
            x, y, vx, vy = map(float, kalman.x)
            forecast_x = x + vx * 0.2
            forecast_y = y + vy * 0.2

        rows.append({
            "frame": int(frame),
            "time_s": float(time_s),
            "observed": observed,
            "x": x,
            "y": y,
            "vx": vx,
            "vy": vy,
            "forecast_x_02": forecast_x,
            "forecast_y_02": forecast_y,
            "new_track": new_track
        })

        last_time = time_s

    return rows

def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения описаны в docs/API.md.
    """
    rim_width = rim[2] - rim[0]
    rim_center = (rim[0] + rim[2]) / 2
    approach_line = rim[1] - 0.5 * rim_width

    candidates = []
    previous = None

    for row in tracks:
        if not row["observed"] or row["x"] is None:
            continue

        if row.get("new_track", False):
            previous = None

        if previous is not None:
            crossing = previous["y"] < approach_line <= row["y"]
            near_rim = abs(row["x"] - rim_center) <= 1.5 * rim_width
            gap_ok = row["time_s"] - previous["time_s"] <= 0.5

            cooldown_ok = (
                not candidates
                or row["time_s"] - candidates[-1] >= 1.2
            )

            if crossing and near_rim and gap_ok and cooldown_ok:
                candidates.append(float(row["time_s"]))

        previous = row

    return candidates
