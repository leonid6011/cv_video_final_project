from __future__ import annotations

from collections.abc import Iterable

import numpy as np


class KalmanCV:
    """Фильтр Калмана с постоянной скоростью для состояния [cx, cy, vx, vy].

    Параметры
    ----------
    center : Iterable[float]
        Начальный центр объекта в пикселях.
    process_var : float
        Дисперсия шума движения.
    measurement_var : float
        Дисперсия ошибки измерения координат.

    Атрибуты
    --------
    x : np.ndarray
        Состояние формы (4,); скорости измеряются в пикселях за кадр.
    P : np.ndarray
        Ковариация состояния формы (4, 4).
    """

    def __init__(self, center: Iterable[float], process_var: float, measurement_var: float) -> None:
        cx, cy = center
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=float)
        self.P = np.diag([100.0, 100.0, 400.0, 400.0])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
        self.R = np.eye(2) * measurement_var
        self.process_var = float(process_var)
        

    @property
    def center(self) -> np.ndarray:
        """Вернуть копию центра объекта формы (2,)."""
        return self.x[:2].copy()

    def predict(self, dt: float = 1.0) -> np.ndarray:
        """Спрогнозировать состояние через dt кадров и вернуть центр (2,).

        Обновите x и P. Матрицы перехода F и шума Q зависят от dt.
        """
        # Матрица перехода состояния
        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        # Степени временного интервала
        dt2 = dt ** 2
        dt3 = dt ** 3
        dt4 = dt ** 4

        # Ковариация шума движения
        Q = self.process_var * np.array([
            [dt4 / 4, 0.0, dt3 / 2, 0.0],
            [0.0, dt4 / 4, 0.0, dt3 / 2],
            [dt3 / 2, 0.0, dt2, 0.0],
            [0.0, dt3 / 2, 0.0, dt2],
        ])

        # Прогноз состояния
        self.x = F @ self.x

        # Прогноз ковариации
        self.P = F @ self.P @ F.T + Q

        return self.center

    def update(self, measurement: Iterable[float]) -> np.ndarray:
        """Уточнить состояние по измеренному центру и вернуть центр (2,).

        measurement содержит две координаты в пикселях. Обновите x и P;
        для ковариации используйте форму Джозефа из материала курса.
        """
        z = np.asarray(
            tuple(measurement), dtype=float
        )

        # Невязка измерения
        innovation = z - self.H @ self.x

        # Ковариация невязки
        S = self.H @ self.P @ self.H.T + self.R

        # Коэффициент усиления Калмана
        PHt = self.P @ self.H.T
        K = np.linalg.solve(S.T, PHt.T).T

        # Коррекция состояния
        self.x = self.x + K @ innovation

        # Обновление ковариации в форме Джозефа
        I = np.eye(4)
        A = I - K @ self.H

        self.P = (
            A @ self.P @ A.T
            + K @ self.R @ K.T
        )

        return self.center

