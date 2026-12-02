from abc import ABC, abstractmethod
import numpy as np


class AbstractAlgorithm(ABC):
    """Абстрактный базовый класс для алгоритмов обработки изображений."""

    def __init__(self, name: str, **params) -> None:
        """
        :param name: имя алгоритма
        :param params: параметры алгоритма
        """
        self._name = name
        self._params: dict = {}
        if params:
            self.set_params(**params)

    @property
    def name(self) -> str:
        """Имя алгоритма."""
        return self._name

    @property
    def params(self) -> dict:
        """Копия текущих параметров (только для чтения)."""
        return dict(self._params)

    def set_params(self, **params) -> "AbstractAlgorithm":
        """
        Установка/обновление параметров алгоритма.

        По умолчанию принимает любые именованные аргументы.
        Наследники могут переопределить для валидации.
        """
        self._params.update(params)
        return self

    def get_param(self, key: str, default):
        return self._params.get(key, default)

    @abstractmethod
    def apply(self, image: np.ndarray) -> np.ndarray:
        """
        Применить алгоритм к изображению.

        :param image: входное изображение (numpy.ndarray)
        :return: обработанное изображение (numpy.ndarray)
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self._name!r}, params={self._params})"