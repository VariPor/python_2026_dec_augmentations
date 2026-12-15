from abc import ABC, abstractmethod
import numpy as np


class DataElement:
    def __init__(self, image: np.ndarray, markup: list[dict], is_ir: bool):
        """ markup - разметка в формате словаря:
            * номер кадра - image_n
            * ID трека - track_id
            * класс - class_id
            * верхний левый угол x - x
            * верхний левый угол y - y
            * ширина - width
            * высота - height
            * признак occluded - is_occlured
            * признак truncated - is_truncated 
        """
        self.image = image
        self.markup = markup
        self.is_ir = is_ir


class AbstractAlgorithm(ABC):
    """Абстрактный базовый класс для алгоритмов обработки изображений."""

    def __init__(self, name: str, seed: int, **params) -> None:
        """
        :param name: имя алгоритма
        :param params: параметры алгоритма
        """
        self._name = name
        self._seed = seed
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
    def apply(self, ir: DataElement, rgb: DataElement) -> tuple[DataElement]:
        """
        Применить алгоритм к паре изображений.

        :param ir: входное ИК изображение (DataElement)
        :param rgb: входное RGB изображение (DataElement)
        :return: обработанные изображения (DataElement, DataElement)
        """
        raise NotImplementedError

    @abstractmethod
    def describe(self) -> str:
        """
        Описание алгоритма.

        :return: описание (str)
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self._name!r}, params={self._params})"
