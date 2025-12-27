"""
Вспомогательные функции для обработки аудио и работы с моделью.
"""
import os
import numpy as np
import torch
import soundfile as sf
from pathlib import Path


def load_audio(file_path: str, target_sample_rate: int = 16000) -> torch.Tensor:
    """
    Загружает аудиофайл и преобразует его в тензор.
    Использует soundfile для надежной загрузки без зависимостей от torchaudio.
    
    Args:
        file_path: Путь к аудиофайлу
        target_sample_rate: Целевая частота дискретизации (Гц)
    
    Returns:
        Тензор с аудиоданными [1, samples]
    """
    # Загружаем через soundfile
    data, sample_rate = sf.read(file_path, dtype='float32')
    
    # Преобразуем в numpy array
    if isinstance(data, np.ndarray):
        # Если стерео, преобразуем в моно (берем среднее)
        if len(data.shape) > 1:
            waveform_np = np.mean(data, axis=1)
        else:
            waveform_np = data
    else:
        waveform_np = np.array(data, dtype=np.float32)
    
    # Ресемплинг, если нужно (простой линейный ресемплинг)
    if sample_rate != target_sample_rate:
        # Вычисляем коэффициент ресемплинга
        num_samples = int(len(waveform_np) * target_sample_rate / sample_rate)
        # Простой ресемплинг через индексацию (для быстрого прототипа)
        # Для более точного ресемплинга можно использовать scipy.signal.resample
        indices = np.linspace(0, len(waveform_np) - 1, num_samples)
        waveform_np = np.interp(indices, np.arange(len(waveform_np)), waveform_np)
    
    # Преобразуем в тензор [1, samples]
    waveform = torch.from_numpy(waveform_np.astype(np.float32)).unsqueeze(0)
    
    return waveform


def preprocess_audio(waveform: torch.Tensor, duration: float = 10.0, 
                     sample_rate: int = 16000) -> torch.Tensor:
    """
    Предобработка аудио для модели AST.
    Обрезает или паддит до нужной длины.
    
    Args:
        waveform: Тензор с аудио [1, samples]
        duration: Длительность в секундах
        sample_rate: Частота дискретизации
    
    Returns:
        Обработанный тензор [1, samples]
    """
    target_length = int(duration * sample_rate)
    current_length = waveform.shape[1]
    
    if current_length > target_length:
        # Обрезаем до нужной длины (берем первые N сэмплов)
        waveform = waveform[:, :target_length]
    elif current_length < target_length:
        # Паддим нулями до нужной длины
        padding = target_length - current_length
        waveform = torch.nn.functional.pad(waveform, (0, padding))
    
    return waveform


def get_audio_files(data_dir: str) -> list:
    """
    Получает список всех .wav файлов в директории.
    
    Args:
        data_dir: Путь к директории с аудиофайлами
    
    Returns:
        Список путей к .wav файлам
    """
    data_path = Path(data_dir)
    audio_files = list(data_path.glob("*.wav"))
    return [str(f) for f in audio_files]


def ensure_output_dir(output_dir: str):
    """
    Создает выходную директорию, если её нет.
    
    Args:
        output_dir: Путь к выходной директории
    """
    os.makedirs(output_dir, exist_ok=True)

