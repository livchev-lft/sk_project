"""
Инференс модели AST для классификации аудиозаписей.
"""
import os
import pandas as pd
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
from pathlib import Path
import sys

# Добавляем путь к модулям
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_audio, preprocess_audio, get_audio_files, ensure_output_dir


def load_model():
    """
    Загружает предобученную модель AST и feature extractor.
    
    Returns:
        model: Модель для классификации
        feature_extractor: Экстрактор признаков
    """
    model_name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    
    print(f"Загрузка модели {model_name}...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model = AutoModelForAudioClassification.from_pretrained(model_name)
    model.eval()
    
    print("Модель загружена успешно!")
    return model, feature_extractor


def predict_audio(model, feature_extractor, audio_path: str, device: str = "cpu"):
    """
    Выполняет предсказание для одного аудиофайла.
    
    Args:
        model: Модель для классификации
        feature_extractor: Экстрактор признаков
        audio_path: Путь к аудиофайлу
        device: Устройство для вычислений (cpu/cuda)
    
    Returns:
        class_label: Название класса
        probability: Вероятность предсказания
    """
    # Загружаем и предобрабатываем аудио
    waveform = load_audio(audio_path)
    waveform = preprocess_audio(waveform)
    
    # Извлекаем признаки
    inputs = feature_extractor(
        waveform.squeeze().numpy(),
        sampling_rate=16000,
        return_tensors="pt"
    )
    
    # Переносим на устройство
    inputs = {k: v.to(device) for k, v in inputs.items()}
    model = model.to(device)
    
    # Предсказание
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
    
    # Получаем топ-1 класс
    predicted_class_id = torch.argmax(probabilities, dim=-1).item()
    probability = probabilities[0][predicted_class_id].item()
    
    # Получаем название класса
    class_label = model.config.id2label[predicted_class_id]
    
    return class_label, probability


def process_directory(data_dir: str = "data", output_dir: str = "outputs"):
    """
    Обрабатывает все аудиофайлы в директории и сохраняет результаты.
    
    Args:
        data_dir: Директория с аудиофайлами
        output_dir: Директория для сохранения результатов
    """
    ensure_output_dir(output_dir)
    
    # Загружаем модель
    model, feature_extractor = load_model()
    
    # Получаем список аудиофайлов
    audio_files = get_audio_files(data_dir)
    
    if not audio_files:
        print(f"В директории {data_dir} не найдено .wav файлов!")
        return
    
    print(f"Найдено {len(audio_files)} аудиофайлов для обработки...")
    
    # Обрабатываем каждый файл
    results = []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Используется устройство: {device}")
    
    for i, audio_path in enumerate(audio_files, 1):
        filename = Path(audio_path).name
        print(f"[{i}/{len(audio_files)}] Обработка: {filename}")
        
        try:
            class_label, probability = predict_audio(
                model, feature_extractor, audio_path, device
            )
            results.append({
                "filename": filename,
                "class_label": class_label,
                "probability": probability
            })
            print(f"  -> {class_label} ({probability:.4f})")
        except Exception as e:
            print(f"  -> Ошибка: {e}")
            results.append({
                "filename": filename,
                "class_label": "ERROR",
                "probability": 0.0
            })
    
    # Сохраняем результаты в CSV
    df = pd.DataFrame(results)
    output_path = os.path.join(output_dir, "predictions.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")
    print(f"\nРезультаты сохранены в {output_path}")
    
    return df


if __name__ == "__main__":
    # Запуск инференса
    process_directory()

