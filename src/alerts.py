"""
Генерация алертов на основе результатов классификации.
"""
import os
import pandas as pd
from pathlib import Path
import sys
from datetime import datetime

# Добавляем путь к модулям
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import ensure_output_dir


def generate_alerts(csv_path: str = "outputs/predictions.csv",
                   output_path: str = "outputs/alerts.txt",
                   threshold: float = 0.6):
    """
    Генерирует алерты на основе правил:
    1. Если вероятность классов "Engine", "Vehicle", "Traffic" > threshold → алерт
    2. Если классы "Bird", "Insect" отсутствуют → алерт
    
    Args:
        csv_path: Путь к CSV с результатами
        output_path: Путь для сохранения алертов
        threshold: Порог вероятности для алертов
    """
    # Проверяем наличие файла
    if not os.path.exists(csv_path):
        print(f"Файл {csv_path} не найден! Сначала запустите infer.py")
        return
    
    # Загружаем данные
    df = pd.read_csv(csv_path)
    
    # Фильтруем ошибки
    df = df[df["class_label"] != "ERROR"]
    
    if df.empty:
        print("Нет данных для анализа!")
        return
    
    alerts = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alerts.append(f"=== АЛЕРТЫ ЭКОМОНИТОРИНГА ===\n")
    alerts.append(f"Время генерации: {timestamp}\n")
    alerts.append(f"Всего записей проанализировано: {len(df)}\n")
    alerts.append("-" * 50 + "\n\n")
    
    # Правило 1: Антропогенная активность (Engine, Vehicle, Traffic)
    anthropogenic_classes = ["Engine", "Vehicle", "Traffic"]
    anthropogenic_detected = df[df["class_label"].isin(anthropogenic_classes)]
    
    if not anthropogenic_detected.empty:
        high_prob = anthropogenic_detected[anthropogenic_detected["probability"] > threshold]
        
        if not high_prob.empty:
            alerts.append("⚠️  АЛЕРТ: Обнаружена высокая антропогенная активность!\n")
            alerts.append(f"   Классы: {', '.join(anthropogenic_classes)}\n")
            alerts.append(f"   Порог вероятности: {threshold}\n")
            alerts.append(f"   Найдено записей с высокой вероятностью: {len(high_prob)}\n\n")
            
            for _, row in high_prob.iterrows():
                alerts.append(f"   - {row['filename']}: {row['class_label']} ({row['probability']:.4f})\n")
            alerts.append("\n")
    
    # Правило 2: Отсутствие биологического разнообразия (Bird, Insect)
    biological_classes = ["Bird", "Insect"]
    biological_detected = df[df["class_label"].isin(biological_classes)]
    
    if biological_detected.empty:
        alerts.append("⚠️  АЛЕРТ: Не обнаружено биологическое разнообразие!\n")
        alerts.append(f"   Ожидаемые классы: {', '.join(biological_classes)}\n")
        alerts.append(f"   В проанализированных записях не найдено птиц или насекомых.\n")
        alerts.append(f"   Это может указывать на проблемы в экосистеме.\n\n")
    else:
        alerts.append("✓  Биологическое разнообразие обнаружено:\n")
        for class_name in biological_classes:
            class_data = biological_detected[biological_detected["class_label"] == class_name]
            if not class_data.empty:
                count = len(class_data)
                avg_prob = class_data["probability"].mean()
                alerts.append(f"   - {class_name}: {count} записей (средняя вероятность: {avg_prob:.4f})\n")
        alerts.append("\n")
    
    # Статистика по всем классам
    alerts.append("-" * 50 + "\n")
    alerts.append("СТАТИСТИКА ПО КЛАССАМ:\n\n")
    class_stats = df.groupby("class_label").agg({
        "probability": ["count", "mean", "max"]
    }).round(4)
    
    for class_label in df["class_label"].unique():
        class_data = df[df["class_label"] == class_label]
        alerts.append(f"  {class_label}:\n")
        alerts.append(f"    Количество: {len(class_data)}\n")
        alerts.append(f"    Средняя вероятность: {class_data['probability'].mean():.4f}\n")
        alerts.append(f"    Максимальная вероятность: {class_data['probability'].max():.4f}\n\n")
    
    # Сохраняем алерты
    ensure_output_dir(os.path.dirname(output_path))
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(alerts)
    
    print(f"Алерты сохранены в {output_path}")
    
    # Выводим краткую информацию в консоль
    print("\n" + "=" * 50)
    print("КРАТКАЯ СВОДКА АЛЕРТОВ:")
    print("=" * 50)
    
    if not anthropogenic_detected.empty:
        high_prob_count = len(anthropogenic_detected[anthropogenic_detected["probability"] > threshold])
        if high_prob_count > 0:
            print(f"⚠️  Антропогенная активность: {high_prob_count} записей с вероятностью > {threshold}")
    
    if biological_detected.empty:
        print("⚠️  Биологическое разнообразие: НЕ ОБНАРУЖЕНО")
    else:
        print(f"✓  Биологическое разнообразие: обнаружено {len(biological_detected)} записей")
    
    print("=" * 50)


if __name__ == "__main__":
    generate_alerts()

