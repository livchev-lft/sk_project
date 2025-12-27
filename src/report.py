"""
Визуализация результатов классификации аудиозаписей.
"""
import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Для работы без GUI
from pathlib import Path
import sys

# Добавляем путь к модулям
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import ensure_output_dir


def create_report(csv_path: str = "outputs/predictions.csv", 
                  output_path: str = "outputs/report.png"):
    """
    Создает визуализацию распределения классов.
    
    Args:
        csv_path: Путь к CSV с результатами
        output_path: Путь для сохранения графика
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
        print("Нет данных для визуализации!")
        return
    
    # Создаем фигуру
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # График 1: Распределение классов (количество)
    class_counts = df["class_label"].value_counts()
    axes[0].bar(range(len(class_counts)), class_counts.values, color='steelblue')
    axes[0].set_xticks(range(len(class_counts)))
    axes[0].set_xticklabels(class_counts.index, rotation=45, ha='right')
    axes[0].set_ylabel("Количество записей", fontsize=12)
    axes[0].set_title("Распределение классов по количеству записей", fontsize=14, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Добавляем значения на столбцы
    for i, v in enumerate(class_counts.values):
        axes[0].text(i, v + 0.1, str(v), ha='center', va='bottom')
    
    # График 2: Средняя вероятность по классам
    class_probs = df.groupby("class_label")["probability"].mean().sort_values(ascending=False)
    axes[1].bar(range(len(class_probs)), class_probs.values, color='coral')
    axes[1].set_xticks(range(len(class_probs)))
    axes[1].set_xticklabels(class_probs.index, rotation=45, ha='right')
    axes[1].set_ylabel("Средняя вероятность", fontsize=12)
    axes[1].set_title("Средняя вероятность предсказания по классам", fontsize=14, fontweight='bold')
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis='y', alpha=0.3)
    
    # Добавляем значения на столбцы
    for i, v in enumerate(class_probs.values):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Сохраняем график
    ensure_output_dir(os.path.dirname(output_path))
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Отчет сохранен в {output_path}")
    
    plt.close()


if __name__ == "__main__":
    create_report()

