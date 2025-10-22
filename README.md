# LLM from Scratch — Реализация GPT-подобных моделей на PyTorch
Этот проект — учебная реализация **Large Language Models (LLM)** с нуля.  
Он показывает, как устроены архитектурные блоки трансформеров вроде GPT,  
используя только базовые операции PyTorch (`nn.Linear`, `nn.LayerNorm`, `nn.Dropout` и т.д.).

---

## 🏗️ Структура проекта
llm_from_scratch/  
│  
├── components/ # Базовые блоки архитектуры  
│ ├── decoder.py  
│ ├── feedForward.py  
│ ├── headAttention.py  
│ ├── multiHeadAttention.py  
│ ├── positionalEmbeddings.py  
│ └── tokenEmbeddings.py  
│  
├── models/ # Полные реализации моделей  
│ └── gpt1.py  
│  
├── utils/ # Вспомогательные функции  
│ ├── bpe.py # Реализация Byte-Pair Encoding  
│ └── getData.py # Dataset класс  

---

## 🧩 Ключевые компоненты
| Компонент | Назначение |
|------------|------------|
| `tokenEmbeddings.py` | Преобразует токены в векторы |
| `positionalEmbeddings.py` | Добавляет позиционную информацию |
| `headAttention.py` | Реализация одного attention head |
| `multiHeadAttention.py` | Механизм многоголового внимания |
| `feedForward.py` | Полносвязный блок трансформера |
| `decoder.py` | Блок декодера |
| `gpt1.py` | Архитектура GPT-1 целиком |
| `bpe.py` | Реализация Byte-Pair Encoding токенизатора |
| `getData.py` | Загрузка и подготовка данных для обучения |

---

## 🔜 Планы развития
- Реализация GPT-2
- Реализация LLama
- Реализация Mistral
- Реализация Mixtral
- Реализация Gemma

---

## ⚙️ Технологический стек
- Python 3.10+
- PyTorch
- dill
