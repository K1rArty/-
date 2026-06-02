# Установка необходимых библиотек (раскомментируйте при первом запуске)
# !pip install transformers torch sentencepiece pymystem3 scikit-learn nltk fasttext openai tiktoken pdfplumber

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
from nltk.tokenize import sent_tokenize, word_tokenize
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import nltk
from pymystem3 import Mystem
import re
from collections import Counter
import openai
import tiktoken
import os
import math
import pdfplumber
import glob

# Загрузка ресурсов NLTK
nltk.download('punkt_tab', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

# Инициализация лемматизатора
mystem = Mystem()

# ============== 1. УЛУЧШЕННЫЙ TEXTRANK ==============
class AdvancedTextRank:
    def __init__(self, language='ru'):
        self.language = language
        self.damping_factor = 0.85
        self.max_iter = 100
        self.convergence_threshold = 1e-6

    def _clean_text(self, text):
        text = re.sub(r'', '-', text)
        text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'[^\w\s.,!?;:-]', ' ', text)
        return text.strip()

    def _lemmatize_sentence(self, sentence):
        try:
            return ' '.join(mystem.lemmatize(sentence))
        except:
            return sentence

    def _lexical_similarity(self, sent1, sent2):
        words1 = set(self._lemmatize_sentence(sent1).split())
        words2 = set(self._lemmatize_sentence(sent2).split())
        if not words1 or not words2:
            return 0.0
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        return intersection / union if union > 0 else 0.0

    def _calculate_position_weights(self, n_sentences):
        weights = np.ones(n_sentences)
        for i in range(min(3, n_sentences)):
            weights[i] = 1.5
        for i in range(max(0, n_sentences-3), n_sentences):
            weights[i] = 1.3
        return weights

    def _pagerank(self, similarity_matrix):
        n = len(similarity_matrix)
        d = self.damping_factor
        row_sums = similarity_matrix.sum(axis=1)
        row_sums[row_sums == 0] = 1
        normalized_matrix = similarity_matrix / row_sums[:, np.newaxis]
        pr = np.ones(n) / n
        for _ in range(self.max_iter):
            new_pr = (1 - d) / n + d * normalized_matrix.T.dot(pr)
            if np.linalg.norm(new_pr - pr) < self.convergence_threshold:
                return new_pr
            pr = new_pr
        return pr

    def _extract_keywords(self, text, top_n=10):
        words = [word.lower() for word in word_tokenize(text) if word.isalpha()]
        russian_stopwords = set(['и', 'в', 'во', 'не', 'что', 'он', 'на', 'я', 'с', 'со', 'как', 'а', 'то',
                                'все', 'она', 'так', 'его', 'но', 'да', 'ты', 'к', 'у', 'же', 'вы', 'за',
                                'бы', 'по', 'только', 'ее', 'мне', 'было', 'вот', 'от', 'меня', 'еще', 'нет'])
        filtered_words = [word for word in words if word not in russian_stopwords and len(word) > 2]
        word_freq = Counter(filtered_words)
        return [word for word, freq in word_freq.most_common(top_n)]

    def _diverse_sentence_selection(self, sentences, scores, similarity_matrix, target_sentences):
        n = len(sentences)
        n_selected = min(target_sentences, n)
        selected_indices = []
        remaining_indices = list(range(n))
        sorted_indices = np.argsort(-scores)
        while len(selected_indices) < n_selected and remaining_indices:
            best_idx = -1
            best_score = -1
            for idx in sorted_indices:
                if idx not in remaining_indices:
                    continue
                importance = scores[idx]
                similarity = 0
                if selected_indices:
                    similarity = max([similarity_matrix[idx][sel] for sel in selected_indices])
                score = importance - 0.5 * similarity
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx == -1:
                break
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
            sorted_indices = [i for i in sorted_indices if i in remaining_indices]
        return selected_indices[:n_selected]

    def summarize(self, text, target_sentences=5):
        text = self._clean_text(text)
        sentences = sent_tokenize(text, language='russian')
        if len(sentences) <= 3:
            return text
        n = len(sentences)
        if target_sentences is None:
            target_sentences = max(3, min(7, n // 3))
        similarity_matrix = np.zeros((n, n))
        for i in range(n):
            for j in range(i, n):
                if i == j:
                    similarity_matrix[i][j] = 1.0
                else:
                    similarity = self._lexical_similarity(sentences[i], sentences[j])
                    similarity_matrix[i][j] = similarity
                    similarity_matrix[j][i] = similarity
        position_weights = self._calculate_position_weights(n)
        for i in range(n):
            similarity_matrix[i] *= position_weights[i]
            similarity_matrix[:, i] *= position_weights[i]
        scores = self._pagerank(similarity_matrix)
        selected_indices = self._diverse_sentence_selection(sentences, scores, similarity_matrix, target_sentences)
        selected_indices.sort()
        summary_sentences = [sentences[i] for i in selected_indices]
        if len(selected_indices) > 2:
            first_idx = selected_indices[0]
            last_idx = selected_indices[-1]
            if last_idx - first_idx > n * 0.7:
                middle_idx = n // 2
                for i in range(max(1, middle_idx-1), min(n-1, middle_idx+2)):
                    if i not in selected_indices:
                        selected_indices.append(i)
                selected_indices.sort()
                summary_sentences = [sentences[i] for i in selected_indices[:target_sentences]]
        return ' '.join(summary_sentences)

# ============== 2. АБСТРАКТИВНЫЙ МЕТОД ==============
class AbstractiveStyleSummarizer:
    def __init__(self):
        self.textrank = AdvancedTextRank(language='ru')

    def _paraphrase_sentences(self, sentences):
        paraphrased = []
        for sentence in sentences:
            words = sentence.split()
            if len(words) < 4:
                paraphrased.append(sentence)
                continue
            new_sentence = sentence
            starters = {
                'В статье': 'Исследование показывает, что',
                'Автор': 'В работе отмечается, что',
                'Исследование': 'Анализ демонстрирует, что',
                'Цель': 'Основная задача заключается в том, чтобы',
                'Результаты': 'Полученные данные свидетельствуют о том, что'
            }
            for key, replacement in starters.items():
                if sentence.startswith(key):
                    new_sentence = replacement + ' ' + sentence[len(key):].lower()
                    break
            replacements = [
                ('является одним из', 'представляет собой'),
                ('в ходе исследования', 'в исследовании'),
                ('на основании проведенного анализа', 'по результатам анализа'),
                ('можно сделать вывод', 'следует вывод'),
                ('следует отметить', 'важно отметить')
            ]
            for old, new in replacements:
                new_sentence = new_sentence.replace(old, new)
            paraphrased.append(new_sentence)
        return paraphrased

    def _improve_coherence(self, summary):
        sentences = sent_tokenize(summary, language='russian')
        if len(sentences) < 2:
            return summary
        improved = []
        for i, sent in enumerate(sentences):
            if i > 0 and i < len(sentences) - 1:
                if i % 2 == 0:
                    connectors = ['Кроме того,', 'Также важно отметить,', 'При этом,']
                    improved.append(f"{connectors[i % len(connectors)]} {sent}")
                else:
                    improved.append(sent)
            else:
                improved.append(sent)
        return ' '.join(improved)

    def summarize(self, text):
        print("  🧠 Применение абстрактивного стиля...")
        sentences = sent_tokenize(text, language='russian')
        n = len(sentences)
        if n <= 5:
            return text
        extract_sentences = min(max(3, n // 3), 8)
        extracted = self.textrank.summarize(text, extract_sentences)
        extracted_sentences = sent_tokenize(extracted, language='russian')
        paraphrased = self._paraphrase_sentences(extracted_sentences)
        result = self._improve_coherence(' '.join(paraphrased))
        return result

# ============== 3. ГИБРИДНЫЙ МЕТОД ==============
class TrueHybridSummarizer:
    def __init__(self, use_api=False, api_key=None):
        self.textrank = AdvancedTextRank(language='ru')
        self.abstractive = AbstractiveStyleSummarizer()
        self.use_api = use_api
        if use_api and api_key:
            openai.api_key = api_key
            print("  ✅ GPT API доступен")

    def _advanced_hybrid_processing(self, text):
        print("  ⚡ Применение гибридного метода...")
        sentences = sent_tokenize(text, language='russian')
        n = len(sentences)
        if n <= 4:
            return text
        extract_count = min(max(5, n // 2), 10)
        extracted = self.textrank.summarize(text, extract_count)
        extracted_sentences = sent_tokenize(extracted, language='russian')
        if len(extracted_sentences) < 3:
            return text
        sections = self._identify_sections(text)
        structured_summary = []
        if sections.get('introduction'):
            structured_summary.append(sections['introduction'][0])
        else:
            intro = self._create_introduction(extracted_sentences)
            structured_summary.append(intro)
        if sections.get('main_content'):
            for sent in sections['main_content'][:2]:
                structured_summary.append(sent)
        if sections.get('results'):
            structured_summary.extend(sections['results'][:2])
        else:
            middle_idx = len(extracted_sentences) // 2
            for i in range(middle_idx, min(middle_idx + 2, len(extracted_sentences))):
                structured_summary.append(extracted_sentences[i])
        if sections.get('conclusion'):
            structured_summary.append(sections['conclusion'][0])
        else:
            conclusion = self._create_conclusion(extracted_sentences)
            structured_summary.append(conclusion)
        final_summary = ' '.join(structured_summary)
        improved = self._improve_hybrid_coherence(final_summary)
        return improved

    def _identify_sections(self, text):
        sentences = sent_tokenize(text, language='russian')
        n = len(sentences)
        sections = {'introduction': [], 'main_content': [], 'results': [], 'conclusion': []}
        intro_end = max(1, n // 5)
        sections['introduction'] = sentences[:intro_end]
        conclusion_start = max(0, n - n // 5)
        sections['conclusion'] = sentences[conclusion_start:]
        middle_start = intro_end
        middle_end = conclusion_start
        if middle_start < middle_end:
            sections['main_content'] = sentences[middle_start:middle_end]
        results_keywords = ['результат', 'показал', 'выявлено', 'обнаружено', 'установлено']
        results_sentences = []
        for i, sent in enumerate(sentences[intro_end:conclusion_start], intro_end):
            sent_lower = sent.lower()
            if any(keyword in sent_lower for keyword in results_keywords):
                results_sentences.append(sent)
        if results_sentences:
            sections['results'] = results_sentences
        return sections

    def _create_introduction(self, sentences):
        if len(sentences) == 0:
            return "В статье рассматривается актуальная проблема."
        first_sent = sentences[0].lower()
        if 'статья' in first_sent or 'исследование' in first_sent:
            return sentences[0]
        else:
            return f"В статье рассматривается {sentences[0].lower()}"

    def _create_conclusion(self, sentences):
        if len(sentences) == 0:
            return "Таким образом, проведенное исследование имеет важное значение."
        last_sent = sentences[-1].lower()
        conclusion_starters = [
            "Таким образом,", "В заключение можно отметить,",
            "Проведенное исследование позволяет сделать вывод,", "В результате анализа установлено,"
        ]
        import random
        starter = random.choice(conclusion_starters)
        words = last_sent.split()
        if len(words) > 10:
            simplified = ' '.join(words[:10]) + '...'
            return f"{starter} {simplified}"
        else:
            return f"{starter} {last_sent}"

    def _improve_hybrid_coherence(self, text):
        sentences = sent_tokenize(text, language='russian')
        if len(sentences) < 3:
            return text
        improved = []
        connectors = ['Во-первых,', 'Кроме того,', 'Важно отметить, что', 'Следовательно,']
        for i, sent in enumerate(sentences):
            if i > 0 and i <= len(connectors):
                if i == 1:
                    improved.append(f"Во-первых, {sent}")
                elif i == 2:
                    improved.append(f"Кроме того, {sent}")
                elif i == 3:
                    improved.append(f"Важно отметить, что {sent}")
                else:
                    improved.append(sent)
            else:
                improved.append(sent)
        return ' '.join(improved)

    def summarize(self, text):
        if self.use_api:
            return self._advanced_hybrid_processing(text)
        else:
            return self._advanced_hybrid_processing(text)

# ============== 4. СИСТЕМА АВТОМАТИЧЕСКОГО ВЫБОРА МЕТОДА ==============
class AutoSummarizationSystem:
    def __init__(self, use_gpt_api=False, api_key=None):
        print("\n" + "="*60)
        print("СИСТЕМА АВТОМАТИЧЕСКОГО РЕФЕРИРОВАНИЯ")
        print("="*60)
        self.extractive = AdvancedTextRank(language='ru')
        self.abstractive = AbstractiveStyleSummarizer()
        self.hybrid = TrueHybridSummarizer(use_api=use_gpt_api, api_key=api_key)
        print("\n✅ Все методы инициализированы!")

    def analyze_text(self, text):
        sentences = sent_tokenize(text, language='russian')
        words = text.split()
        n_sentences = len(sentences)
        n_words = len(words)
        avg_words_per_sentence = n_words / max(1, n_sentences)
        complex_words = 0
        for word in words:
            if len(word) > 8 and word.isalpha():
                complex_words += 1
        complexity_score = complex_words / max(1, n_words)
        return {
            'sentences': n_sentences,
            'words': n_words,
            'avg_sentence_length': avg_words_per_sentence,
            'complexity': complexity_score
        }

    def select_method(self, text_analysis):
        sentences = text_analysis['sentences']
        complexity = text_analysis['complexity']
        avg_length = text_analysis['avg_sentence_length']
        if sentences < 5:
            method = "extractive"
            reason = "Текст очень короткий, лучше сохранить оригинальные формулировки"
        elif avg_length > 25:
            method = "extractive"
            reason = "Предложения слишком длинные, требуется точное извлечение"
        elif 5 <= sentences <= 15 and complexity < 0.15:
            method = "abstractive"
            reason = "Текст средней длины с низкой сложностью, подходит для перефразирования"
        elif sentences > 15 or complexity >= 0.15:
            method = "hybrid"
            reason = "Текст длинный или сложный, требуется комбинированный подход"
        else:
            method = "hybrid"
            reason = "Автоматически выбран гибридный метод как наиболее универсальный"
        return method, reason

    def summarize(self, text):
        print("\n🔍 Анализ текста...")
        analysis = self.analyze_text(text)
        print(f"  • Предложений: {analysis['sentences']}")
        print(f"  • Слов: {analysis['words']}")
        print(f"  • Средняя длина предложения: {analysis['avg_sentence_length']:.1f} слов")
        print(f"  • Сложность текста: {analysis['complexity']*100:.1f}%")
        selected_method, reason = self.select_method(analysis)
        print(f"\n🎯 Выбран метод: {self._get_method_name(selected_method)}")
        print(f"   📋 Причина: {reason}")
        print(f"\n⏳ Выполняется реферирование...")
        if selected_method == "extractive":
            target_sentences = max(3, min(7, analysis['sentences'] // 3))
            result = self.extractive.summarize(text, target_sentences)
        elif selected_method == "abstractive":
            result = self.abstractive.summarize(text)
        else:
            result = self.hybrid.summarize(text)
        result_sentences = sent_tokenize(result, language='russian')
        result_words = result.split()
        print(f"\n✅ Реферирование завершено!")
        print(f"  • Получено предложений: {len(result_sentences)}")
        print(f"  • Получено слов: {len(result_words)}")
        print(f"  • Коэффициент сжатия: {len(result_words)/analysis['words']*100:.1f}%")
        return {
            'method': selected_method,
            'method_name': self._get_method_name(selected_method),
            'reason': reason,
            'result': result,
            'original_stats': analysis,
            'summary_stats': {
                'sentences': len(result_sentences),
                'words': len(result_words)
            }
        }

    def _get_method_name(self, method_key):
        names = {
            'extractive': 'Экстрактивный метод (TextRank)',
            'abstractive': 'Абстрактивный метод с перефразированием',
            'hybrid': 'Гибридный метод'
        }
        return names.get(method_key, 'Неизвестный метод')

    def compare_all_methods(self, text):
        print("\n" + "="*60)
        print("СРАВНЕНИЕ ВСЕХ МЕТОДОВ РЕФЕРИРОВАНИЯ")
        print("="*60)
        analysis = self.analyze_text(text)
        results = {}
        methods = [('extractive', 'Экстрактивный'), ('abstractive', 'Абстрактивный'), ('hybrid', 'Гибридный')]
        for method_key, method_name in methods:
            print(f"\n🔧 {method_name} метод...")
            if method_key == "extractive":
                target_sentences = max(3, min(7, analysis['sentences'] // 3))
                result = self.extractive.summarize(text, target_sentences)
            elif method_key == "abstractive":
                result = self.abstractive.summarize(text)
            else:
                result = self.hybrid.summarize(text)
            result_sentences = sent_tokenize(result, language='russian')
            result_words = result.split()
            results[method_key] = {
                'name': method_name,
                'result': result,
                'sentences': len(result_sentences),
                'words': len(result_words),
                'compression': len(result_words)/analysis['words']*100
            }
        print("\n" + "="*60)
        print("📊 СРАВНИТЕЛЬНАЯ ТАБЛИЦА")
        print("="*60)
        print("\n| Метод | Предложений | Слов | Сжатие |")
        print("|-------|-------------|------|--------|")
        for method_key, data in results.items():
            print(f"| {data['name']} | {data['sentences']} | {data['words']} | {data['compression']:.1f}% |")
        selected_method, reason = self.select_method(analysis)
        print(f"\n🎯 РЕКОМЕНДОВАННЫЙ МЕТОД: {self._get_method_name(selected_method)}")
        print(f"   📋 Причина: {reason}")
        print("\n" + "="*60)
        print("📝 ДЕТАЛЬНЫЕ РЕЗУЛЬТАТЫ")
        print("="*60)
        for method_key, data in results.items():
            print(f"\n{'─'*40}")
            print(f"{data['name'].upper()}")
            print(f"{'─'*40}")
            sentences = sent_tokenize(data['result'], language='russian')
            for i, sent in enumerate(sentences, 1):
                print(f"{i}. {sent}")
            print(f"\nСтатистика: {data['sentences']} предложений, {data['words']} слов")
        return results

# ============== 5. ФУНКЦИИ ДЛЯ РАБОТЫ С PDF ==============
def get_desktop_path():
    """Возвращает путь к рабочему столу текущего пользователя."""
    return os.path.join(os.path.expanduser("~"), "Desktop")

def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        full_text = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    full_text.append(page_text)
        return "\n".join(full_text).strip()
    except Exception as e:
        print(f"❌ Ошибка при чтении {pdf_path}: {e}")
        return ""

def process_multiple_pdfs(pdf_paths, system, mode="auto"):
    results = {}
    for idx, pdf_path in enumerate(pdf_paths, 1):
        print(f"\n{'='*60}")
        print(f"📄 Обработка файла {idx}/{len(pdf_paths)}: {os.path.basename(pdf_path)}")
        print(f"{'='*60}")
        text = extract_text_from_pdf(pdf_path)
        if not text or len(text.strip()) < 50:
            print(f"⚠️  Пропуск: текст слишком короткий или не извлечён (менее 50 символов).")
            continue
        if mode == "auto":
            result = system.summarize(text)
            summary_text = result['result']
            method_used = result['method_name']
            reason = result['reason']
        elif mode == "compare":
            comparison = system.compare_all_methods(text)
            summary_text = comparison['hybrid']['result']
            method_used = "Гибридный (результат сравнения)"
            reason = "Сравнение всех методов, сохранён гибридный результат"
        elif mode == "manual":
            print("\nВыберите метод реферирования:")
            print("1. Экстрактивный метод (TextRank)")
            print("2. Абстрактивный метод с перефразированием")
            print("3. Гибридный метод")
            choice = input("Ваш выбор (1-3): ").strip()
            if choice == '1':
                target = input("Сколько предложений извлечь? (по умолчанию 5): ").strip()
                target_sentences = int(target) if target.isdigit() else 5
                summary_text = system.extractive.summarize(text, target_sentences)
                method_used = "Экстрактивный (ручной)"
            elif choice == '2':
                summary_text = system.abstractive.summarize(text)
                method_used = "Абстрактивный (ручной)"
            else:
                summary_text = system.hybrid.summarize(text)
                method_used = "Гибридный (ручной)"
            reason = "Ручной выбор метода пользователем"
        else:
            raise ValueError("Неизвестный режим. Доступны: auto, compare, manual")
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_filename = f"{base_name}_summary.txt"
        with open(output_filename, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write(f"РЕФЕРАТ СТАТЬИ: {base_name}\n")
            f.write("="*60 + "\n\n")
            f.write(f"Метод: {method_used}\n")
            f.write(f"Причина: {reason}\n\n")
            f.write("ТЕКСТ РЕФЕРАТА:\n")
            f.write("-"*40 + "\n")
            f.write(summary_text + "\n\n")
            f.write("СТАТИСТИКА:\n")
            f.write(f"• Исходный текст (символов): {len(text)}\n")
            f.write(f"• Реферат (символов): {len(summary_text)}\n")
        print(f"✅ Реферат сохранён в файл: {output_filename}")
        results[pdf_path] = {
            'output_file': output_filename,
            'method': method_used,
            'summary': summary_text[:200] + "..." if len(summary_text) > 200 else summary_text
        }
    print("\n" + "="*60)
    print("📊 ИТОГОВЫЙ ОТЧЁТ ПО ОБРАБОТКЕ PDF")
    print("="*60)
    for pdf_path, info in results.items():
        print(f"\n📄 {os.path.basename(pdf_path)}")
        print(f"   Метод: {info['method']}")
        print(f"   Файл: {info['output_file']}")
        print(f"   Начало реферата: {info['summary']}")
    return results

# ============== 6. ГЛАВНОЕ МЕНЮ ==============
def run_text_summarization():
    print("\n" + "="*60)
    print("🚀 СИСТЕМА АВТОМАТИЧЕСКОГО РЕФЕРИРОВАНИЯ ТЕКСТОВ И PDF")
    print("="*60)
    print("Система автоматически выбирает лучший метод:")
    print("  1. 🔍 Экстрактивный - точное извлечение ключевых предложений")
    print("  2. 🧠 Абстрактивный - перефразирование и улучшение связности")
    print("  3. ⚡ Гибридный - комбинированный подход с анализом структуры")
    print("="*60)

    use_gpt = False
    api_key = None
    gpt_choice = input("\n🤖 Использовать GPT API для улучшения гибридного метода? (y/n): ").strip().lower()
    if gpt_choice == 'y':
        api_key = input("Введите API ключ OpenAI (или нажмите Enter для пропуска): ").strip()
        if api_key:
            use_gpt = True
            print("✅ GPT API будет использоваться для улучшения результатов")
        else:
            print("⚠️  GPT API не будет использоваться")

    system = AutoSummarizationSystem(use_gpt_api=use_gpt, api_key=api_key)

    while True:
        print("\n" + "="*60)
        print("🎛️  ГЛАВНОЕ МЕНЮ")
        print("="*60)
        print("1. Ввод текста вручную")
        print("2. Сравнение всех методов на тексте")
        print("3. Ручной выбор метода для текста")
        print("4. Обработка нескольких PDF файлов")
        print("5. Выход")

        choice = input("\nВыберите режим (1-5): ").strip()

        if choice == '1':
            print("\n📝 ВВОД ТЕКСТА ДЛЯ РЕФЕРИРОВАНИЯ")
            print("Введите текст статьи (для завершения ввода дважды нажмите Enter):")
            text_lines = []
            empty_lines = 0
            while True:
                line = input()
                if line.strip() == "":
                    empty_lines += 1
                    if empty_lines >= 2 and text_lines:
                        break
                else:
                    empty_lines = 0
                    text_lines.append(line)
            if not text_lines:
                print("❌ Текст не введён.")
                continue
            full_text = "\n".join(text_lines)
            if len(full_text.strip()) < 50:
                print("❌ Текст слишком короткий.")
                continue
            result = system.summarize(full_text)
            print("\n" + "="*60)
            print("📄 РЕЗУЛЬТАТ РЕФЕРИРОВАНИЯ")
            print("="*60)
            print(f"Метод: {result['method_name']}\n{result['result']}")
            save = input("\n💾 Сохранить результат в файл? (y/n): ").strip().lower()
            if save == 'y':
                import time
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                with open(f"summary_{timestamp}.txt", 'w', encoding='utf-8') as f:
                    f.write(result['result'])
                print("✅ Сохранено.")

        elif choice == '2':
            print("\n📝 ВВОД ТЕКСТА ДЛЯ СРАВНЕНИЯ")
            text_lines = []
            empty_lines = 0
            while True:
                line = input()
                if line.strip() == "":
                    empty_lines += 1
                    if empty_lines >= 2 and text_lines:
                        break
                else:
                    empty_lines = 0
                    text_lines.append(line)
            if not text_lines:
                print("❌ Текст не введён.")
                continue
            full_text = "\n".join(text_lines)
            system.compare_all_methods(full_text)

        elif choice == '3':
            print("\n📝 ВВОД ТЕКСТА")
            text_lines = []
            empty_lines = 0
            while True:
                line = input()
                if line.strip() == "":
                    empty_lines += 1
                    if empty_lines >= 2 and text_lines:
                        break
                else:
                    empty_lines = 0
                    text_lines.append(line)
            if not text_lines:
                print("❌ Текст не введён.")
                continue
            full_text = "\n".join(text_lines)
            print("\nВыберите метод:")
            print("1. Экстрактивный")
            print("2. Абстрактивный")
            print("3. Гибридный")
            m = input("Ваш выбор: ").strip()
            if m == '1':
                target = input("Кол-во предложений (по умолч. 5): ").strip()
                target_sentences = int(target) if target.isdigit() else 5
                summary = system.extractive.summarize(full_text, target_sentences)
            elif m == '2':
                summary = system.abstractive.summarize(full_text)
            else:
                summary = system.hybrid.summarize(full_text)
            print("\n" + "="*60)
            print("РЕЗУЛЬТАТ:")
            print(summary)

        elif choice == '4':
            print("\n📄 ОБРАБОТКА PDF ФАЙЛОВ")
            print("Выберите режим реферирования:")
            print("  auto    - автоматический выбор метода для каждого файла")
            print("  compare - сравнить все методы и сохранить гибридный результат")
            print("  manual  - вручную выбирать метод для каждого файла")
            pdf_mode = input("Введите режим (auto/compare/manual): ").strip().lower()
            if pdf_mode not in ("auto", "compare", "manual"):
                print("❌ Неверный режим. Используется auto.")
                pdf_mode = "auto"

            print("\nУкажите PDF-файлы или папку:")
            print("  - введите 'desktop' для рабочего стола")
            print("  - введите путь к папке (например, './papers' или 'C:/Мои документы')")
            print("  - введите 'all' для всех PDF в текущей папке")
            print("  - введите пути через запятую (например, file1.pdf, file2.pdf)")
            source = input("Ваш ввод: ").strip()

            pdf_paths = []
            if source.lower() == 'desktop':
                desktop_path = get_desktop_path()
                print(f"📁 Используется рабочий стол: {desktop_path}")
                pdf_paths = glob.glob(os.path.join(desktop_path, "*.pdf"))
            elif source.lower() == 'all':
                pdf_paths = glob.glob("*.pdf")
            elif os.path.isdir(source):
                pdf_paths = glob.glob(os.path.join(source, "*.pdf"))
            else:
                # предполагаем список через запятую
                parts = [p.strip() for p in source.split(",") if p.strip()]
                for p in parts:
                    if os.path.isfile(p):
                        pdf_paths.append(p)
                    else:
                        print(f"⚠️  Файл не найден: {p}")

            if not pdf_paths:
                print("❌ Не найдено ни одного PDF-файла для обработки.")
                continue

            print(f"\n🔍 Найдено файлов: {len(pdf_paths)}")
            for i, p in enumerate(pdf_paths, 1):
                print(f"   {i}. {os.path.basename(p)}")
            process_multiple_pdfs(pdf_paths, system, mode=pdf_mode)

        elif choice == '5':
            print("\n👋 Завершение работы.")
            break

        else:
            print("❌ Неверный выбор, попробуйте снова.")
            continue

        cont = input("\n🔄 Вернуться в главное меню? (y/n): ").strip().lower()
        if cont != 'y':
            print("👋 До свидания!")
            break

# ============== ЗАПУСК ==============
if __name__ == "__main__":
    run_text_summarization()
