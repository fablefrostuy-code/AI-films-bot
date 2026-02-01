import re
from flask import Flask, render_template, request
# Убрали лишние импорты click и sympy
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

app = Flask(__name__)

# Инициализация моделей
sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="blanchefort/rubert-base-cased-sentiment"
)

model_name = "sberbank-ai/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)


def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return ""
    # Исправлена регулярка (лишняя скобка ] перед })
    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()
    return generated_text.strip().splitlines()[0][:80].strip()


def generate_recomendation(mood):
    prompt = f"Рекомендуй фильм под настроение: {mood}. Название фильма: «"
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,  # Добавлено передачу входов в модель
        max_length=100,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        num_return_sequences=1,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Возвращаем текст после промпта, чтобы захватить название в кавычках
    return text[len(prompt) - 1:].strip()


@app.route("/", methods=["GET", "POST"])
def index():
    recommendation = ""
    user_text = ""

    if request.method == "POST":
        user_text = request.form.get("message", "")

        result = sentiment_analyzer(user_text)[0]
        label = result["label"]

        # Сопоставление меток модели blanchefort (могут быть SENTIMENT_0, 1, 2)
        if "POSITIVE" in label:
            mood = "веселое"
        elif "NEGATIVE" in label:
            mood = "грустное"
        else:
            mood = "спокойное"

        # Логика генерации должна быть ДО return
        ai_text = generate_recomendation(mood)
        film_title = extract_film_title(ai_text)
        recommendation = f"Твое настроение: {mood}. Рекомендую фильм: {film_title}"

    return render_template("index.html", recommendation=recommendation, user_text=user_text)


if __name__ == "__main__":
    app.run(debug=True)
