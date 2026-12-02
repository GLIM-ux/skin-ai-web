import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import streamlit as st
from transformers import pipeline
from PIL import Image
import random

# Настройка страницы
st.set_page_config(page_title="ИИ-Диагностика кожи", page_icon="🩺", layout="centered")

st.title("🩺 Анализ новообразований кожи")

# --- БЛОК ЗАЩИТЫ ОТ БОТОВ (CAPTCHA) ---
if 'captcha_passed' not in st.session_state:
    st.session_state.captcha_passed = False

if not st.session_state.captcha_passed:
    st.info("🤖 Пожалуйста, подтвердите, что вы человек, чтобы продолжить.")
    
    # Генерируем простой математический пример
    if 'num1' not in st.session_state:
        st.session_state.num1 = random.randint(1, 10)
        st.session_state.num2 = random.randint(1, 10)
    
    num1 = st.session_state.num1
    num2 = st.session_state.num2
    
    # Показываем пример пользователю
    answer = st.text_input(f"Сколько будет {num1} + {num2}?")
    
    if st.button("Проверить"):
        if answer.isdigit() and int(answer) == (num1 + num2):
            st.session_state.captcha_passed = True
            st.rerun() # Перезапускаем страницу, чтобы скрыть капчу
        else:
            st.error("Неверный ответ. Попробуйте еще раз.")
    
    st.stop() # Останавливаем выполнение кода ниже, пока капча не пройдена

# --- ОСНОВНОЙ КОД САЙТА (Показывается только после капчи) ---
st.warning("""
**⚠️ Внимание! Ограничения программы:**
Нейросеть обучена только на 7 видах новообразований. Она НЕ РАСПОЗНАЕТ здоровую кожу, синяки, травмы и прыщи.
""")

st.write("Загрузите фото родинки или пятна, и нейросеть проанализирует его.")

@st.cache_resource
def load_model():
    return pipeline("image-classification", model="Anwarkh1/Skin_Cancer-Image_Classification")

def translate_label(raw_label):
    text = str(raw_label).lower()
    if "melanoma" in text or text == "mel": return "Меланома (РАК)"
    if "actinic" in text or text == "akiec": return "Актинический кератоз (предрак)"
    if "benign" in text or "keratosis-like" in text or text == "bkl": return "Доброкачественный кератоз"
    if "basal" in text or text == "bcc": return "Базальноклеточный рак"
    if "nevi" in text or "nevus" in text or text == "nv": return "Невус (обычная родинка)"
    if "vascular" in text or text == "vasc": return "Сосудистое поражение"
    if "dermatofibroma" in text or text == "df": return "Дерматофиброма"
    return raw_label

uploaded_file = st.file_uploader("Выберите фото для анализа...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ваше фото", use_container_width=True)
    
    with st.spinner("Нейросеть загружается и анализирует..."):
        if 'classifier' not in st.session_state:
            st.session_state.classifier = load_model()
            
        classifier = st.session_state.classifier
        results = classifier(image, top_k=3)
        
    st.subheader("Результаты анализа:")
    
    for i, res in enumerate(results):
        russian_name = translate_label(res['label'])
        st.write(f"**{i+1}. {russian_name}** ({res['score']:.1%})")
        st.progress(float(res['score']))
    
    if results[0]['score'] < 0.60:
        st.warning("⚠️ ВНИМАНИЕ: Модель не уверена в диагнозе. Пожалуйста, обратитесь к врачу!")
    else:
        st.success("✅ Анализ завершен.")
        
    st.info("Помните: Искусственный интеллект не заменяет профессионального врача!")
